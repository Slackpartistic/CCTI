"""
CCTI End-to-End Pipeline
========================

User Story
----------
As system developers, we want to integrate all CTI processing components
into an end-to-end pipeline so that data can flow from MISP to structured
output automatically.

Acceptance Criteria
-------------------
1. Pipeline fetches data from MISP API successfully
2. Data is processed through parsing and cleaning stages
3. NER module is applied to extract entities
4. Final structured JSON output is generated
5. Pipeline can be executed with a single script

Usage
-----
    python pipeline.py                         # full run (all steps)
    python pipeline.py --skip-fetch            # use existing MISP data, skip API call
    python pipeline.py --skip-recommend        # stop after NER, skip steps 6-9
    python pipeline.py --skip-stix             # skip STIX bundle generation
    python pipeline.py --skip-evaluate         # skip recommendation evaluation
    python pipeline.py --skip-ingest           # skip vector DB ingestion
    python pipeline.py --skip-fetch --skip-recommend  # filter + NER only

Outputs
-------
    data/misp/misp_raw_events.json                       step 1 — raw MISP events
    data/cleaned/misp_filtered_<date>.json               step 2 — filtered attributes
    ner/cti_ner_input.json                               step 3 — NER-ready text
    ner/ner_results_v3.json                              step 4 — spaCy NER output
    ner/ner_results_v3_normalised.json                   step 5 — normalised NER output
    cti_microservice_v1/curated_threats_stix3.json       step 6 — STIX 2.1 bundle
    data/recommendations/recommendations_<ORG>_*.json    step 7 — per-org recommendations
    data/recommendations/evaluation_report_*.json        step 8 — evaluation report
    cti_microservice_v1/vector_store/                    step 9 — ChromaDB vector store
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib3
from datetime import datetime, timezone
from pathlib import Path

import requests

from crypto_utils import decrypt_json, encrypt_file, encryption_enabled

# ── SSL configuration ─────────────────────────────────────────────────────────
# MISP_CA_BUNDLE: path to a CA cert file or directory to verify the MISP cert.
# MISP_VERIFY_SSL: set to "false" to disable verification (dev/self-signed only).
# If neither is set, SSL is verified against the system CA bundle (recommended).

_SSL_VERIFY_ENV = os.getenv("MISP_VERIFY_SSL", "true").strip().lower()
if _SSL_VERIFY_ENV == "false":
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    MISP_SSL_VERIFY: bool | str = False
elif os.getenv("MISP_CA_BUNDLE"):
    MISP_SSL_VERIFY = os.getenv("MISP_CA_BUNDLE")   # path to cert bundle
else:
    MISP_SSL_VERIFY = True                           # system CA (production default)

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT            = Path(__file__).resolve().parent
RAW_EVENTS_PATH = ROOT / "data" / "misp" / "misp_raw_events.json"
NER_OUTPUT_PATH = ROOT / "ner" / "ner_results_v3.json"

# ── MISP configuration ───────────────────────────────────────────────────────
# API key is read from the MISP_API_KEY environment variable.
# Set it in your shell before running:  export MISP_API_KEY=<your-key>

MISP_BASE   = os.getenv("MISP_BASE_URL", "https://misp.cti-lab.me")
API_KEY     = os.getenv("MISP_API_KEY")
EVENT_LIMIT = int(os.getenv("MISP_EVENT_LIMIT", "200"))

HEADERS = {
    "Authorization": API_KEY,
    "Accept":        "application/json",
    "Content-Type":  "application/json",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _banner(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def _step(n: int, label: str) -> None:
    print(f"\n[Step {n}] {label}")


def _run(cmd: list[str], label: str) -> bool:
    """Run a subprocess and stream its output. Returns True on success."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", env=env)
    if result.stdout.strip():
        safe = result.stdout.encode(sys.stdout.encoding or "ascii", errors="replace").decode(sys.stdout.encoding or "ascii")
        print(safe)
    if result.returncode != 0:
        safe_err = result.stderr.encode(sys.stdout.encoding or "ascii", errors="replace").decode(sys.stdout.encoding or "ascii")
        print(f"  ERROR in {label}:\n{safe_err}")
        return False
    return True


# ── Step 1: Fetch from MISP ──────────────────────────────────────────────────

def step_fetch() -> bool:
    """Fetch full threat intelligence events from the MISP REST API."""
    _step(1, "Fetching events from MISP API...")
    print(f"  Endpoint     : {MISP_BASE}/events/restSearch")
    print(f"  Event limit  : {EVENT_LIMIT}")

    if not API_KEY:
        print("  ERROR — MISP_API_KEY is not set.")
        print("  Create a .env file from .env.example or export MISP_API_KEY before running.")
        return False

    try:
        response = requests.post(
            f"{MISP_BASE}/events/restSearch",
            headers=HEADERS,
            json={"limit": EVENT_LIMIT, "returnFormat": "json", "includeContext": True},
            verify=MISP_SSL_VERIFY,
            timeout=30,
        )
        response.raise_for_status()

        events = response.json().get("response", [])
        if isinstance(events, dict):
            events = events.get("Event", [])

        RAW_EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RAW_EVENTS_PATH.open("w", encoding="utf-8") as f:
            json.dump(events, f, indent=2, ensure_ascii=False)

        # Encrypt raw events on disk if CCTI_ENCRYPTION_KEY is set
        encrypt_file(RAW_EVENTS_PATH)
        enc_note = " (encrypted)" if encryption_enabled() else ""
        print(f"  OK — {len(events)} events saved -> {RAW_EVENTS_PATH.relative_to(ROOT)}{enc_note}")
        return True

    except requests.exceptions.ConnectionError:
        print(f"  ERROR — could not connect to {MISP_BASE}.")
        print("  Check your network connection or use --skip-fetch to run with existing data.")
        return False
    except requests.exceptions.HTTPError as e:
        print(f"  ERROR — HTTP {e.response.status_code}: check your API key.")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"  ERROR — {e}")
        return False


# ── Step 2: Filter and clean ─────────────────────────────────────────────────

def step_filter() -> bool:
    """Run the noise-reduction filter over all inputs in data/."""
    _step(2, "Running noise-reduction filter (parsing + cleaning)...")
    sys.path.insert(0, str(ROOT / "filtering"))

    try:
        from cti_filter import FilterConfig, run_pipeline  # type: ignore
        cleaned_path, stats_path = run_pipeline(ROOT)
        print(f"  Cleaned attributes -> {cleaned_path.relative_to(ROOT)}")
        print(f"  Filter stats       -> {stats_path.relative_to(ROOT)}")
        # Encrypt filtered output — decrypt_json() in threats_endpoints handles reads
        encrypt_file(cleaned_path)
        if encryption_enabled():
            print(f"  Filtered file encrypted.")
        return True
    except FileNotFoundError as e:
        print(f"  ERROR — {e}")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"  ERROR — {e}")
        return False


# ── Step 3: Prepare NER input ────────────────────────────────────────────────

def step_prepare_ner_input() -> bool:
    """
    Convert filtered CTI attributes into NER-ready text records.

    Delegates to ner/cti_data_formatting.py which reads the latest
    data/cleaned/misp_filtered_<date>.json, keeps only semantically
    useful attribute types, and writes ner/cti_ner_input.json.
    """
    _step(3, "Preparing NER input from filtered CTI data...")
    return _run(
        [sys.executable, str(ROOT / "ner" / "cti_data_formatting.py")],
        "cti_data_formatting.py",
    )


# ── Step 4: NER (spaCy) ──────────────────────────────────────────────────────

def step_ner(use_secbert: bool = False) -> bool:
    """Run the spaCy NER module to extract threat entities."""
    _step(4, "Running spaCy NER to extract threat entities...")
    cmd = [sys.executable, str(ROOT / "ner" / "ner_cti.py")]
    if use_secbert:
        cmd.append("--use-secbert")
    return _run(cmd, "ner_cti.py")


# ── Step 5: Normalise MITRE techniques ───────────────────────────────────────

def step_normalise() -> bool:
    """Normalise MITRE technique identifiers in the NER output."""
    _step(5, "Normalising MITRE technique identifiers...")
    return _run([sys.executable, str(ROOT / "normalise_techniques.py")], "normalise_techniques.py")


# ── Step 6: STIX bundle generation ───────────────────────────────────────────

def step_stix() -> bool:
    """Generate a STIX 2.1 bundle from the normalised NER output."""
    _step(6, "Generating STIX 2.1 bundle...")
    sys.path.insert(0, str(ROOT))

    stix_input  = ROOT / "ner" / "ner_results_v3_normalised.json"
    stix_output = ROOT / "cti_microservice_v1" / "curated_threats_stix3.json"

    # Fall back to raw NER output if normalised file doesn't exist yet
    if not stix_input.exists():
        stix_input = ROOT / "ner" / "ner_results_v3.json"

    if not stix_input.exists():
        print(f"  ERROR — NER output not found. Run Steps 4-5 first.")
        return False

    try:
        from stix_generator import generate_stix_bundle  # type: ignore
        generate_stix_bundle(str(stix_input), str(stix_output))
        print(f"  STIX bundle -> {stix_output.relative_to(ROOT)}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  ERROR — {e}")
        return False


# ── Step 7: Recommendation engine ────────────────────────────────────────────

def step_recommend() -> bool:
    """Run the recommendation engine for every available organisation profile."""
    _step(7, "Running recommendation engine for all org profiles...")
    sys.path.insert(0, str(ROOT))

    try:
        from recommendation_engine import list_available_profiles, run_recommendation_engine  # type: ignore
        profiles = list_available_profiles()
        if not profiles:
            print("  No org profiles found in Profiling/Instances/")
            return False

        print(f"  Found {len(profiles)} profiles — generating recommendations...\n")
        for p in profiles:
            org_id = p["org_id"]
            print(f"  Scoring {org_id} ({p['industry_sector']})...")
            try:
                run_recommendation_engine(
                    org_id=org_id,
                    use_llm=False,   # skip LLM explanations for speed
                    save_output=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"    WARNING — skipped {org_id}: {e}")

        # Encrypt recommendation files if CCTI_ENCRYPTION_KEY is set
        rec_dir = ROOT / "data" / "recommendations"
        if encryption_enabled():
            for rec_file in rec_dir.glob("recommendations_*.json"):
                encrypt_file(rec_file)
            print(f"\n  Recommendations saved -> data/recommendations/ (encrypted)")
        else:
            print(f"\n  Recommendations saved -> data/recommendations/")
        return True

    except Exception as e:  # noqa: BLE001
        print(f"  ERROR — {e}")
        return False


# ── Step 8: Evaluation ───────────────────────────────────────────────────────

def step_evaluate() -> bool:
    """Evaluate recommendation quality across all org profiles."""
    _step(8, "Evaluating recommendation engine output...")
    ok = _run([sys.executable, str(ROOT / "evaluation.py")], "evaluation.py")
    if ok:
        rec_dir = ROOT / "data" / "recommendations"
        for report in rec_dir.glob("evaluation_report_*.json"):
            encrypt_file(report)
        if encryption_enabled():
            print(f"  Evaluation reports encrypted.")
    return ok


# ── Step 9: Vector DB ingestion ───────────────────────────────────────────────

def step_ingest() -> bool:
    """Ingest STIX bundle and recommendations into the ChromaDB vector store."""
    _step(9, "Ingesting data into ChromaDB vector store...")
    return _run(
        [sys.executable, str(ROOT / "cti_microservice_v1" / "data_ingestor.py")],
        "data_ingestor.py",
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="CCTI end-to-end pipeline: MISP -> filter -> format -> NER -> normalise -> STIX -> recommendations -> evaluate -> ingest"
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip the MISP API fetch and use existing data/misp/misp_raw_events.json",
    )
    parser.add_argument(
        "--skip-recommend",
        action="store_true",
        help="Skip steps 6-9 (STIX, recommendations, evaluation, ingest)",
    )
    parser.add_argument(
        "--skip-stix",
        action="store_true",
        help="Skip STIX 2.1 bundle generation (step 6)",
    )
    parser.add_argument(
        "--skip-evaluate",
        action="store_true",
        help="Skip recommendation evaluation report (step 8)",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip ChromaDB vector store ingestion (step 9)",
    )
    parser.add_argument(
        "--use-secbert",
        action="store_true",
        help="Enable fine-tuned SecBERT as an additional NER layer in step 4",
    )
    args = parser.parse_args()

    _banner(f"CCTI End-to-End Pipeline  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")

    # Step 1 — Fetch
    if args.skip_fetch:
        _step(1, "Skipping MISP fetch (--skip-fetch)")
        if not RAW_EVENTS_PATH.exists():
            print(f"  INFO - {RAW_EVENTS_PATH.relative_to(ROOT)} not found (no live fetch).")
            print("  Step 3 will use the filtered data from data/cleaned/ produced by Step 2.")
    else:
        if not step_fetch():
            print("\nPipeline aborted at Step 1.")
            return 1

    # Step 2 — Filter
    if not step_filter():
        print("\nPipeline aborted at Step 2.")
        return 1

    # Step 3 — Prepare NER input
    # cti_data_formatting.py reads from data/cleaned/misp_filtered_<date>.json
    # which is always produced by Step 2, regardless of whether Step 1 ran.
    if not step_prepare_ner_input():
        print("\nPipeline aborted at Step 3.")
        return 1

    # Step 4 — NER
    if not step_ner(use_secbert=args.use_secbert):
        print("\nPipeline aborted at Step 4.")
        return 1

    # Step 5 — Normalise
    if not step_normalise():
        print("\nPipeline aborted at Step 5.")
        return 1

    # Steps 6-9 are all skipped together if --skip-recommend is set
    if args.skip_recommend:
        _step(6, "Skipping STIX, recommendations, evaluation and ingest (--skip-recommend)")
    else:
        # Step 6 — STIX
        if args.skip_stix:
            _step(6, "Skipping STIX bundle generation (--skip-stix)")
        else:
            if not step_stix():
                print("\nPipeline aborted at Step 6.")
                return 1

        # Step 7 — Recommend
        if not step_recommend():
            print("\nPipeline aborted at Step 7.")
            return 1

        # Step 8 — Evaluate
        if args.skip_evaluate:
            _step(8, "Skipping evaluation (--skip-evaluate)")
        else:
            if not step_evaluate():
                print("\nPipeline aborted at Step 8.")
                return 1

        # Step 9 — Ingest
        if args.skip_ingest:
            _step(9, "Skipping vector DB ingestion (--skip-ingest)")
        else:
            if not step_ingest():
                print("\nPipeline aborted at Step 9.")
                return 1

    _banner(f"Pipeline complete!  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"\n  Outputs written to:")
    print(f"    data/cleaned/                    - filtered threat attributes")
    print(f"    ner/                             - NER results")
    print(f"    cti_microservice_v1/             - STIX bundle")
    print(f"    data/recommendations/            - per-org recommendations + evaluation")
    print(f"    cti_microservice_v1/vector_store - ChromaDB vector store\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
