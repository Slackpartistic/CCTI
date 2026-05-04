"""
Technique Normalisation — One-Time Data Prep Script
====================================================

Purpose
-------
The spaCy NER pipeline (ner_cti.py) outputs human-readable attack labels:
    ["phishing", "ransomware", "credential dumping"]

The recommendation engine's MITRE matching works on canonical T-codes:
    ["T1566", "T1486", "T1003"]

This script bridges that gap by running a one-time LLM normalisation pass
over ner_results_v3.json (spaCy output), converting keyword labels to T-codes.

The static keyword dictionary in recommendation_engine.py is kept as a
fallback — used when:
    - Ollama is not running
    - The LLM returns an unrecognisable response for a specific technique
    - A technique keyword is not in the LLM's knowledge

Output
------
    ner/ner_results_v3_normalised.json

    Same structure as ner_results_v3.json but with attack_techniques
    replaced by canonical T-codes where possible. Original keyword labels
    that could not be normalised are preserved as-is.

Usage
-----
    python normalise_techniques.py              # normalise all events
    python normalise_techniques.py --dry-run    # preview first 5 events only
    python normalise_techniques.py --batch 50   # process in batches of 50

Run this once after ner_cti.py produces ner_results_v3.json.
The recommendation engine will automatically prefer the normalised file.

Design note
-----------
Why not do this inside the recommendation engine at query time?
    - Would add N Ollama calls per recommendation run (too slow)
    - Normalisation is deterministic for a given NER output — no need to repeat

Why keep the static dictionary as fallback?
    - Works offline, zero latency
    - Handles cases where the LLM returns unexpected output
    - Ensures the recommendation engine always produces results even if
      Ollama is unavailable at normalisation time

Dependencies
------------
    pip install ollama
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("TechniqueNormaliser")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
_HERE             = Path(__file__).resolve().parent
_INPUT_FILE       = _HERE / "ner" / "ner_results_v3.json"
_OUTPUT_FILE      = _HERE / "ner" / "ner_results_v3_normalised.json"
_OLLAMA_MODEL     = "deepseek-r1:14b"

# Regex for valid MITRE T-codes
_TCODE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# Static fallback dictionary (imported from recommendation_engine if available,
# otherwise defined inline so this script works standalone)
# --------------------------------------------------------------------------- #
try:
    from recommendation_engine import _KEYWORD_TO_TECHNIQUE as _FALLBACK_MAP
    logger.info("Using keyword map from recommendation_engine.py")
except ImportError:
    logger.warning("recommendation_engine.py not found — using inline fallback map")
    _FALLBACK_MAP: Dict[str, str] = {
        "phishing":           "T1566",
        "spearphishing":      "T1566.001",
        "spear phishing":     "T1566.001",
        "watering hole":      "T1189",
        "brute force":        "T1110",
        "ransomware":         "T1486",
        "backdoor":           "T1505",
        "credential dumping": "T1003",
        "privilege escalation": "T1068",
        "lateral movement":   "T1021",
        "exfiltration":       "T1041",
        "c2":                 "T1071",
        "command and control": "T1071",
        "process injection":  "T1055",
        "powershell":         "T1059.001",
        "web shell":          "T1505.003",
        "webshell":           "T1505.003",
        "obfuscation":        "T1027",
        "masquerading":       "T1036",
        "keylogger":          "T1056.001",
        "network scanning":   "T1046",
        "scheduled task":     "T1053.005",
        "valid accounts":     "T1078",
        "supply chain":       "T1195",
        "rdp":                "T1021.001",
        "wmi":                "T1047",
        "pass the hash":      "T1550.002",
        "kerberoasting":      "T1558.003",
        "denial of service":  "T1499",
        "data exfiltration":  "T1041",
        "scada":              "T0800",
        "ics":                "T0800",
    }


# --------------------------------------------------------------------------- #
# Static fallback function
# --------------------------------------------------------------------------- #

def _static_normalise(technique: str) -> Optional[str]:
    """
    Attempt to normalise a technique label using the static keyword dictionary.

    Args:
        technique: Raw technique label from spaCy (e.g. "phishing").

    Returns:
        Canonical T-code if found, or None if no mapping exists.
    """
    # Already a T-code — return as-is (uppercased)
    if _TCODE_RE.match(technique.strip()):
        return technique.strip().upper()

    # Try direct lowercase match
    t_lower = technique.strip().lower()
    if t_lower in _FALLBACK_MAP:
        return _FALLBACK_MAP[t_lower]

    # Try substring match (e.g. "spear-phishing" contains "spear phishing")
    t_normalised = t_lower.replace("-", " ")
    if t_normalised in _FALLBACK_MAP:
        return _FALLBACK_MAP[t_normalised]

    return None


# --------------------------------------------------------------------------- #
# LLM normalisation
# --------------------------------------------------------------------------- #

_LLM_PROMPT = """\
You are a MITRE ATT&CK expert.
Convert the following attack technique labels to their canonical MITRE ATT&CK T-codes.

Rules:
- Return ONLY a JSON array of strings, no explanation, no markdown.
- Each element must be a T-code like "T1566" or "T1059.001".
- If a label is already a T-code, include it unchanged (uppercase).
- If a label has no clear MITRE mapping, include it unchanged as a string.
- Preserve the same order and count as the input list.
- Do not merge or split items.

Input labels:
{techniques}

Output JSON array only:"""


def _llm_normalise_batch(
    techniques: List[str],
    ollama_client: Any,
) -> List[str]:
    """
    Send a list of technique labels to the LLM for normalisation.

    Args:
        techniques:    List of raw technique labels from spaCy.
        ollama_client: Loaded ollama module.

    Returns:
        List of normalised labels (T-codes where possible, originals otherwise).
        Guaranteed to be the same length as the input.
    """
    if not techniques:
        return []

    prompt = _LLM_PROMPT.format(
        techniques=json.dumps(techniques, ensure_ascii=False)
    )

    try:
        response = ollama_client.chat(
            model    = _OLLAMA_MODEL,
            messages = [{"role": "user", "content": prompt}],
        )
        raw = response["message"]["content"].strip()

        # Strip DeepSeek chain-of-thought blocks
        if "<think>" in raw:
            raw = raw.split("</think>")[-1].strip()

        # Strip markdown code fences
        if "```" in raw:
            for part in raw.split("```"):
                part = part.strip().lstrip("json").strip()
                if part.startswith("["):
                    raw = part
                    break

        parsed = json.loads(raw)

        # Validate — must be a list of the same length
        if not isinstance(parsed, list) or len(parsed) != len(techniques):
            logger.warning(
                "LLM returned %d items for %d inputs — falling back to static map",
                len(parsed) if isinstance(parsed, list) else -1,
                len(techniques),
            )
            return _static_normalise_list(techniques)

        # Uppercase any valid T-codes in the result
        return [
            item.upper() if _TCODE_RE.match(str(item).strip()) else str(item)
            for item in parsed
        ]

    except (json.JSONDecodeError, KeyError) as exc:
        logger.warning("LLM parse failed (%s) — falling back to static map", exc)
        return _static_normalise_list(techniques)
    except Exception as exc:
        logger.warning("LLM call failed (%s) — falling back to static map", exc)
        return _static_normalise_list(techniques)


def _static_normalise_list(techniques: List[str]) -> List[str]:
    """
    Apply static fallback normalisation to a list of technique labels.

    Preserves techniques that have no mapping unchanged so no data is lost.
    """
    result = []
    for tech in techniques:
        normalised = _static_normalise(tech)
        result.append(normalised if normalised else tech)
    return result


# --------------------------------------------------------------------------- #
# Per-event normalisation
# --------------------------------------------------------------------------- #

def normalise_event(
    event:          Dict,
    ollama_client:  Optional[Any],
    stats:          Dict,
) -> Dict:
    """
    Normalise the attack_techniques field of one NER event.

    Strategy per technique:
        1. If already a valid T-code → keep as-is
        2. Try LLM normalisation (if Ollama available)
        3. Fall back to static dictionary for any techniques the LLM
           could not convert (i.e. still not a T-code after LLM pass)

    Args:
        event:         Single NER event dict from ner_results_v3.json.
        ollama_client: Loaded ollama module, or None if unavailable.
        stats:         Shared stats dict for reporting.

    Returns:
        Event dict with normalised attack_techniques.
    """
    import copy
    event = copy.deepcopy(event)

    raw_techniques: List[str] = event.get("entities", {}).get("attack_techniques", [])

    if not raw_techniques:
        return event

    # Separate already-valid T-codes from keywords that need normalisation
    already_tcodes  = []
    needs_normalise = []
    needs_normalise_indices = []

    for idx, tech in enumerate(raw_techniques):
        if _TCODE_RE.match(tech.strip()):
            already_tcodes.append(tech.upper())
        else:
            needs_normalise.append(tech)
            needs_normalise_indices.append(idx)

    stats["already_tcodes"] += len(already_tcodes)

    if not needs_normalise:
        # All techniques already T-codes — nothing to do
        event["entities"]["attack_techniques"] = already_tcodes
        return event

    # Step 1: LLM normalisation pass
    if ollama_client is not None:
        llm_result = _llm_normalise_batch(needs_normalise, ollama_client)
    else:
        llm_result = needs_normalise[:]   # no LLM — go straight to static fallback

    # Step 2: Static fallback for any technique the LLM didn't convert
    final_normalised = []
    for original, llm_output in zip(needs_normalise, llm_result):
        if _TCODE_RE.match(str(llm_output).strip()):
            # LLM successfully converted to T-code
            final_normalised.append(llm_output.upper())
            stats["llm_converted"] += 1
        else:
            # LLM didn't produce a T-code — try static fallback
            static_result = _static_normalise(original)
            if static_result:
                final_normalised.append(static_result)
                stats["static_fallback"] += 1
                logger.debug(
                    "  Static fallback: '%s' → '%s'", original, static_result
                )
            else:
                # Neither LLM nor static map could normalise — keep original
                final_normalised.append(original)
                stats["unresolved"] += 1
                logger.debug("  Unresolved: '%s' kept as-is", original)

    # Rebuild the full list: already-valid T-codes + newly normalised
    # Deduplicate while preserving order
    seen: Set[str] = set()
    merged = []
    for tech in already_tcodes + final_normalised:
        key = tech.upper() if _TCODE_RE.match(tech.strip()) else tech.lower()
        if key not in seen:
            seen.add(key)
            merged.append(tech)

    event["entities"]["attack_techniques"] = merged
    return event


# --------------------------------------------------------------------------- #
# Main normalisation pipeline
# --------------------------------------------------------------------------- #

def run_normalisation(dry_run: bool = False, batch_size: int = 50) -> None:
    """
    Full normalisation pipeline:
        1. Load ner_results_v3.json
        2. Attempt to load Ollama (graceful degradation if unavailable)
        3. Normalise attack_techniques per event (LLM → static fallback)
        4. Save to ner_results_v3_normalised.json

    Args:
        dry_run:    If True, process only the first 5 events and print results
                    without saving. Useful for testing before a full run.
        batch_size: Log progress every N events (no effect on output).
    """
    # --- Load input ---
    if not _INPUT_FILE.exists():
        logger.error("Input file not found: %s", _INPUT_FILE)
        logger.error("Run ner/ner_cti.py first to generate the spaCy NER output.")
        return

    with _INPUT_FILE.open("r", encoding="utf-8") as fh:
        events: List[Dict] = json.load(fh)

    if dry_run:
        events = events[:5]
        logger.info("DRY RUN — processing first 5 events only")

    logger.info("Loaded %d events from %s", len(events), _INPUT_FILE.name)

    # --- Attempt to load Ollama ---
    ollama_client = None
    try:
        import ollama as _ollama
        # Quick connectivity check
        _ollama.chat(
            model    = _OLLAMA_MODEL,
            messages = [{"role": "user", "content": "ping"}],
        )
        ollama_client = _ollama
        logger.info("Ollama connected — LLM normalisation enabled (model: %s)", _OLLAMA_MODEL)
    except ImportError:
        logger.warning("ollama package not installed — using static fallback only")
    except Exception as exc:
        logger.warning("Ollama unavailable (%s) — using static fallback only", exc)

    if ollama_client is None:
        logger.info("Static keyword fallback will be used for all technique labels")

    # --- Normalise events ---
    stats = {
        "already_tcodes":  0,
        "llm_converted":   0,
        "static_fallback": 0,
        "unresolved":      0,
    }

    normalised_events = []
    start = time.time()

    for i, event in enumerate(events, start=1):
        normalised = normalise_event(event, ollama_client, stats)
        normalised_events.append(normalised)

        if i % batch_size == 0 or i == len(events):
            elapsed = time.time() - start
            logger.info(
                "  Progress: %d/%d events (%.1fs elapsed)",
                i, len(events), elapsed,
            )

    # --- Print summary ---
    total_techniques = (
        stats["already_tcodes"] +
        stats["llm_converted"]  +
        stats["static_fallback"] +
        stats["unresolved"]
    )

    print(f"\n{'='*60}")
    print(f"  Technique Normalisation Complete")
    print(f"{'='*60}")
    print(f"  Events processed      : {len(events)}")
    print(f"  Total techniques      : {total_techniques}")
    print(f"  Already T-codes       : {stats['already_tcodes']}")
    print(f"  Converted by LLM      : {stats['llm_converted']}")
    print(f"  Converted by fallback : {stats['static_fallback']}")
    print(f"  Unresolved (kept)     : {stats['unresolved']}")
    print(f"  Elapsed               : {time.time() - start:.1f}s")

    if stats["unresolved"] > 0:
        print(f"\n  NOTE: {stats['unresolved']} techniques could not be mapped.")
        print(f"  Consider adding them to _KEYWORD_TO_TECHNIQUE in recommendation_engine.py")

    # --- Dry run preview ---
    if dry_run:
        print(f"\n  DRY RUN — preview of normalised techniques:")
        for ev in normalised_events[:5]:
            print(f"\n  Event {ev.get('event_id', '?')}:")
            print(f"    Before : {events[normalised_events.index(ev)]['entities'].get('attack_techniques', [])}")
            print(f"    After  : {ev['entities'].get('attack_techniques', [])}")
        print(f"\n  (No file written in dry-run mode)\n{'='*60}\n")
        return

    # --- Save output ---
    _OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _OUTPUT_FILE.open("w", encoding="utf-8") as fh:
        json.dump(normalised_events, fh, indent=2, ensure_ascii=False)

    print(f"\n  Output saved to: {_OUTPUT_FILE}")
    print(f"{'='*60}\n")
    logger.info("recommendation_engine.py will now prefer this normalised file.")


# --------------------------------------------------------------------------- #
# Update recommendation_engine.py to prefer normalised file
# --------------------------------------------------------------------------- #

# In recommendation_engine.py, update load_cti_events() to check for the
# normalised spaCy output first. Add this near the top of that function:
#
#   _SPACY_NER_FILE_NORMALISED = _HERE / "ner" / "ner_results_v3_normalised.json"
#
# Then in load_cti_events():
#   spacy_path = _SPACY_NER_FILE_NORMALISED if _SPACY_NER_FILE_NORMALISED.exists() \
#                else _SPACY_NER_FILE
#
# This means:
#   - If you've run normalise_techniques.py → uses the richer normalised version
#   - If you haven't → falls back to the raw spaCy output + static keyword map
#   No breaking change to existing behaviour.


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="normalise_techniques",
        description="One-time LLM normalisation of spaCy attack technique labels to MITRE T-codes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Process only the first 5 events and print results without saving.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=50,
        help="Log progress every N events (default: 50).",
    )
    args = parser.parse_args()

    run_normalisation(dry_run=args.dry_run, batch_size=args.batch)