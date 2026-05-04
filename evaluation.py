"""
CTI Recommendation Engine — Evaluation Script (DEV-48)
=======================================================

Purpose
-------
Evaluates and compares recommendation engine outputs across multiple
organisation profiles. Answers three research questions:

  1. Does the engine produce meaningfully different results for different
     organisation types? (cross-org differentiation via Overlap@10)

  2. How much does each scoring component contribute to the final ranking?
     (component contribution analysis: cosine vs CPE vs MITRE)

  3. Does MITRE ATT&CK matching improve recommendations over TF-IDF alone?
     (ablation study: score_no_mitre vs score_with_mitre)

Outputs
-------
  - Console report printed to terminal
  - data/recommendations/evaluation_report_<STAMP>.json  — structured results
  - data/recommendations/evaluation_report_<STAMP>.txt   — human-readable report

Usage
-----
    python evaluation.py
    python evaluation.py --profiles ORG-EN-001 ORG-SB-99
    python evaluation.py --top-n 20 --min-score 0.0

Dependencies
------------
    pip install scikit-learn numpy
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------- #
# Path setup
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

# All symbols imported from recommendation_engine — no mitre_matcher dependency
from recommendation_engine import (
    load_org_profile,
    load_cti_events,
    list_available_profiles,
    _profile_to_document,
    _cti_event_to_document,
    _compute_cpe_boost,
    compute_mitre_score,
    explain_mitre_matches,
    SEVERITY_WEIGHTS,
    _OUTPUT_DIR,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("Evaluation")

_REPORT_DIR = _OUTPUT_DIR


# ============================================================================ #
# Score computation with per-component breakdown
# ============================================================================ #

def score_with_breakdown(
    profile:    Dict[str, Any],
    cti_events: List[Dict[str, Any]],
    top_n:      int   = 20,
    min_score:  float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Run the full scoring pipeline and return per-event score breakdowns.

    This mirrors compute_recommendations() in recommendation_engine.py but
    exposes each component separately so the ablation analysis can compare
    score_no_mitre vs score_with_mitre for every event.

    Returns:
        List of result dicts, ranked by score_with_mitre descending.
        Each dict contains: event_id, title, severity, cosine_sim, cpe_boost,
        mitre_bonus, severity_mult, score_no_mitre, score_with_mitre,
        mitre_matches, rank.
    """
    org_doc  = _profile_to_document(profile)
    cti_docs = [_cti_event_to_document(ev.get("entities", {})) for ev in cti_events]

    non_empty       = [i for i, d in enumerate(cti_docs) if d.strip()]
    events_filtered = [cti_events[i] for i in non_empty]

    if not non_empty:
        return []

    corpus = [org_doc] + [cti_docs[i] for i in non_empty]

    # Match ngram_range used in recommendation_engine.py
    vectorizer   = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    results = []
    for i, event in enumerate(events_filtered):
        entities    = event.get("entities", {})
        base_sim    = float(similarities[i])
        cpe_boost   = _compute_cpe_boost(profile, entities)
        mitre_bonus = compute_mitre_score(profile, entities)
        severity    = entities.get("severity", "unknown").lower()
        multiplier  = SEVERITY_WEIGHTS.get(severity, 0.5)

        score_base = (base_sim + cpe_boost) * multiplier * 100           # TF-IDF + CPE only
        score_full = (base_sim + cpe_boost + mitre_bonus) * multiplier * 100  # + MITRE

        if score_full < min_score:
            continue

        results.append({
            "event_id":         event.get("event_id", ""),
            "title":            event.get("title", "")[:80],
            "severity":         severity,
            "cosine_sim":       round(base_sim,    4),
            "cpe_boost":        round(cpe_boost,   4),
            "mitre_bonus":      round(mitre_bonus, 4),
            "severity_mult":    multiplier,
            "score_no_mitre":   round(score_base, 3),
            "score_with_mitre": round(score_full, 3),
            "mitre_matches":    explain_mitre_matches(profile, entities),
        })

    results.sort(key=lambda r: r["score_with_mitre"], reverse=True)
    for rank, r in enumerate(results[:top_n], start=1):
        r["rank"] = rank

    return results[:top_n]


# ============================================================================ #
# Metric functions
# ============================================================================ #

def overlap_at_k(
    results_a: List[Dict],
    results_b: List[Dict],
    k:         int = 10,
) -> float:
    """
    Jaccard overlap between the top-k event IDs of two result lists.

    0.0 = completely different recommendations (ideal — means the engine
          differentiates well between org types).
    1.0 = identical top-k (engine is not personalising).
    """
    ids_a = {r["event_id"] for r in results_a[:k]}
    ids_b = {r["event_id"] for r in results_b[:k]}
    if not ids_a and not ids_b:
        return 1.0
    return len(ids_a & ids_b) / len(ids_a | ids_b)


def score_lift_from_mitre(results: List[Dict]) -> Dict[str, Any]:
    """
    Measure how much the MITRE bonus changed scores and ranking.

    Returns:
        mean_lift     : average absolute score increase from the MITRE bonus
        max_lift      : largest single-event score increase
        events_lifted : how many events received a non-zero MITRE bonus
        rank_changes  : how many events moved to a different rank vs TF-IDF-only order
    """
    if not results:
        return {}

    lifts = [r["score_with_mitre"] - r["score_no_mitre"] for r in results]

    # Rebuild ranking using score_no_mitre to count rank changes
    no_mitre_order = sorted(results, key=lambda r: r["score_no_mitre"], reverse=True)
    no_mitre_ranks = {r["event_id"]: i + 1 for i, r in enumerate(no_mitre_order)}

    rank_changes = sum(
        1 for r in results
        if abs(r["rank"] - no_mitre_ranks.get(r["event_id"], r["rank"])) > 0
    )

    return {
        "mean_lift":     round(float(np.mean(lifts)), 3),
        "max_lift":      round(float(np.max(lifts)),  3),
        "events_lifted": sum(1 for l in lifts if l > 0),
        "rank_changes":  rank_changes,
    }


def component_contribution(results: List[Dict]) -> Dict[str, float]:
    """
    Average percentage contribution of each scoring component to the raw score.

    Answers: is the engine mostly driven by TF-IDF, CPE matches, or MITRE?
    """
    if not results:
        return {}

    rows = []
    for r in results:
        total = r["cosine_sim"] + r["cpe_boost"] + r["mitre_bonus"]
        if total == 0:
            continue
        rows.append({
            "cosine_pct": r["cosine_sim"]  / total * 100,
            "cpe_pct":    r["cpe_boost"]   / total * 100,
            "mitre_pct":  r["mitre_bonus"] / total * 100,
        })

    if not rows:
        return {"cosine_avg_pct": 100.0, "cpe_avg_pct": 0.0, "mitre_avg_pct": 0.0}

    return {
        "cosine_avg_pct": round(float(np.mean([r["cosine_pct"] for r in rows])), 1),
        "cpe_avg_pct":    round(float(np.mean([r["cpe_pct"]    for r in rows])), 1),
        "mitre_avg_pct":  round(float(np.mean([r["mitre_pct"]  for r in rows])), 1),
    }


def mitre_coverage(results: List[Dict]) -> Dict[str, Any]:
    """
    What fraction of top-N results have at least one MITRE technique or actor match,
    and which techniques were most frequently matched.
    """
    total      = len(results)
    with_mitre = sum(1 for r in results if r["mitre_bonus"] > 0)

    # Collect cti_technique values from all mitre_matches across all results
    matched_techniques: List[str] = []
    for r in results:
        for m in r.get("mitre_matches", []):
            tech = m.get("cti_technique", "")
            if tech:
                matched_techniques.append(tech)

    return {
        "total_results":      total,
        "with_mitre_match":   with_mitre,
        "coverage_pct":       round(with_mitre / total * 100, 1) if total else 0.0,
        "top_techniques_hit": Counter(matched_techniques).most_common(5),
    }


def severity_distribution(results: List[Dict]) -> Dict[str, int]:
    """Count how many top-N results fall into each severity tier."""
    return dict(Counter(r["severity"] for r in results))


# ============================================================================ #
# Report formatting
# ============================================================================ #

def _fmt_table(
    headers:   List[str],
    rows:      List[List[str]],
    col_width: int = 16,
) -> str:
    """Build a plain-text fixed-width table."""
    def pad(s: Any, w: int) -> str:
        return str(s)[:w].ljust(w)

    sep        = "+" + "+".join("-" * (col_width + 2) for _ in headers) + "+"
    header_row = "|" + "|".join(f" {pad(h, col_width)} " for h in headers) + "|"
    lines      = [sep, header_row, sep]
    for row in rows:
        lines.append("|" + "|".join(f" {pad(c, col_width)} " for c in row) + "|")
    lines.append(sep)
    return "\n".join(lines)


def build_text_report(
    org_ids:         List[str],
    cti_event_count: int,
    top_n:           int,
    profile_results: Dict[str, List[Dict]],
    metrics:         Dict[str, Any],
    overlap_matrix:  Dict[str, float],
) -> str:
    """Build the full human-readable evaluation report string."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: List[str] = []

    lines += [
        "=" * 70,
        "  CTI Recommendation Engine — Evaluation Report  (DEV-48)",
        f"  Generated      : {stamp}",
        f"  Organisations  : {', '.join(org_ids)}",
        f"  CTI events     : {cti_event_count}",
        f"  Top-N analysed : {top_n}",
        "=" * 70,
    ]

    # ------------------------------------------------------------------ #
    # Section 1 — Per-org top-10 results table
    # ------------------------------------------------------------------ #
    lines += ["", "SECTION 1 — Top-10 recommendations per organisation", "-" * 70]

    for org_id, results in profile_results.items():
        industry = metrics[org_id].get("industry", "")
        lines += [f"\n  {org_id}  ({industry})", ""]

        rows = []
        for r in results[:10]:
            mitre_hit = "yes" if r["mitre_bonus"] > 0 else "-"
            rows.append([
                str(r["rank"]),
                f"{r['score_with_mitre']:.1f}",
                r["severity"],
                mitre_hit,
                r["title"][:30],
            ])

        lines.append(_fmt_table(
            ["Rank", "Score", "Severity", "MITRE", "Title"],
            rows,
            col_width=14,
        ))

    # ------------------------------------------------------------------ #
    # Section 2 — Cross-org differentiation
    # ------------------------------------------------------------------ #
    lines += ["", "SECTION 2 — Cross-organisation differentiation (Overlap@10)", "-" * 70, ""]

    if overlap_matrix:
        for pair, overlap in overlap_matrix.items():
            a, b     = pair.split("_vs_")
            judgment = "PASS — engine differentiates well" if overlap < 0.3 \
                else   "WARN — high overlap, profiles may need more distinct terms"
            lines.append(f"  {a}  vs  {b}")
            lines.append(f"    Overlap@10 : {overlap:.2%}  [{judgment}]")
            lines.append("")
    else:
        lines.append("  (Need 2+ organisations to compute overlap)")

    # ------------------------------------------------------------------ #
    # Section 3 — Ablation: MITRE matching contribution
    # ------------------------------------------------------------------ #
    lines += ["", "SECTION 3 — Ablation study: MITRE ATT&CK matching contribution", "-" * 70,
              "  Question: does adding MITRE matching improve over TF-IDF + CPE alone?", ""]

    for org_id, m in metrics.items():
        lift    = m.get("score_lift",      {})
        contrib = m.get("component_contrib", {})
        cov     = m.get("mitre_coverage",  {})
        total   = m.get("total_results",   0)

        lines.append(f"  {org_id}  ({m.get('industry', '')})")

        if lift.get("events_lifted", 0) > 0:
            lines += [
                f"    Events improved by MITRE  : {lift['events_lifted']} / {total}",
                f"    Mean score lift            : +{lift['mean_lift']} points",
                f"    Max lift (single event)    : +{lift['max_lift']} points",
                f"    Rank changes caused        : {lift['rank_changes']}",
                f"    MITRE coverage in top-{top_n}  : {cov.get('coverage_pct', 0)}%",
            ]
        else:
            lines += [
                "    No MITRE bonus applied.",
                "    Check that threat_landscape in the profile uses recognised",
                "    technique IDs (e.g. T1078) or keywords (e.g. 'ransomware').",
            ]

        lines += [
            "",
            "    Average score component breakdown (% of raw pre-severity score):",
            f"      TF-IDF cosine : {contrib.get('cosine_avg_pct', 0):.1f}%",
            f"      CPE boost     : {contrib.get('cpe_avg_pct',    0):.1f}%",
            f"      MITRE bonus   : {contrib.get('mitre_avg_pct',  0):.1f}%",
        ]

        top_techs = cov.get("top_techniques_hit", [])
        if top_techs:
            lines += [
                "",
                "    Most frequently matched techniques/actors:",
            ]
            for tech, count in top_techs:
                lines.append(f"      {tech:20s} : {count} event(s)")

        lines.append("")

    # ------------------------------------------------------------------ #
    # Section 4 — Severity distribution
    # ------------------------------------------------------------------ #
    lines += ["SECTION 4 — Severity distribution in top-N results", "-" * 70, ""]

    sev_rows = []
    for org_id, results in profile_results.items():
        dist = severity_distribution(results)
        sev_rows.append([
            org_id,
            str(dist.get("critical", 0)),
            str(dist.get("high",     0)),
            str(dist.get("medium",   0)),
            str(dist.get("low",      0)),
            str(dist.get("unknown",  0)),
        ])

    lines.append(_fmt_table(
        ["Org ID", "Critical", "High", "Medium", "Low", "Unknown"],
        sev_rows,
        col_width=14,
    ))

    # ------------------------------------------------------------------ #
    # Section 5 — Key findings summary
    # ------------------------------------------------------------------ #
    lines += ["", "SECTION 5 — Key findings", "-" * 70, ""]

    for pair, overlap in overlap_matrix.items():
        a, b = pair.split("_vs_")
        if overlap < 0.3:
            lines.append(
                f"  [PASS] Differentiation: top-10 overlap between {a} and {b} "
                f"is {overlap:.0%}. The engine produces sector-specific results."
            )
        else:
            lines.append(
                f"  [WARN] Differentiation: top-10 overlap is {overlap:.0%}. "
                "Consider adding more sector-specific terms to org profiles."
            )

    for org_id, m in metrics.items():
        lift = m.get("score_lift", {})
        cov  = m.get("mitre_coverage", {})
        if lift.get("events_lifted", 0) > 0:
            lines.append(
                f"  [PASS] MITRE matching ({org_id}): improved {lift['events_lifted']} events, "
                f"max lift +{lift['max_lift']} pts, {cov.get('coverage_pct', 0)}% of top-N matched."
            )
        else:
            lines.append(
                f"  [NOTE] MITRE matching ({org_id}): no bonus applied. "
                "Review threat_landscape entries in the org profile."
            )

    lines += ["", "=" * 70, "  End of report", "=" * 70, ""]
    return "\n".join(lines)


# ============================================================================ #
# Main evaluation runner
# ============================================================================ #

def run_evaluation(
    org_ids:   Optional[List[str]] = None,
    top_n:     int   = 20,
    min_score: float = 0.0,
    save:      bool  = True,
) -> Dict[str, Any]:
    """
    Run the full evaluation across one or more organisation profiles.

    Args:
        org_ids:   Org IDs to evaluate. Defaults to all available profiles.
        top_n:     Recommendations per org to analyse.
        min_score: Minimum score threshold (0-100).
        save:      Write JSON and TXT reports to data/recommendations/.

    Returns:
        Dict with per-org results and all computed metrics.
    """
    # Resolve org list
    if not org_ids:
        available = list_available_profiles()
        if not available:
            print("No organisation profiles found. Add JSON files to Profiling/Instances/")
            return {}
        org_ids = [p["org_id"] for p in available]

    print(f"\n{'='*65}")
    print(f"  CTI Recommendation Evaluation — DEV-48")
    print(f"  Evaluating {len(org_ids)} org(s): {', '.join(org_ids)}")
    print(f"{'='*65}\n")

    # Load CTI events once — shared across all org evaluations
    print("  Loading CTI events...")
    try:
        cti_events = load_cti_events()
    except FileNotFoundError as exc:
        print(f"  ERROR: {exc}")
        return {}
    print(f"  Loaded {len(cti_events)} events\n")

    profile_results: Dict[str, List[Dict]] = {}
    metrics:         Dict[str, Any]        = {}

    for org_id in org_ids:
        print(f"  Scoring for {org_id}...")
        try:
            profile = load_org_profile(org_id)
        except FileNotFoundError as exc:
            print(f"    SKIP: {exc}")
            continue

        results = score_with_breakdown(profile, cti_events, top_n=top_n, min_score=min_score)
        profile_results[org_id] = results
        industry = profile.get("organizational_context", {}).get("industry_sector", "")

        metrics[org_id] = {
            "industry":          industry,
            "total_results":     len(results),
            "severity_dist":     severity_distribution(results),
            "score_lift":        score_lift_from_mitre(results),
            "component_contrib": component_contribution(results),
            "mitre_coverage":    mitre_coverage(results),
        }

        if results:
            top = results[0]
            print(f"    Top result : score={top['score_with_mitre']:.2f}  "
                  f"severity={top['severity']}  \"{top['title'][:50]}\"")

        cov = metrics[org_id]["mitre_coverage"]
        print(f"    MITRE coverage : {cov.get('coverage_pct', 0)}% of top-{top_n}\n")

    if not profile_results:
        print("  No results to report.")
        return {}

    # Compute pairwise Overlap@10
    org_list = list(profile_results.keys())
    overlap_matrix: Dict[str, float] = {}
    for i in range(len(org_list)):
        for j in range(i + 1, len(org_list)):
            a, b = org_list[i], org_list[j]
            overlap_matrix[f"{a}_vs_{b}"] = round(
                overlap_at_k(profile_results[a], profile_results[b], k=10), 4
            )

    # Build the full text report
    report_text = build_text_report(
        org_ids         = org_ids,
        cti_event_count = len(cti_events),
        top_n           = top_n,
        profile_results = profile_results,
        metrics         = metrics,
        overlap_matrix  = overlap_matrix,
    )

    # Print to terminal
    print(report_text)

    # Assemble JSON payload
    payload: Dict[str, Any] = {
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "org_ids":         org_ids,
        "cti_event_count": len(cti_events),
        "top_n":           top_n,
        "overlap_matrix":  overlap_matrix,
        "per_org": {
            org_id: {
                "metrics":     metrics[org_id],
                "top_results": results,
            }
            for org_id, results in profile_results.items()
        },
    }

    # Save reports
    if save:
        _REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp     = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        json_path = _REPORT_DIR / f"evaluation_report_{stamp}.json"
        txt_path  = _REPORT_DIR / f"evaluation_report_{stamp}.txt"

        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        with txt_path.open("w", encoding="utf-8") as fh:
            fh.write(report_text)

        print(f"  Reports saved:")
        print(f"    JSON : {json_path}")
        print(f"    TXT  : {txt_path}")
        print(f"{'='*65}\n")

    return payload


# ============================================================================ #
# CLI
# ============================================================================ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="evaluation",
        description="DEV-48: Evaluate and compare CTI recommendation engine outputs.",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=None,
        metavar="ORG_ID",
        help="Org IDs to evaluate (default: all available profiles).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of recommendations per org to analyse (default: 20).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Minimum score threshold for inclusion (default: 0.0).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write report files to disk.",
    )
    args = parser.parse_args()

    run_evaluation(
        org_ids   = args.profiles,
        top_n     = args.top_n,
        min_score = args.min_score,
        save      = not args.no_save,
    )