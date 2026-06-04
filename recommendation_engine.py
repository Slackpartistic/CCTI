"""
CTI Recommendation Engine — DEV-48
====================================

User Story
----------
As system developers, we want to generate recommendations based on CTI data
so that organisations can identify relevant threats according to their context.

Acceptance Criteria
-------------------
1. Organisation profiles (e.g., industry, technologies) are defined
       -> Loaded from Profiling/Instances/*.json, validated against schema
2. CTI entities are matched with organisation profiles
       -> TF-IDF cosine similarity + CPE asset boost + MITRE ATT&CK / actor matching
3. Relevant threats are identified
       -> Score threshold filtering + descending rank
4. Recommendation results are generated and structured
       -> Saved to JSON + optional LLM plain-English explanation per threat

Algorithm
---------
    Final Score = (cosine_sim + cpe_boost + mitre_bonus) x severity_multiplier x 100

    cosine_sim        : TF-IDF vector distance between org doc and CTI event doc
    cpe_boost         : bonus when CTI technology matches an org asset name or CPE fragment,
                        scaled by asset criticality (1-5), capped at 3 hits x 0.25
    mitre_bonus       : bonus for exact MITRE technique ID overlap (0.20 each) plus
                        threat actor name overlap (0.30 each), capped at 0.60 total.
                        Technique extraction handles both bare T-codes ("T1078") and
                        common CTI keywords ("phishing", "ransomware") so the bonus
                        applies whether the NER source was the LLM or spaCy pipeline.
    severity_multiplier: critical=1.5, high=1.2, medium=1.0, low=0.8, unknown=0.5

Dependencies
------------
    pip install scikit-learn numpy

Optional (LLM explanations):
    pip install ollama
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================================ #
# Logging
# ============================================================================ #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("RecommendationEngine")


# ============================================================================ #
# Path configuration
# ============================================================================ #

_HERE = Path(__file__).resolve().parent

# NER result files — both pipelines are merged (LLM takes priority on conflict)
_LLM_NER_FILE              = _HERE / "Machine learning" / "cti_ner_results_v2.json"
_SPACY_NER_FILE            = _HERE / "ner" / "ner_results_v3.json"
# Normalised spaCy output — produced by normalise_techniques.py (preferred over raw)
_SPACY_NER_FILE_NORMALISED = _HERE / "ner" / "ner_results_v3_normalised.json"

# Organisation profiles directory
_PROFILES_DIR = _HERE / "Profiling" / "Instances"

# Recommendation output directory
_OUTPUT_DIR = _HERE / "data" / "recommendations"

# Ollama model (override via environment variable if needed)
_OLLAMA_MODEL = os.getenv("CTI_OLLAMA_MODEL", "deepseek-r1:14b")

# Scoring thresholds (overridable via environment)
_MIN_SCORE   = float(os.getenv("CTI_REC_MIN_SCORE",   "1.0"))
_TOP_N       = int(os.getenv("CTI_REC_TOP_N",         "20"))
_CPE_BOOST   = float(os.getenv("CTI_REC_CPE_BOOST",   "0.25"))
_MITRE_BOOST = float(os.getenv("CTI_REC_MITRE_BOOST", "0.20"))
_MITRE_CAP   = float(os.getenv("CTI_REC_MITRE_CAP",   "0.60"))
_SPECIFICITY_FLOOR = float(os.getenv("CTI_REC_SPECIFICITY_FLOOR", "0.35"))

_GENERIC_THREAT_TERMS = {
    "ransomware",
    "phishing",
    "malware",
    "spear-phishing",
    "spear-phishing attacks",
    "watering-hole attacks",
    "credential theft",
    "carding",
}


# ============================================================================ #
# Severity multipliers
# ============================================================================ #

SEVERITY_WEIGHTS: Dict[str, float] = {
    "critical": 1.5,
    "high":     1.2,
    "medium":   1.0,
    "low":      0.8,
    "unknown":  0.5,
}


# ============================================================================ #
# MITRE ATT&CK keyword → technique ID mapping
#
# Covers the most common terms produced by the spaCy NER pipeline, which
# outputs human-readable labels rather than T-codes. The LLM pipeline
# (DeepSeek) generally outputs T-codes directly, so those are picked up
# by the regex. This mapping bridges the gap between the two NER sources.
#
# Source: MITRE ATT&CK v14 technique names and common threat intel aliases.
# ============================================================================ #

_KEYWORD_TO_TECHNIQUE: Dict[str, str] = {
    # Initial access
    "phishing":                 "T1566",
    "spearphishing":            "T1566.001",
    "spear phishing":           "T1566.001",
    "watering hole":            "T1189",
    "drive-by":                 "T1189",
    "drive by":                 "T1189",
    "supply chain":             "T1195",
    "valid accounts":           "T1078",
    "default accounts":         "T1078.001",
    "brute force":              "T1110",
    "password spraying":        "T1110.003",
    "credential stuffing":      "T1110.004",
    "exploit public":           "T1190",
    "external remote services": "T1133",
    "rdp":                      "T1021.001",
    # Execution
    "powershell":               "T1059.001",
    "command line":             "T1059",
    "cmd":                      "T1059.003",
    "bash":                     "T1059.004",
    "macro":                    "T1204.002",
    "malicious macro":          "T1204.002",
    "script":                   "T1059",
    "wmi":                      "T1047",
    "scheduled task":           "T1053.005",
    # Persistence
    "backdoor":                 "T1505",
    "web shell":                "T1505.003",
    "webshell":                 "T1505.003",
    "account manipulation":     "T1098",
    # Privilege escalation
    "privilege escalation":     "T1068",
    "token impersonation":      "T1134",
    "bypass uac":               "T1548.002",
    # Defence evasion
    "obfuscation":              "T1027",
    "masquerading":             "T1036",
    "rootkit":                  "T1014",
    "process injection":        "T1055",
    "dll injection":            "T1055.001",
    "indicator removal":        "T1070",
    "log clearing":             "T1070.001",
    "disable security tools":   "T1562",
    # Credential access
    "credential dumping":       "T1003",
    "mimikatz":                 "T1003.001",
    "lsass":                    "T1003.001",
    "pass the hash":            "T1550.002",
    "kerberoasting":            "T1558.003",
    "keylogger":                "T1056.001",
    # Discovery
    "network scanning":         "T1046",
    "port scan":                "T1046",
    "account discovery":        "T1087",
    # Lateral movement
    "lateral movement":         "T1021",
    "remote services":          "T1021",
    "smb":                      "T1021.002",
    # Exfiltration
    "exfiltration":             "T1041",
    "data exfiltration":        "T1041",
    "dns tunnelling":           "T1048.001",
    "dns tunneling":            "T1048.001",
    # Impact
    "ransomware":               "T1486",
    "data encrypted":           "T1486",
    "disk wipe":                "T1561",
    "denial of service":        "T1499",
    "dos":                      "T1499",
    # Command and control
    "c2":                       "T1071",
    "c&c":                      "T1071",
    "command and control":      "T1071",
    "beaconing":                "T1071",
    "domain fronting":          "T1090.004",
    # ICS / OT (energy sector)
    "scada":                    "T0800",
    "ics":                      "T0800",
    "modbus":                   "T0871",
    "dnp3":                     "T0871",
}

# Compiled keyword patterns, sorted longest-first to prevent shorter substrings
# matching before more specific longer ones (e.g. "spear phishing" before "phishing")
_KEYWORD_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE), tid)
    for kw, tid in sorted(_KEYWORD_TO_TECHNIQUE.items(), key=lambda x: -len(x[0]))
]

# Regex to extract bare MITRE T-codes (T1078, T1059.001 etc.)
_MITRE_TCODE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _profile_match_frequencies() -> Tuple[Counter[str], Counter[str]]:
    """Return how common each tracked technique/actor is across org profiles.

    Common entries such as phishing/ransomware are background risk signals;
    rare entries are stronger evidence that a CTI event is truly specific to
    one organisation's context.
    """
    technique_counts: Counter[str] = Counter()
    actor_counts: Counter[str] = Counter()
    if not _PROFILES_DIR.is_dir():
        return technique_counts, actor_counts

    from crypto_utils import decrypt_json
    for path in sorted(_PROFILES_DIR.glob("*.json")):
        try:
            profile = decrypt_json(path)
        except Exception:
            continue

        tracked = profile.get("risk_profile", {}).get("threat_landscape", [])
        technique_counts.update(extract_techniques(tracked))
        actor_counts.update(
            item.lower().strip()
            for item in tracked
            if not _MITRE_TCODE_RE.search(str(item))
            and item.lower().strip() not in _GENERIC_THREAT_TERMS
        )

    return technique_counts, actor_counts


def _specificity_weight(counter: Counter[str], key: str) -> float:
    """Downweight profile-wide common matches while preserving rare signals."""
    freq = counter.get(key, 0)
    if freq <= 1:
        return 1.0
    return max(_SPECIFICITY_FLOOR, 1.0 / math.sqrt(freq))


# ============================================================================ #
# Organisation profile loader
# ============================================================================ #

def load_org_profile(org_id: str) -> Dict[str, Any]:
    """
    Load an organisation profile from Profiling/Instances/ by matching org_id.

    Args:
        org_id: Unique organisation identifier (e.g. "ORG-SB-99").

    Returns:
        Parsed and validated profile dict.

    Raises:
        FileNotFoundError: No matching profile found.
        ValueError: Profile is missing required fields.
    """
    if not _PROFILES_DIR.is_dir():
        raise FileNotFoundError(
            f"Profiles directory not found: {_PROFILES_DIR}\n"
            "Expected layout: Profiling/Instances/*.json"
        )

    from crypto_utils import decrypt_json
    for path in sorted(_PROFILES_DIR.glob("*.json")):
        try:
            profile = decrypt_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable profile %s: %s", path.name, exc)
            continue

        if profile.get("metadata", {}).get("org_id") == org_id:
            logger.info("Loaded profile '%s' from %s", org_id, path.name)
            _validate_profile(profile)
            return profile

    raise FileNotFoundError(
        f"No profile found with org_id='{org_id}' under {_PROFILES_DIR}\n"
        f"Available: {[p.name for p in _PROFILES_DIR.glob('*.json')]}"
    )


def list_available_profiles() -> List[Dict[str, str]]:
    """Return a summary of all profiles in Profiling/Instances/."""
    if not _PROFILES_DIR.is_dir():
        return []

    from crypto_utils import decrypt_json
    summaries = []
    for path in sorted(_PROFILES_DIR.glob("*.json")):
        try:
            profile = decrypt_json(path)
            summaries.append({
                "org_id":          profile.get("metadata", {}).get("org_id", "unknown"),
                "industry_sector": profile.get("organizational_context", {}).get("industry_sector", "unknown"),
                "filename":        path.name,
            })
        except Exception:
            pass
    return summaries


def _validate_profile(profile: Dict[str, Any]) -> None:
    for key in ["metadata", "organizational_context", "technology_stack", "risk_profile"]:
        if key not in profile:
            raise ValueError(f"Organisation profile missing required field: '{key}'")


# ============================================================================ #
# NER result loader — merges both pipeline outputs
# ============================================================================ #

def load_cti_events(
    llm_ner_path:   Path = _LLM_NER_FILE,
    spacy_ner_path: Path = _SPACY_NER_FILE,
) -> List[Dict[str, Any]]:
    """
    Load and merge NER results from both pipelines into one deduplicated list.

    Load order:
        1. spaCy results loaded first (lower priority)
        2. LLM (DeepSeek) results loaded second — overwrites spaCy on same event_id

    For spaCy results, the normalised file (ner_results_v3_normalised.json)
    is preferred over the raw file if it exists. The normalised file has
    attack_techniques converted to canonical T-codes by normalise_techniques.py.
    If the normalised file does not exist, the raw file is used and the static
    keyword dictionary in extract_techniques() acts as the fallback.

    This means richer LLM extractions win on conflict, while spaCy fills in
    any events the LLM pipeline did not process.
    """
    events_by_id: Dict[str, Dict[str, Any]] = {}

    # Prefer normalised spaCy output if it exists, otherwise use raw
    effective_spacy_path = (
        _SPACY_NER_FILE_NORMALISED
        if _SPACY_NER_FILE_NORMALISED.exists()
        else spacy_ner_path
    )
    if effective_spacy_path != spacy_ner_path:
        logger.info("Using normalised spaCy NER file (run normalise_techniques.py to update)")

    if effective_spacy_path.exists():
        try:
            with effective_spacy_path.open("r", encoding="utf-8") as fh:
                for ev in json.load(fh):
                    eid = str(ev.get("event_id", ""))
                    if eid:
                        events_by_id[eid] = ev
            logger.info("Loaded spaCy NER from %s", effective_spacy_path.name)
        except Exception as exc:
            logger.warning("Could not read spaCy NER file: %s", exc)

    if llm_ner_path.exists():
        try:
            with llm_ner_path.open("r", encoding="utf-8") as fh:
                for ev in json.load(fh):
                    eid = str(ev.get("event_id", ""))
                    if eid:
                        events_by_id[eid] = ev
            logger.info("Loaded LLM NER from %s", llm_ner_path.name)
        except Exception as exc:
            logger.warning("Could not read LLM NER file: %s", exc)

    if not events_by_id:
        raise FileNotFoundError(
            "No NER result files found. Run CTI_pipeline.py or ner_cti.py first.\n"
            f"  LLM NER  : {llm_ner_path}\n"
            f"  spaCy NER: {spacy_ner_path}"
        )

    merged = list(events_by_id.values())
    logger.info("Merged corpus: %d unique CTI events", len(merged))
    return merged


# ============================================================================ #
# Document builders for TF-IDF
# ============================================================================ #

def _profile_to_document(profile: Dict[str, Any]) -> str:
    """
    Convert an organisation profile to a flat text string for TF-IDF.

    Industry sector is repeated 3x to weight it above individual technology
    terms — it is the single most discriminating dimension for threat relevance.
    """
    ctx   = profile.get("organizational_context", {})
    stack = profile.get("technology_stack", {})
    risk  = profile.get("risk_profile", {})

    # Repeat industry to boost its weight in TF-IDF vector space
    industry     = ctx.get("industry_sector", "")
    industry_text = (industry + " ") * 3

    asset_names      = [a.get("asset_name", "") for a in stack.get("assets", [])]
    threat_landscape = " ".join(risk.get("threat_landscape", []))
    critical_assets  = " ".join(risk.get("critical_assets",  []))

    return f"{industry_text} {' '.join(asset_names)} {threat_landscape} {critical_assets}".lower()


def _cti_event_to_document(entities: Dict[str, Any]) -> str:
    """Convert a CTI event's NER entities to a flat text string for TF-IDF."""
    techs   = " ".join(entities.get("technologies",      []))
    inds    = " ".join(entities.get("industries",        []))
    attacks = " ".join(entities.get("attack_techniques", []))
    actors  = " ".join(entities.get("threat_actors",     []))
    return f"{techs} {inds} {attacks} {actors}".lower()


# ============================================================================ #
# Entity confidence lookup
# ============================================================================ #

def _get_entity_confidence(entities: Dict[str, Any], bucket: str, text: str) -> float:
    """
    Return the confidence score for a specific entity from entity_details.

    Falls back to 0.7 when no matching detail record exists (e.g. for events
    produced by an older NER run that pre-dates the entity_details field).

    Args:
        entities: The entities dict from a CTI event.
        bucket:   The entity bucket to search (e.g. "threat_actors", "attack_techniques").
        text:     The entity text to look up (case-insensitive).

    Returns:
        Confidence float in [0.0, 1.0], defaulting to 0.7 if not found.
    """
    text_lower = text.lower()
    for detail in entities.get("entity_details", []):
        if detail.get("bucket") == bucket and detail.get("text", "").lower() == text_lower:
            return float(detail.get("confidence", 0.7))
    return 0.7


# ============================================================================ #
# CPE / asset name boost
# ============================================================================ #

def _compute_cpe_boost(
    profile:         Dict[str, Any],
    entities:        Dict[str, Any],
    boost_per_match: float = _CPE_BOOST,
) -> float:
    """
    Return an additive bonus when CTI technologies match org assets.

    Matching: asset_name substring match OR CPE product field match.
    Bonus per match is scaled by asset criticality (1-5).
    Total capped at 3 effective hits x boost_per_match.
    """
    assets = profile.get("technology_stack", {}).get("assets", [])
    cti_techs_lower = {t.lower() for t in entities.get("technologies", [])}

    if not assets or not cti_techs_lower:
        return 0.0

    # Build a map from lowercased tech name → original casing (for confidence lookup)
    cti_techs_map = {t.lower(): t for t in entities.get("technologies", [])}

    hits = 0.0
    for asset in assets:
        asset_name = asset.get("asset_name", "").lower()
        criticality = asset.get("criticality", 1)

        # Extract product field from CPE 2.3 string: cpe:2.3:a:<vendor>:<product>:...
        cpe_product = ""
        cpe_parts = asset.get("cpe", "").split(":")
        if len(cpe_parts) >= 5:
            cpe_product = cpe_parts[4].replace("_", " ").lower()

        matched_tech = next(
            (
                tech for tech in cti_techs_map
                if asset_name in tech or tech in asset_name or
                (cpe_product and (cpe_product in tech or tech in cpe_product))
            ),
            None,
        )

        if matched_tech is not None:
            confidence = _get_entity_confidence(
                entities, "technologies", cti_techs_map[matched_tech]
            )
            hits += (criticality / 5.0) * confidence

        if hits >= 3.0:
            break

    return min(hits * boost_per_match, 3 * boost_per_match)


# ============================================================================ #
# MITRE ATT&CK / threat actor matching
# ============================================================================ #

def extract_techniques(text_or_list: str | List[str]) -> Set[str]:
    """
    Extract normalised MITRE technique IDs from a string or list of strings.

    Handles three input formats:
        - Bare T-codes       : "T1078", "T1059.001"
        - Labelled T-codes   : "T1078 - Valid Accounts"
        - CTI keywords       : "phishing", "ransomware", "credential dumping"
        - Mixed lists        : ["T1078 - Valid Accounts", "brute force", "APT33"]

    The keyword mapping bridges the gap between the LLM pipeline (outputs
    T-codes) and the spaCy pipeline (outputs human-readable labels).

    Returns:
        Set of uppercase canonical technique IDs e.g. {"T1566", "T1078"}.
    """
    combined = " | ".join(str(x) for x in text_or_list) \
        if isinstance(text_or_list, list) else str(text_or_list)

    techniques: Set[str] = set()

    # 1. Bare or labelled T-codes
    for match in _MITRE_TCODE_RE.finditer(combined):
        techniques.add(match.group(0).upper())

    # 2. Keyword mapping (sorted longest-first to avoid substring collisions)
    for pattern, technique_id in _KEYWORD_PATTERNS:
        if pattern.search(combined):
            techniques.add(technique_id.upper())

    return techniques


def compute_mitre_score(
    profile:         Dict[str, Any],
    entities:        Dict[str, Any],
    boost_per_match: float = _MITRE_BOOST,
    max_bonus:       float = _MITRE_CAP,
) -> float:
    """
    Compute an additive MITRE ATT&CK relevance bonus for one CTI event.

    Scoring:
        - Each matched MITRE technique ID   : +boost_per_match (default 0.20)
        - Each matched threat actor name    : +boost_per_match x 1.5 (default 0.30)
          (actors weighted higher — a named actor match is very specific)

    Total bonus capped by CTI_REC_MITRE_CAP (default 0.60). The lower default
    keeps common techniques such as phishing/ransomware from dominating TF-IDF
    and asset-context signals across every organisation profile.

    The org's threat_landscape field is split into:
        - T-code entries : "T1078 - Valid Accounts", "T1059"
        - Actor entries  : entries without a T-code pattern, e.g. "APT33", "FIN7"
    """
    tracked = profile.get("risk_profile", {}).get("threat_landscape", [])
    if not tracked:
        return 0.0

    technique_counts, actor_counts = _profile_match_frequencies()

    # Separate T-codes from actor names in the org's threat landscape.
    # Generic risk labels are intentionally excluded from actor matching; they
    # are represented by technique keywords and would otherwise overmatch.
    org_t_codes = extract_techniques(tracked)
    org_actors  = {
        t.lower().strip() for t in tracked
        if not _MITRE_TCODE_RE.search(t)
        and t.lower().strip() not in _GENERIC_THREAT_TERMS
    }

    cti_t_codes = extract_techniques(entities.get("attack_techniques", []))
    # Keep original casing for confidence lookups
    cti_actors_raw = {a.strip(): a.strip() for a in entities.get("threat_actors", [])}
    cti_actors     = {a.lower() for a in cti_actors_raw}

    score = 0.0

    # Technique overlap — scaled by the confidence of each matched technique
    for t_code in org_t_codes & cti_t_codes:
        confidence = _get_entity_confidence(entities, "attack_techniques", t_code)
        score += boost_per_match * confidence * _specificity_weight(technique_counts, t_code)

    # Actor overlap — weighted 1.5x; confidence-scaled
    for actor_lower in org_actors & cti_actors:
        original = cti_actors_raw.get(actor_lower, actor_lower)
        confidence = _get_entity_confidence(entities, "threat_actors", original)
        score += (
            boost_per_match
            * 1.5
            * confidence
            * _specificity_weight(actor_counts, actor_lower)
        )

    return min(score, max_bonus)


def explain_mitre_matches(
    profile:  Dict[str, Any],
    entities: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Return a structured list of which techniques and actors matched.

    Used by the LLM explanation prompt and the evaluation script.
    Each dict contains: org_technique, cti_technique, match_type.

    NOTE: org_technique and cti_technique are both included so the evaluation
    script can correctly display which org-tracked threat triggered the match.
    """
    tracked = profile.get("risk_profile", {}).get("threat_landscape", [])
    if not tracked:
        return []

    org_t_codes = extract_techniques(tracked)
    org_actors  = {
        t.lower().strip() for t in tracked
        if not _MITRE_TCODE_RE.search(t)
        and t.lower().strip() not in _GENERIC_THREAT_TERMS
    }

    cti_t_codes = extract_techniques(entities.get("attack_techniques", []))
    cti_actors  = {a.lower().strip() for a in entities.get("threat_actors", [])}

    matches = []

    for t_code in sorted(org_t_codes & cti_t_codes):
        matches.append({
            "org_technique": t_code,       # what the org is tracking
            "cti_technique": t_code,       # what appeared in the CTI event
            "match_type":    "technique",
        })

    for actor in sorted(org_actors & cti_actors):
        matches.append({
            "org_technique": actor.upper(),   # tracked actor name
            "cti_technique": actor.upper(),   # actor found in CTI
            "match_type":    "actor",
        })

    return matches


# ============================================================================ #
# Core recommendation algorithm
# ============================================================================ #

def compute_recommendations(
    profile:    Dict[str, Any],
    cti_events: List[Dict[str, Any]],
    min_score:  float = _MIN_SCORE,
    top_n:      int   = _TOP_N,
) -> List[Dict[str, Any]]:
    """
    Rank all CTI events by relevance to the given organisation profile.

    Steps:
        1. Build TF-IDF corpus from org profile + all CTI event documents
        2. Compute cosine similarity between org and every CTI event
        3. Add CPE/asset name boost per event
        4. Add MITRE technique + actor matching bonus per event
        5. Apply severity multiplier
        6. Filter by min_score, sort descending, assign ranks, return top_n

    Args:
        profile:    Validated organisation profile dict.
        cti_events: Merged list of NER-processed CTI events.
        min_score:  Minimum final score (0-100) to include in output.
        top_n:      Maximum recommendations to return.

    Returns:
        Ranked list of recommendation dicts, highest score first.
    """
    org_id = profile.get("metadata", {}).get("org_id", "unknown")
    logger.info("Scoring %d events for org_id='%s'", len(cti_events), org_id)

    # Build corpus — org profile is index 0, CTI events follow
    org_doc  = _profile_to_document(profile)
    cti_docs = [_cti_event_to_document(ev.get("entities", {})) for ev in cti_events]

    # Filter out events with no usable text (empty strings skew TF-IDF)
    non_empty       = [i for i, d in enumerate(cti_docs) if d.strip()]
    events_filtered = [cti_events[i] for i in non_empty]
    corpus          = [org_doc] + [cti_docs[i] for i in non_empty]

    if not non_empty:
        logger.warning("All CTI event documents are empty — no recommendations possible.")
        return []

    # TF-IDF with bigrams — improves matching for multi-word terms like
    # "Active Directory", "valid accounts", "privilege escalation"
    vectorizer   = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    recommendations: List[Dict[str, Any]] = []

    for i, event in enumerate(events_filtered):
        entities    = event.get("entities", {})
        base_sim    = float(similarities[i])
        cpe_boost   = _compute_cpe_boost(profile, entities)
        mitre_bonus = compute_mitre_score(profile, entities)
        severity    = entities.get("severity", "unknown").lower()
        multiplier  = SEVERITY_WEIGHTS.get(severity, 0.5)

        # Core scoring formula
        final_score = (base_sim + cpe_boost + mitre_bonus) * multiplier * 100

        if final_score < min_score:
            continue

        recommendations.append({
            "rank":                0,           # assigned after sort
            "score":               round(final_score,  3),
            "cosine_sim":          round(base_sim,     4),
            "cpe_boost":           round(cpe_boost,    4),
            "mitre_bonus":         round(mitre_bonus,  4),
            "severity":            severity,
            "severity_multiplier": multiplier,
            "event_id":            event.get("event_id", ""),
            "title":               event.get("title",    ""),
            "entities":            entities,
            "mitre_matches":       explain_mitre_matches(profile, entities),
            "llm_explanation":     "",          # populated by generate_llm_explanations()
        })

    recommendations.sort(key=lambda r: r["score"], reverse=True)
    for rank, rec in enumerate(recommendations[:top_n], start=1):
        rec["rank"] = rank

    result = recommendations[:top_n]
    logger.info("Generated %d recommendations (min_score=%.1f)", len(result), min_score)
    return result


# ============================================================================ #
# LLM explanation step (hybrid — the LLM half of the NLP+LLM approach)
# ============================================================================ #

_EXPLANATION_PROMPT = """\
You are a concise cybersecurity analyst.
Given the following threat intelligence match for an organisation, write ONE short paragraph \
(3-4 sentences) explaining:
1. Why this threat is relevant to the organisation.
2. What the key risk is.
3. One recommended defensive action.

Organisation:
  Industry        : {industry}
  Key assets      : {assets}

Matched CTI Event:
  Title           : {title}
  Severity        : {severity}
  Summary         : {summary}
  Threat actors   : {actors}
  Technologies    : {techs}
  Attack techniques: {attacks}
  Direct profile match: {mitre_matches}

Write only the paragraph. No bullet points. No headers.\
"""


def generate_llm_explanations(
    profile:         Dict[str, Any],
    recommendations: List[Dict[str, Any]],
    top_n_explain:   int = 5,
) -> List[Dict[str, Any]]:
    """
    Enrich the top N recommendations with a plain-English LLM explanation.

    This is the LLM half of the hybrid NLP+LLM approach.
    Gracefully degrades if Ollama is unavailable — llm_explanation stays "".

    Args:
        profile:         Organisation profile dict.
        recommendations: Already-ranked list from compute_recommendations().
        top_n_explain:   How many top results to send to the LLM.

    Returns:
        Same list with llm_explanation populated for the top entries.
    """
    try:
        import ollama as _ollama
    except ImportError:
        logger.warning("ollama not installed — skipping LLM explanations. Run: pip install ollama")
        return recommendations

    ctx      = profile.get("organizational_context", {})
    stack    = profile.get("technology_stack", {})
    industry = ctx.get("industry_sector", "unknown")
    assets   = ", ".join(a.get("asset_name", "") for a in stack.get("assets", []))

    logger.info("Generating LLM explanations for top %d results...", min(top_n_explain, len(recommendations)))

    for rec in recommendations[:top_n_explain]:
        entities      = rec.get("entities", {})
        mitre_matches = rec.get("mitre_matches", [])
        matches_str   = ", ".join(
            f"{m.get('match_type','?')}:{m.get('cti_technique','')}"
            for m in mitre_matches
        ) or "None"

        prompt = _EXPLANATION_PROMPT.format(
            industry      = industry,
            assets        = assets,
            title         = rec.get("title", ""),
            severity      = rec.get("severity", ""),
            summary       = entities.get("summary", ""),
            actors        = ", ".join(entities.get("threat_actors",     [])) or "unknown",
            techs         = ", ".join(entities.get("technologies",      [])) or "unknown",
            attacks       = ", ".join(entities.get("attack_techniques", [])) or "unknown",
            mitre_matches = matches_str,
        )

        try:
            response = _ollama.chat(
                model    = _OLLAMA_MODEL,
                messages = [{"role": "user", "content": prompt}],
            )
            raw = response["message"]["content"].strip()

            # Strip DeepSeek R1 chain-of-thought blocks
            if "<think>" in raw:
                raw = raw.split("</think>")[-1].strip()

            rec["llm_explanation"] = raw
            logger.info("  [rank %d] explanation generated (%d chars)", rec["rank"], len(raw))

        except Exception as exc:
            logger.warning("  [rank %d] LLM call failed: %s", rec["rank"], exc)
            rec["llm_explanation"] = ""

    return recommendations


# ============================================================================ #
# Structured output writer
# ============================================================================ #

def save_recommendations(
    profile:         Dict[str, Any],
    recommendations: List[Dict[str, Any]],
    output_dir:      Path = _OUTPUT_DIR,
) -> Path:
    """
    Save recommendation results to a timestamped JSON file.

    Output schema:
        generated_at, org_id, industry, total_recommendations, recommendations[]

    Args:
        profile:         Organisation profile dict.
        recommendations: Ranked list from compute_recommendations().
        output_dir:      Directory to write the output file.

    Returns:
        Path to the written JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    org_id   = profile.get("metadata", {}).get("org_id", "unknown")
    industry = profile.get("organizational_context", {}).get("industry_sector", "unknown")
    stamp    = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = output_dir / f"recommendations_{org_id}_{stamp}.json"

    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "generated_at":          datetime.now(timezone.utc).isoformat(),
                "org_id":                org_id,
                "industry":              industry,
                "total_recommendations": len(recommendations),
                "recommendations":       recommendations,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    logger.info("Saved recommendations to %s", out_path)
    return out_path


# ============================================================================ #
# High-level entry point  (used by the API and CLI)
# ============================================================================ #

def run_recommendation_engine(
    org_id:        str,
    use_llm:       bool  = True,
    top_n:         int   = _TOP_N,
    top_n_explain: int   = 5,
    min_score:     float = _MIN_SCORE,
    save_output:   bool  = True,
) -> Dict[str, Any]:
    """
    Full DEV-48 pipeline: load profile → load CTI → rank → explain → save.

    Args:
        org_id:        Organisation identifier (must match a Profiling/Instances file).
        use_llm:       Generate LLM explanations for top results.
        top_n:         Maximum recommendations to return.
        top_n_explain: How many top results to send to the LLM.
        min_score:     Minimum score (0-100) to include.
        save_output:   Write results to data/recommendations/.

    Returns:
        Dict with keys: org_id, industry, total_recommendations, recommendations, output_file.
    """
    profile    = load_org_profile(org_id)
    cti_events = load_cti_events()

    recommendations = compute_recommendations(
        profile, cti_events, min_score=min_score, top_n=top_n
    )

    if use_llm and recommendations:
        recommendations = generate_llm_explanations(profile, recommendations, top_n_explain)

    output_file = None
    if save_output and recommendations:
        output_file = save_recommendations(profile, recommendations)

    _print_summary(profile, recommendations)

    return {
        "org_id":                profile.get("metadata", {}).get("org_id"),
        "industry":              profile.get("organizational_context", {}).get("industry_sector"),
        "total_recommendations": len(recommendations),
        "recommendations":       recommendations,
        "output_file":           str(output_file) if output_file else None,
    }


def _safe_str(text: str, max_len: int = 0) -> str:
    """Strip non-ASCII characters that can't be printed on Windows cp1252 consoles."""
    out = text.encode("ascii", errors="replace").decode("ascii")
    return out[:max_len] if max_len else out


def _print_summary(profile: Dict[str, Any], recommendations: List[Dict[str, Any]]) -> None:
    org_id   = profile.get("metadata", {}).get("org_id", "?")
    industry = profile.get("organizational_context", {}).get("industry_sector", "?")

    print(f"\n{'='*65}")
    print(f"  CTI Recommendation Engine - DEV-48")
    print(f"  Organisation : {org_id} ({industry})")
    print(f"  Results      : {len(recommendations)} recommendations")
    print(f"{'='*65}")

    if not recommendations:
        print("  No recommendations met the minimum score threshold.\n")
        return

    for rec in recommendations:
        score      = rec["score"]
        sev        = rec["severity"].upper()
        mitre_tag  = " [MITRE MATCH]" if rec.get("mitre_bonus", 0) > 0 else ""

        if score > 20:   level = "[HIGH RELEVANCE]"
        elif score > 10: level = "[MODERATE]      "
        else:            level = "[LOW]           "

        print(f"\n  #{rec['rank']:02d} {level}  Score: {score:.2f}  Severity: {sev}{mitre_tag}")
        print(f"       Event ID : {rec['event_id']}")
        print(f"       Title    : {_safe_str(rec['title'], 75)}")
        print(f"       Summary  : {_safe_str(rec['entities'].get('summary', ''), 100)}")
        if rec.get("llm_explanation"):
            print(f"       Analysis : {_safe_str(rec['llm_explanation'], 150)}...")
        print(f"       {'-'*57}")

    print(f"\n  Output saved to: data/recommendations/\n{'='*65}\n")


# ============================================================================ #
# CLI
# ============================================================================ #

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        prog="recommendation_engine",
        description="DEV-48: Generate CTI recommendations for specific or all organisations.",
    )
    
    parser.add_argument("--org-id", default=None, help="Organisation ID from Profiling/Instances.")
    parser.add_argument("--all", action="store_true", help="Process all available organisation profiles.")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM explanation step.")
    parser.add_argument("--top-n", type=int, default=_TOP_N, help="Max recommendations to return.")
    parser.add_argument("--top-n-explain", type=int, default=5, help="Top N results to explain via LLM.")
    parser.add_argument("--min-score", type=float, default=_MIN_SCORE, help="Minimum relevance score (0-100).")
    parser.add_argument("--no-save", action="store_true", help="Do not write output JSON.")
    
    args = parser.parse_args()

    # Determine which organisations to process
    available_profiles = list_available_profiles()
    target_ids = []

    if args.all:
        target_ids = [p['org_id'] for p in available_profiles]
        print(f"\n[BATCH MODE] Processing {len(target_ids)} profiles...")
    elif args.org_id:
        target_ids = [args.org_id]
    else:
        # If no flags, show the help menu
        print("\nAvailable organisation profiles:")
        for p in available_profiles:
            print(f"  {p['org_id']:15s} {p['industry_sector']:20s} ({p['file_name']})")
        print("\nRun with --org-id <ORG_ID> or --all to generate recommendations.\n")
        exit(0)

    # Main Execution Loop
    for org_id in target_ids:
        print(f"\n>>> Executing CTI Curation for: {org_id}")
        try:
            run_recommendation_engine(
                org_id        = org_id,
                use_llm       = not args.no_llm,
                top_n         = args.top_n,
                top_n_explain = args.top_n_explain,
                min_score     = args.min_score,
                save_output   = not args.no_save,
            )
        except Exception as e:
            print(f"!!! Error processing {org_id}: {e}")

    print("\n[+] All tasks completed.")
