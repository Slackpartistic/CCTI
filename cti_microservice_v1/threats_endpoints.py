"""
Threats / Display endpoints — DEV-XX
====================================
"""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("Threats_API")

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_DEFAULT_CLEANED_DIR = _REPO_ROOT / "data" / "cleaned"
_STATIC_DIR = _HERE / "static"

def _cleaned_dir() -> Path:
    env_path = os.getenv("CCTI_CLEANED_DIR")
    if env_path:
        p = Path(env_path)
        if p.is_file() or p.suffix == '.json':
            return _DEFAULT_CLEANED_DIR
        return p
    return _DEFAULT_CLEANED_DIR

DEFAULT_PAGE_SIZE: int = int(os.getenv("DASHBOARD_DEFAULT_PAGE_SIZE", 50))
MAX_PAGE_SIZE: int = int(os.getenv("DASHBOARD_MAX_PAGE_SIZE", 500))
STATS_TOP_TYPES: int = int(os.getenv("DASHBOARD_STATS_TOP_TYPES", 25))
SIDEBAR_TOP_CATEGORIES: int = int(os.getenv("DASHBOARD_SIDEBAR_TOP_CATEGORIES", 12))
ENTITIES_PER_BUCKET: int = int(os.getenv("DASHBOARD_ENTITIES_PER_BUCKET", 50))

class ThreatRecord(BaseModel):
    id: str
    uuid: str = ""
    type: str
    category: str
    value: str 
    event_info: str = ""
    severity: str = Field(..., description="low | medium | high | critical")
    to_ids: bool = False
    comment: str = ""
    timestamp: str = ""
    tags: List[str] = []

class ThreatPage(BaseModel):
    items: List[ThreatRecord]
    total: int
    page: int
    page_size: int

class StatsResponse(BaseModel):
    total: int
    by_category: Dict[str, int]
    by_severity: Dict[str, int]
    by_type: Dict[str, int]
    drop_reasons: Dict[str, int] = {}
    source_file: str

class EntityList(BaseModel):
    technologies: List[str] = []
    malware: List[str] = []
    tools: List[str] = []
    industries: List[str] = []
    threat_actors: List[str] = []
    attack_techniques: List[str] = []
    mitre_techniques: List[str] = []
    vulnerabilities: List[str] = []
    ips: List[str] = []
    domains: List[str] = []
    urls: List[str] = []
    emails: List[str] = []
    md5: List[str] = []
    sha1: List[str] = []
    sha256: List[str] = []

@lru_cache(maxsize=1)
def _latest_cleaned_path() -> Optional[Path]:
    ner_dir = _REPO_ROOT / "ner"
    cleaned_dir = _cleaned_dir()
    search_dirs = [ner_dir, cleaned_dir]
    file_names = ["new_v3_results.json", "ner_results_v3.json"]
    for directory in search_dirs:
        if not directory.is_dir(): continue
        for fname in file_names:
            candidate = directory / fname
            if candidate.exists(): return candidate
    if cleaned_dir.is_dir():
        legacy_candidates = sorted(cleaned_dir.glob("misp_filtered_*.json"))
        if legacy_candidates: return legacy_candidates[-1]
    return None

@lru_cache(maxsize=1)
def _load_cleaned() -> List[Dict[str, Any]]:
    path = _latest_cleaned_path()
    if path is None: return []
    try:
        with path.open("r", encoding="utf-8") as fh: data = json.load(fh)
    except Exception:
        try:
            sys.path.insert(0, str(_REPO_ROOT))
            from crypto_utils import decrypt_json
            data = decrypt_json(path)
        except Exception:
            return []

    normalized = []
    for item in data:
        entities = item.get("entities", {})
        normalized.append({
            "id": str(item.get("attr_id", "")),
            "uuid": str(item.get("event_id", "")),
            "type": item.get("type", "Unknown"),
            "category": item.get("category", "Unknown"),
            "value": item.get("indicator") or item.get("value") or "",
            "event_info": item.get("title") or item.get("info") or "",
            "severity": entities.get("severity", "unknown").lower(),
            "entities": entities
        })
    return normalized

@lru_cache(maxsize=1)
def _load_entities() -> Dict[str, List[str]]:
    data = _load_cleaned()
    res = { "technologies": set(), "malware": set(), "tools": set(), "industries": set(), "threat_actors": set(), "attack_techniques": set(), "mitre_techniques": set(), "vulnerabilities": set(), "ips": set(), "domains": set(), "urls": set(), "emails": set(), "md5": set(), "sha1": set(), "sha256": set() }
    for item in data:
        ent = item.get("entities", {})
        for key in ["technologies", "malware", "tools", "industries", "threat_actors", "attack_techniques", "mitre_techniques", "vulnerabilities"]:
            res[key].update(ent.get(key) or [])
        iocs = ent.get("iocs", {})
        for key in ["ips", "domains", "urls", "emails"]:
            res[key].update(iocs.get(key) or [])
        hashes = iocs.get("hashes", {})
        for key in ["md5", "sha1", "sha256"]:
            res[key].update(hashes.get(key) or [])
    return {k: sorted(list(v)) for k, v in res.items()}

def reload_cache() -> None:
    _latest_cleaned_path.cache_clear()
    _load_cleaned.cache_clear()
    _load_entities.cache_clear()

router = APIRouter()

def _matches(attr: Dict[str, Any], q: Optional[str]) -> bool:
    if not q: return True
    q_lower = q.lower()
    return any(q_lower in str(attr.get(field, "")).lower() for field in ("value", "event_info", "type", "category"))

def _matches_entities(attr: Dict[str, Any], entities_filter: Optional[str]) -> bool:
    if not entities_filter: return True
    target_entities = [e.strip().lower() for e in entities_filter.split(",")]
    ent = attr.get("entities", {})
    def _contains(target: str) -> bool:
        buckets = ["technologies", "malware", "tools", "industries", "threat_actors", "attack_techniques", "mitre_techniques", "vulnerabilities"]
        for b in buckets:
            if any(target in str(v).lower() for v in (ent.get(b) or [])): return True
        iocs = ent.get("iocs", {})
        for b in ["ips", "domains", "urls", "emails"]:
            if any(target in str(v).lower() for v in (iocs.get(b) or [])): return True
        hashes = iocs.get("hashes", {})
        for b in ["md5", "sha1", "sha256"]:
            if any(target in str(v).lower() for v in (hashes.get(b) or [])): return True
        return False
    return all(_contains(target) for target in target_entities)

@router.get("/api/v1/threats", response_model=ThreatPage, tags=["Threat Intelligence"])
async def list_threats(
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    category: Optional[str] = None,
    severity: Optional[str] = Query(None, pattern="^(low|medium|high|critical|unknown)$"),
    type_: Optional[str] = Query(None, alias="type"),
    entities: Optional[str] = Query(None, description="Comma-separated list of NER entities to filter by (AND logic)."),
    q: Optional[str] = None,
):
    data = _load_cleaned()
    def keep(attr: Dict[str, Any]) -> bool:
        if category and attr.get("category", "").lower() != category.lower(): return False
        if severity and attr.get("severity") != severity: return False
        if type_ and attr.get("type") != type_: return False
        if not _matches_entities(attr, entities): return False
        return _matches(attr, q)

    filtered = [a for a in data if keep(a)]
    start = (page - 1) * page_size
    items = filtered[start:start + page_size]
    return ThreatPage(items=items, total=len(filtered), page=page, page_size=page_size)

@router.get("/api/v1/threats/stats", response_model=StatsResponse, tags=["Threat Intelligence"])
async def threats_stats(category: Optional[str] = None, severity: Optional[str] = None, entities: Optional[str] = None, q: Optional[str] = None):
    data = _load_cleaned()
    def keep(attr: Dict[str, Any]) -> bool:
        if category and attr.get("category", "").lower() != category.lower(): return False
        if severity and attr.get("severity") != severity: return False
        if not _matches_entities(attr, entities): return False
        return _matches(attr, q)
        
    filtered = [a for a in data if keep(a)]
    by_category, by_severity, by_type = {}, {"low": 0, "medium": 0, "high": 0, "critical": 0, "unknown": 0}, {}
    for a in filtered:
        cat = a.get("category", "Unknown")
        by_category[cat] = by_category.get(cat, 0) + 1
        sev = a.get("severity", "unknown")
        if sev in by_severity: by_severity[sev] += 1
        t_type = a.get("type", "Unknown")
        by_type[t_type] = by_type.get(t_type, 0) + 1
        
    source = _latest_cleaned_path()
    return StatsResponse(
        total=len(filtered),
        by_category=dict(sorted(by_category.items(), key=lambda kv: -kv[1])),
        by_severity=by_severity,
        by_type=dict(sorted(by_type.items(), key=lambda kv: -kv[1])[:STATS_TOP_TYPES]),
        source_file=str(source) if source else "",
    )

@router.get("/api/v1/entities", response_model=EntityList, tags=["Threat Intelligence"])
async def list_entities():
    return EntityList(**_load_entities())

# =========================================================================== #
# ANALYTICS DASHBOARD ENDPOINT
# =========================================================================== #
@router.get("/api/v1/analytics/correlation", tags=["Threat Intelligence"])
async def get_correlation_analytics():
    """Aggregates metrics for the Chart.js/Plotly Global Analytics view."""
    data = _load_cleaned()
    
    actors_count, malware_count, industries_count, tech_count = {}, {}, {}, {}
    vuln_count, atk_tech_count = {}, {}
    
    matrix_industry_malware = {}
    matrix_tech_actor = {}
    matrix_tech_vuln = {}
    matrix_actor_technique = {}
    matrix_actor_malware = {}
    actor_malware_industry = {}

    for record in data:
        entities = record.get("entities", {})
        
        record_actors = entities.get("threat_actors") or []
        record_malware = entities.get("malware") or []
        record_industries = entities.get("industries") or []
        record_tech = entities.get("technologies") or []
        record_vulns = entities.get("vulnerabilities") or []
        record_techs = entities.get("attack_techniques") or []

        # Populate flat entity counts
        for a in record_actors: actors_count[a] = actors_count.get(a, 0) + 1
        for m in record_malware: malware_count[m] = malware_count.get(m, 0) + 1
        for i in record_industries: industries_count[i] = industries_count.get(i, 0) + 1
        for t in record_tech: tech_count[t] = tech_count.get(t, 0) + 1
        for v in record_vulns: vuln_count[v] = vuln_count.get(v, 0) + 1
        for atk in record_techs: atk_tech_count[atk] = atk_tech_count.get(atk, 0) + 1

        for ind in record_industries:
            if ind not in matrix_industry_malware: matrix_industry_malware[ind] = {}
            for mal in record_malware:
                matrix_industry_malware[ind][mal] = matrix_industry_malware[ind].get(mal, 0) + 1

        for tech in record_tech:
            if tech not in matrix_tech_actor: matrix_tech_actor[tech] = {}
            for actor in record_actors:
                matrix_tech_actor[tech][actor] = matrix_tech_actor[tech].get(actor, 0) + 1

        for tech in record_tech:
            if tech not in matrix_tech_vuln: matrix_tech_vuln[tech] = {}
            for vuln in record_vulns:
                matrix_tech_vuln[tech][vuln] = matrix_tech_vuln[tech].get(vuln, 0) + 1

        for actor in record_actors:
            if actor not in matrix_actor_technique: matrix_actor_technique[actor] = {}
            for atk in record_techs:
                matrix_actor_technique[actor][atk] = matrix_actor_technique[actor].get(atk, 0) + 1
                
        for actor in record_actors:
            if actor not in matrix_actor_malware: matrix_actor_malware[actor] = {}
            for mal in record_malware:
                matrix_actor_malware[actor][mal] = matrix_actor_malware[actor].get(mal, 0) + 1

        for a in (record_actors if record_actors else ["Unattributed"]):
            if a not in actor_malware_industry: actor_malware_industry[a] = {}
            for m in (record_malware if record_malware else ["Generic Payload"]):
                if m not in actor_malware_industry[a]: actor_malware_industry[a][m] = {}
                for ind in (record_industries if record_industries else ["Untargeted"]):
                    actor_malware_industry[a][m][ind] = actor_malware_industry[a][m].get(ind, 0) + 1

    def sort_dict(d, limit=10):
        return dict(sorted(d.items(), key=lambda item: item[1], reverse=True)[:limit])

    top_actors = sort_dict(actors_count)
    top_malware = sort_dict(malware_count)
    top_industries = sort_dict(industries_count)
    top_tech = sort_dict(tech_count)
    top_vulns = sort_dict(vuln_count, 30)
    top_techs = sort_dict(atk_tech_count, 50)
    
    top_ind_keys, top_mal_keys = set(top_industries.keys()), set(top_malware.keys())
    top_tech_keys, top_act_keys = set(top_tech.keys()), set(top_actors.keys())

    def filter_matrix(matrix, primary_keys, secondary_limit=10):
        res = {}
        for p_key, s_dict in matrix.items():
            if p_key in primary_keys:
                filtered_s_dict = sort_dict(s_dict, secondary_limit)
                if filtered_s_dict:
                    res[p_key] = filtered_s_dict
        return res

    top_8_actors = list(sort_dict(actors_count, 8).keys())
    capped_tree = {k: v for k, v in actor_malware_industry.items() if k in top_8_actors and k != "Unattributed"}

    return {
        "donuts": {
            "actors": top_actors,
            "malware": top_malware,
            "industries": top_industries,
            "technologies": top_tech,
            "vulnerabilities": top_vulns,
            "attack_techniques": top_techs
        },
        "correlation_industry_malware": filter_matrix(matrix_industry_malware, top_ind_keys),
        "correlation_tech_actor": filter_matrix(matrix_tech_actor, top_tech_keys),
        "correlation_tech_vuln": filter_matrix(matrix_tech_vuln, top_tech_keys),
        "correlation_actor_technique": filter_matrix(matrix_actor_technique, top_act_keys),
        "correlation_actor_malware": filter_matrix(matrix_actor_malware, top_act_keys),
        "actor_malware_industry_tree": capped_tree
    }

# =========================================================================== #
# GRAPH PIVOT ENDPOINT
# =========================================================================== #
@router.get("/api/v1/graph/pivot", tags=["Threat Intelligence"])
async def graph_pivot(node_id: str):
    """Seed-and-expand pivot endpoint. Returns 1st-degree connections for the requested node."""
    data = _load_cleaned()
    new_nodes = {}
    new_links = []
    
    node_lower = node_id.lower()
    
    # NEW: Cap the maximum number of threats returned for a single entity pivot
    MAX_EXPANSION = 40 
    expansion_count = 0
    
    for attr in data:
        threat_id = str(attr.get("id", ""))
        threat_title = attr.get("event_info", f"Threat {threat_id}")
        
        is_threat_match = (threat_id.lower() == node_lower)
        
        entities = attr.get("entities", {})
        record_entities = []
        
        for b in ["threat_actors", "malware", "tools", "technologies", "industries", "attack_techniques", "mitre_techniques", "vulnerabilities"]:
            for v in (entities.get(b) or []):
                record_entities.append({"id": str(v), "label": str(v), "group": b})
                
        iocs = entities.get("iocs", {})
        for b in ["ips", "domains", "urls", "emails"]:
            for v in (iocs.get(b) or []):
                record_entities.append({"id": str(v), "label": str(v), "group": "ioc"})
                
        hashes = iocs.get("hashes", {})
        for b in ["md5", "sha1", "sha256"]:
            for v in (hashes.get(b) or []):
                record_entities.append({"id": str(v), "label": str(v), "group": "ioc"})
                
        entity_match = any(node_lower == e["id"].lower() for e in record_entities)
        
        if is_threat_match or entity_match:
            # NEW: Apply the cap if we are expanding an entity into multiple threats
            if entity_match and not is_threat_match:
                if expansion_count >= MAX_EXPANSION:
                    continue
                expansion_count += 1

            if threat_id not in new_nodes and threat_id.lower() != node_lower:
                new_nodes[threat_id] = {"id": threat_id, "label": threat_title, "group": 0}
            
            if is_threat_match:
                for e in record_entities:
                    if e["id"] not in new_nodes and e["id"].lower() != node_lower:
                        grp = 1 if "actor" in e["group"] else 2 if "malware" in e["group"] else 3 if "indust" in e["group"] else 4 if "tech" in e["group"] else 5
                        new_nodes[e["id"]] = {"id": e["id"], "label": e["label"], "group": grp}
                    
                    link = {"source": threat_id, "target": e["id"]}
                    if link not in new_links:
                        new_links.append(link)
            
            elif entity_match:
                link = {"source": node_id, "target": threat_id}
                if link not in new_links:
                    new_links.append(link)
                
    return {"nodes": list(new_nodes.values()), "links": new_links}

@router.post("/api/v1/admin/reload", tags=["System"])
async def reload_pipeline_cache():
    reload_cache()
    return {"status": "ok", "message": "Pipeline output cache cleared."}

@router.get("/api/v1/config", tags=["System"])
async def ui_config():
    return {
        "apiBase": "/api/v1",
        "pageSize": DEFAULT_PAGE_SIZE,
        "maxPageSize": MAX_PAGE_SIZE,
        "categoriesShown": SIDEBAR_TOP_CATEGORIES,
        "entitiesShown": ENTITIES_PER_BUCKET,
        "severities": ["critical", "high", "medium", "low"],
    }

# =========================================================================== #
# ORG PROFILE ENDPOINTS
# =========================================================================== #
@router.get("/api/v1/recommendations/{org_id}", tags=["Recommendations"])
async def get_org_recommendations(org_id: str):
    rec_dir = _REPO_ROOT / "data" / "recommendations"
    if not rec_dir.exists(): raise HTTPException(status_code=404, detail="Recommendations directory not found.")
    candidates = sorted(rec_dir.glob(f"recommendations_{org_id}_*.json"))
    if not candidates: raise HTTPException(status_code=404, detail=f"No recommendations found for '{org_id}'.")
    try:
        with candidates[-1].open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Internal server error reading recommendation data.")

@router.get("/api/v1/profiles", tags=["System"])
async def get_all_profiles():
    profiles_dir = _REPO_ROOT / "Profiling" / "Instances"
    if not profiles_dir.is_dir(): return []
    sys.path.insert(0, str(_REPO_ROOT))
    try: from crypto_utils import decrypt_json
    except ImportError: decrypt_json = None

    results = []
    for path in sorted(profiles_dir.glob("*.json")):
        try: 
            if decrypt_json: profile = decrypt_json(path)
            else:
                with path.open("r", encoding="utf-8") as fh: profile = json.load(fh)
        except Exception: continue
            
        assets = profile.get("technology_stack", {}).get("assets", [])
        threat_landscape = profile.get("risk_profile", {}).get("threat_landscape", [])
        _GENERIC = {"ransomware", "phishing", "malware", "spear-phishing attacks", "watering-hole attacks", "credential theft", "carding", "spear-phishing"}
        named_actors = [t for t in threat_landscape if not t.upper().startswith("T1") and t.lower() not in _GENERIC]
        
        n = len(named_actors)
        risk_level = "Critical" if n >= 4 else "High" if n >= 2 else "Medium" if n >= 1 else "Low"

        results.append({
            "org_id": profile.get("metadata", {}).get("org_id", path.stem),
            "org_name": profile.get("metadata", {}).get("org_id", path.stem),
            "industry_sector": profile.get("organizational_context", {}).get("industry_sector", "Unknown"),
            "risk_profile": risk_level,
            "tech_stack": [a.get("asset_name", "") for a in assets],
            "mitre_landscape": profile.get("risk_profile", {}).get("threat_landscape", []),
        })
    return results

@router.get("/api/v1/profiles/{org_id}", tags=["System"])
async def get_org_profile(org_id: str):
    profiles_dir = _REPO_ROOT / "Profiling" / "Instances"
    if not profiles_dir.is_dir(): raise HTTPException(status_code=404, detail="Profiles directory not found.")
    sys.path.insert(0, str(_REPO_ROOT))
    try: from crypto_utils import decrypt_json
    except ImportError: decrypt_json = None

    for path in sorted(profiles_dir.glob("*.json")):
        try: 
            if decrypt_json: profile = decrypt_json(path)
            else:
                with path.open("r", encoding="utf-8") as fh: profile = json.load(fh)
        except Exception: continue
            
        if profile.get("metadata", {}).get("org_id") == org_id:
            tech_assets = [{"name": asset.get("asset_name", ""), "cpe": asset.get("cpe", ""), "criticality": asset.get("criticality", 0)} for asset in profile.get("technology_stack", {}).get("assets", [])]
            risk = profile.get("risk_profile", {})
            critical_assets = risk.get("critical_assets", [])
            threat_landscape = risk.get("threat_landscape", [])
            _GENERIC = {"ransomware", "phishing", "malware", "spear-phishing attacks", "watering-hole attacks", "credential theft", "carding", "spear-phishing"}
            named_actors = [t for t in threat_landscape if not t.upper().startswith("T1") and t.lower() not in _GENERIC]
            
            n = len(named_actors)
            risk_level = "Critical" if n >= 4 else "High" if n >= 2 else "Medium" if n >= 1 else "Low"

            return {
                "org_id": org_id,
                "industry_sector": profile.get("organizational_context", {}).get("industry_sector", ""),
                "geographic_location": profile.get("organizational_context", {}).get("geographic_location", []),
                "risk_level": risk_level,
                "critical_assets": critical_assets,
                "threat_landscape": threat_landscape,
                "technology_assets": tech_assets,
            }
    raise HTTPException(status_code=404, detail=f"No profile found for org_id='{org_id}'.")

@router.get("/api/v1/pipeline/status", tags=["System"])
async def pipeline_status():
    """
    Returns the completion status of each pipeline step by checking
    whether the expected output file for that step exists on disk.
    Used by the dashboard to dynamically update pipeline step indicators.
    """
    rec_dir  = _REPO_ROOT / "data" / "recommendations"
    vs_dir   = _REPO_ROOT / "cti_microservice_v1" / "vector_store"

    steps = [
        {
            "id":    "fetch",
            "label": "Fetch",
            "done":  (_REPO_ROOT / "data" / "misp" / "misp_raw_events.json").exists(),
        },
        {
            "id":    "filter",
            "label": "Filter",
            "done":  any((_REPO_ROOT / "data" / "cleaned").glob("misp_filtered_*.json")),
        },
        {
            "id":    "format",
            "label": "Format",
            "done":  (_REPO_ROOT / "ner" / "cti_ner_input.json").exists(),
        },
        {
            "id":    "ner",
            "label": "NER",
            "done":  (_REPO_ROOT / "ner" / "ner_results_v3.json").exists(),
        },
        {
            "id":    "normalise",
            "label": "Normalise",
            "done":  (_REPO_ROOT / "ner" / "ner_results_v3_normalised.json").exists(),
        },
        {
            "id":    "stix",
            "label": "STIX",
            "done":  (_REPO_ROOT / "cti_microservice_v1" / "curated_threats_stix3.json").exists(),
        },
        {
            "id":    "recommend",
            "label": "Recommend",
            "done":  any(rec_dir.glob("recommendations_*.json")) if rec_dir.exists() else False,
        },
        {
            "id":    "evaluate",
            "label": "Evaluate",
            "done":  any(rec_dir.glob("evaluation_report_*.json")) if rec_dir.exists() else False,
        },
        {
            "id":    "ingest",
            "label": "Vector DB",
            "done":  (vs_dir / "chroma.sqlite3").exists(),
        },
    ]
    return {"steps": steps}


@router.get("/", include_in_schema=False)
async def index():
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists(): raise HTTPException(status_code=404, detail="Dashboard not deployed.")
    return FileResponse(index_path)