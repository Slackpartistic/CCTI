# CCTI — Context-Specific CTI Curation

Organizations get noisy and low-quality threat intelligence. This project builds a system to curate and personalize those feeds. It looks at a company's technology, industry, and risk profile and matches it against real threat data from MISP to figure out what's actually relevant to them.

---

## How it works

1. **Ingestion** — We pull threat data from MISP and a handful of other feeds (Feodo, URLHaus, PhishTank, Malware Bazaar, OpenPhish) using STIX/TAXII.
2. **Filtering** — We strip out irrelevant, duplicate, and low-quality records and normalise the text fields that remain.
3. **NER** — We extract named entities from threat descriptions: threat actors, malware, attack techniques, industries, CVEs. We use spaCy for the fast path and DeepSeek R1:14B via Ollama for richer analysis.
4. **Profiling** — Each organisation gets a JSON profile covering their industry, technology stack (with CPE strings), and known threat landscape.
5. **Recommendation** — We score each threat against each org profile using a mix of TF-IDF cosine similarity, CPE asset matching, and MITRE ATT&CK technique overlap, then weight by severity.
6. **Output** — Ranked recommendations get saved to JSON and served through a REST API and web dashboard.

The scoring formula:
```
Final Score = (TF-IDF cosine + CPE boost + MITRE bonus) × severity_multiplier × 100
```

MITRE matches are confidence-weighted and profile-specificity weighted. Common
techniques that appear across many organisation profiles, such as phishing and
ransomware, contribute less than rare techniques or named threat actors.

---

## Project structure

```
CCTI/
├── recommendation_engine.py      # Recommendation engine (DEV-48)
├── evaluation.py                 # Cross-org evaluation + ablation study (DEV-48)
├── normalise_techniques.py       # MITRE technique normalisation utilities
│
├── filtering/                    # Noise reduction pipeline
│   ├── cti_filter.py             # Core filtering logic (7 rule functions)
│   ├── rules.json                # Filter rules — tweak these without touching code
│   └── tests/test_cti_filter.py  # Unit tests for all acceptance criteria
│
├── ner/                          # Named entity recognition pipeline
│   ├── ner_cti.py                # spaCy + pattern matching extractor
│   ├── cti_data_formatting.py    # Converts filtered CTI JSON to NER input JSON
│   ├── cti_ner_input.json        # NER pipeline input
│   ├── cti_ner_input_stats.json  # NER input inclusion/exclusion stats
│   ├── ner_results_v3.json       # Raw NER output
│   └── ner_results_v3_normalised.json  # Normalised NER output used by the recommendation engine
│
├── Machine learning/             # LLM-based NER pipeline
│   ├── CTI pipeline.py           # Fetches MISP events and runs NER via DeepSeek R1:14B
│   └── cti_ner_results_v2.json   # LLM NER output
│
├── cti_microservice_v1/          # FastAPI REST API + web dashboard
│   ├── api.py                    # Full API with RAG engine (LangChain + ChromaDB)
│   ├── dashboard_only.py         # Lightweight server — dashboard only, no RAG
│   ├── threats_endpoints.py      # Threat list, detail, stats, and entity endpoints
│   ├── rag_engine.py             # RAG Q&A engine (Flan-T5 + ChromaDB)
│   ├── stix_ingestor.py          # Loads STIX 2.1 bundles into ChromaDB
│   ├── config.py                 # Configuration via environment variables
│   ├── requirements.txt          # Python dependencies
│   ├── static/index.html         # Frontend dashboard
│   └── tests/                    # API contract tests
│
├── Profiling/                    # Organisation profile definitions
│   ├── Schemas/org_profile_schema.json     # JSON Schema for org profiles
│   └── Instances/
│       ├── electranet_profile.json         # ORG-EN-001 (Energy sector)
│       └── securebank_profile.json         # ORG-SB-99 (Finance sector)
│
├── data/                         # CTI source data
│   ├── misp/misp_categorized.xlsx          # Legacy MISP export fallback
│   ├── Feodo.json                          # C2 server feed
│   ├── Malware Bazaar.json                 # Malware samples feed
│   ├── OpenPhish.json                      # Phishing URLs feed
│   ├── URLHaus.json                        # Malicious URLs feed
│   ├── phishtank.json                      # Phishing database
│   ├── cleaned/                            # Filtering pipeline output (gitignored)
│   └── recommendations/                    # Recommendation engine output
│
└── Docs/                         # Project documentation and research references
```

---

## Running the project

### 1. Filtering pipeline
```bash
cd filtering
pip install pandas openpyxl
python cti_filter.py
# Output: data/cleaned/misp_filtered_<date>.json
# Output: data/cleaned/misp_filter_stats_<date>.json
```

The filter prefers raw JSON from `data/*.json` and `data/misp/*.json`. If no
JSON input exists, it falls back to the legacy `data/misp/*.xlsx` exports. The
stats file records which files were used and which legacy files were skipped.

### 2. NER pipeline
```bash
pip install spacy
python -m spacy download en_core_web_sm
python ner/cti_data_formatting.py
python ner/ner_cti.py
# Output: ner/cti_ner_input.json
# Output: ner/cti_ner_input_stats.json
# Output: ner/ner_results_v3.json
```

### 3. Recommendation engine
```bash
pip install scikit-learn numpy
python recommendation_engine.py
# Output: data/recommendations/recommendations_<ORG-ID>_<timestamp>.json
```

### 4. Evaluation
```bash
python evaluation.py
# Output: data/recommendations/evaluation_report_<timestamp>.txt/.json
```

### 5. Dashboard / API
```bash
cd cti_microservice_v1
pip install -r requirements.txt

# Dashboard only (faster, skips RAG):
python dashboard_only.py

# Full mode with RAG Q&A:
python api.py

# → http://localhost:8000
```

### 6. Tests
```bash
cd filtering && python -m pytest tests/
cd cti_microservice_v1 && python -m pytest tests/
```

---

## Evaluation results (DEV-48)

We ran the engine against 233 CTI events across two organisations.

| Metric | Result |
|--------|--------|
| Organisations | ORG-EN-001 (Energy), ORG-SB-99 (Finance) |
| CTI events scored | 233 |
| Cross-org overlap @10 | 11% — the engine is differentiating by sector |
| MITRE boost (Finance) | Up to +45 points per event |
| MITRE coverage in top-20 | 20% (Finance) |

---

## The team

| Name | Role |
|------|------|
| Zexin Zhao | Team lead, machine learning |
| Maaz Arshad Beg | Technical lead, system integration |
| Aini Li | Text analysis, scrum master |
| Jiarui Li | Organisation profiling |
| Freshin Francis | Project support |

---

## Tech stack

- Platform: MISP
- Language: Python 3
- ML/NLP: scikit-learn, spaCy, HuggingFace Transformers, LangChain
- Vector DB: ChromaDB
- API: FastAPI + Uvicorn
- LLM (optional): DeepSeek R1:14B via Ollama
