import json
import re
import spacy
from spacy.matcher import PhraseMatcher

nlp = spacy.load("en_core_web_sm")

threat_actor_terms = [
    "APT29", "APT28", "Turla", "Sofacy", "Lazarus", "Black Vine", "Packrat"
]

malware_terms = [
    "Dridex", "Locky", "Fysbis", "PETYA", "WannaCry", "PlugX",
    "Bookworm", "TeslaCrypt", "BlackEnergy", "SeaDuke", "SAMSAM"
]

tool_terms = [
    "HammerToss", "EternalBlue"
]

industry_terms = [
    "government", "healthcare", "finance", "energy", "aerospace", "military"
]

attack_terms = [
    "phishing", "ransomware", "watering hole", "backdoor",
    "malware injection", "privilege escalation", "credential dumping"
]

matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

def add_patterns(label, terms):
    patterns = [nlp.make_doc(term) for term in terms]
    matcher.add(label, patterns)

add_patterns("THREAT_ACTOR", threat_actor_terms)
add_patterns("MALWARE", malware_terms)
add_patterns("TOOL", tool_terms)
add_patterns("INDUSTRY", industry_terms)
add_patterns("ATTACK_TECHNIQUE", attack_terms)

cve_pattern = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)

with open("ner/cti_ner_input.json", "r", encoding="utf-8") as f:
    data = json.load(f)

results = []

allowed_spacy_labels = {"ORG", "PRODUCT"}

for item in data:
    text = item["raw_text"]
    doc = nlp(text)

    seen = set()

    structured_entities = {
        "technologies": [],
        "industries": [],
        "threat_actors": [],
        "attack_techniques": [],
        "severity": "unknown",
        "summary": ""
    }

    # 1. spaCy generic entities
    for ent in doc.ents:
        if ent.label_ not in allowed_spacy_labels:
            continue

        text_clean = ent.text.strip()

        if len(text_clean) < 3:
            continue
        if text_clean.upper() == "OSINT":
            continue
        if " - " in text_clean:
            continue
        if ":" in text_clean:
            continue

        key = (text_clean, ent.label_)
        if key in seen:
            continue
        seen.add(key)

        if ent.label_ == "ORG":
            if text_clean in threat_actor_terms and text_clean not in structured_entities["threat_actors"]:
                structured_entities["threat_actors"].append(text_clean)

    # 2. custom CTI patterns
    for match_id, start, end in matcher(doc):
        label = nlp.vocab.strings[match_id]
        span = doc[start:end]
        text_clean = span.text.strip()

        key = (text_clean, label)
        if key in seen:
            continue
        seen.add(key)

        if label == "THREAT_ACTOR":
            structured_entities["threat_actors"].append(text_clean)
        elif label in {"MALWARE", "TOOL"}:
            structured_entities["technologies"].append(text_clean)
        elif label == "INDUSTRY":
            structured_entities["industries"].append(text_clean)
        elif label == "ATTACK_TECHNIQUE":
            structured_entities["attack_techniques"].append(text_clean)

    # 3. CVE extraction
    for cve in cve_pattern.findall(text):
        if cve not in structured_entities["attack_techniques"]:
            structured_entities["attack_techniques"].append(cve)

    # 4. deduplicate
    for k in ["technologies", "industries", "threat_actors", "attack_techniques"]:
        structured_entities[k] = list(dict.fromkeys(structured_entities[k]))

    # 5. rule-based severity
    if structured_entities["threat_actors"] and structured_entities["attack_techniques"]:
        structured_entities["severity"] = "high"
    elif structured_entities["threat_actors"] or structured_entities["technologies"]:
        structured_entities["severity"] = "medium"
    else:
        structured_entities["severity"] = "low"

    # 6. summary
    summary_parts = []
    if structured_entities["threat_actors"]:
        summary_parts.append(f"Threat actors: {', '.join(structured_entities['threat_actors'])}")
    if structured_entities["technologies"]:
        summary_parts.append(f"Technologies/Malware: {', '.join(structured_entities['technologies'])}")
    if structured_entities["attack_techniques"]:
        summary_parts.append(f"Techniques: {', '.join(structured_entities['attack_techniques'])}")
    if structured_entities["industries"]:
        summary_parts.append(f"Industries: {', '.join(structured_entities['industries'])}")

    structured_entities["summary"] = "; ".join(summary_parts)

    results.append({
        "event_id": item["event_id"],
        "attr_id": item.get("attr_id", ""),
        "title": text,
        "raw_text": text,
        "entities": structured_entities
    })

with open("ner/ner_results_v3.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("NER finished!")
print("Saved to ner/ner_results_v3.json")