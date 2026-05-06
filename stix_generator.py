import json
import uuid
from datetime import datetime, timezone
import logging

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("STIX_Generator")

def generate_stix_bundle(input_path, output_path):
    """
    Transforms normalised NER results into a standard STIX 2.1 Bundle.
    """
    logger.info(f"Reading normalised intelligence from {input_path}...")
    
    try:
        with open(input_path, 'r') as f:
            events = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load input: {e}")
        return

    # 1. Create the Identity Object (The 'Author' of this intel)
    identity_id = f"identity--{uuid.uuid4()}"
    identity = {
        "type": "identity",
        "spec_version": "2.1",
        "id": identity_id,
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "modified": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "name": "CCTI AI-Pipeline",
        "description": "Automated CTI Curation using DeepSeek-R1 and spaCy NER.",
        "identity_class": "system"
    }

    stix_objects = [identity]
    
    # 2. Transform each event into STIX Objects
    for event in events:
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        entities = event.get("entities", {})
        
        # Determine patterns for Indicators (IPs/URLs/Hashes)
        # Note: If pattern extraction isn't in your JSON yet, we use a placeholder 
        # or map it from raw_text if available.
        raw_text = event.get("raw_text", "")
        
        # Create Indicator Object
        indicator = {
            "type": "indicator",
            "spec_version": "2.1",
            "id": f"indicator--{uuid.uuid4()}",
            "created_by_ref": identity_id,
            "created": timestamp,
            "modified": timestamp,
            "name": event.get("title", "Threat Intelligence Entry"),
            "description": entities.get("summary", "No AI summary provided."),
            "indicator_types": ["malicious-activity"],
            "pattern": f"[file:hashes.'MD5' = 'PLACEHOLDER']" if "hash" not in raw_text else "extracted_pattern", # Placeholder
            "pattern_type": "stix",
            "pattern_version": "2.1",
            "valid_from": timestamp,
            "labels": entities.get("technologies", []) + entities.get("industries", []) + entities.get("attack_techniques", [])
        }
        
        stix_objects.append(indicator)

        # Create Vulnerability Objects if CVEs are mentioned
        if "CVE-" in raw_text:
            vuln = {
                "type": "vulnerability",
                "spec_version": "2.1",
                "id": f"vulnerability--{uuid.uuid4()}",
                "created_by_ref": identity_id,
                "created": timestamp,
                "modified": timestamp,
                "name": "Extracted CVE Reference",
                "description": f"Vulnerability detected in event: {event.get('event_id')}"
            }
            stix_objects.append(vuln)

    # 3. Create the Final Bundle
    bundle = {
        "type": "bundle",
        "id": f"bundle--{uuid.uuid4()}",
        "objects": stix_objects
    }

    # 4. Save to Disk
    with open(output_path, 'w') as f:
        json.dump(bundle, f, indent=4)
    
    logger.info(f"Successfully generated STIX bundle with {len(stix_objects)} objects -> {output_path}")

if __name__ == "__main__":
    # Point to your NEWEST normalised file from Step 4 of the pipeline
    INPUT_FILE = "ner/ner_results_v3_normalised.json" 
    OUTPUT_FILE = "cti_microservice_v1/curated_threats_stix3.json"
    
    generate_stix_bundle(INPUT_FILE, OUTPUT_FILE)