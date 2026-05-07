import json
import pandas as pd
import re
from pathlib import Path

# -----------------------------
# DEV-49 rule-based similarity / matching model
# -----------------------------

Wtrac = 0.6
Winfra = 0.3
Wstart = 0.1
PUSH_THRESHOLD = 0.6


def load_profile(profile_path):
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalise_text(text):
    text = str(text).lower().strip()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def get_profile_software_terms(profile):
    """
    Build a richer keyword set for SBOM matching.
    We use:
    - full asset name
    - words from asset name
    - CPE product field
    """
    software_terms = set()
    assets = profile.get("technology_stack", {}).get("assets", [])

    for asset in assets:
        asset_name = normalise_text(asset.get("asset_name", ""))
        cpe = normalise_text(asset.get("cpe", ""))

        if asset_name:
            software_terms.add(asset_name)

            # add some shorter useful phrases / words
            words = asset_name.split()
            if len(words) >= 2:
                software_terms.add(" ".join(words[:2]))
            for w in words:
                if len(w) > 2:
                    software_terms.add(w)

        if cpe:
            parts = cpe.split(":")
            if len(parts) >= 5:
                product = parts[4].replace("_", " ").strip()
                if product:
                    product = normalise_text(product)
                    software_terms.add(product)

                    product_words = product.split()
                    for w in product_words:
                        if len(w) > 2:
                            software_terms.add(w)

    return software_terms


def get_profile_metadata_terms(profile):
    """
    Build a richer keyword set for metadata matching.
    We use:
    - industry sector
    - full threat landscape entries
    - split MITRE / threat actor / keyword parts
    """
    metadata_terms = set()

    sector = profile.get("organizational_context", {}).get("industry_sector", "")
    if sector:
        metadata_terms.add(normalise_text(sector))

    threat_landscape = profile.get("risk_profile", {}).get("threat_landscape", [])
    for item in threat_landscape:
        item = normalise_text(item)
        if not item:
            continue

        metadata_terms.add(item)

        # split things like "T1110 - Brute Force"
        parts = re.split(r"[-,/]", item)
        for part in parts:
            part = normalise_text(part)
            if part:
                metadata_terms.add(part)

        # also split into words
        for word in item.split():
            if len(word) > 2:
                metadata_terms.add(word)

    return metadata_terms


def build_cti_text(row):
    return normalise_text(
        " ".join([
            str(row.get("indicator", "")),
            str(row.get("type", "")),
            str(row.get("description", "")),
            str(row.get("tags", "")),
            str(row.get("source", ""))
        ])
    )


def check_sbom_match(cti_row, profile_software_terms):
    text = build_cti_text(cti_row)

    for term in profile_software_terms:
        if term and term in text:
            return 1
    return 0


def check_network_match(cti_row):
    indicator = normalise_text(cti_row.get("indicator", ""))
    cti_type = normalise_text(cti_row.get("type", ""))
    description = normalise_text(cti_row.get("description", ""))
    tags = normalise_text(cti_row.get("tags", ""))

    network_types = {
        "ip-src", "ip-dst", "domain", "url", "hostname",
        "md5", "sha1", "sha256", "sha512"
    }

    network_keywords = [
        "ip", "domain", "url", "hostname", "hash",
        "server", "gateway", "firewall", "network"
    ]

    if cti_type in network_types:
        return 1

    combined_text = f"{indicator} {description} {tags}"
    for word in network_keywords:
        if word in combined_text:
            return 1

    return 0


def check_metadata_match(cti_row, profile_metadata_terms):
    text = build_cti_text(cti_row)

    for term in profile_metadata_terms:
        if term and term in text:
            return 1
    return 0


def calculate_score(msbom, mnetwork, mmetadata):
    return (Wtrac * msbom) + (Winfra * mnetwork) + (Wstart * mmetadata)


def make_decision(score):
    if score >= PUSH_THRESHOLD:
        return "Push"
    return "Filter"


def run_similarity_model(profile_path, cti_csv_path, output_path):
    profile = load_profile(profile_path)
    df = pd.read_csv(cti_csv_path)

    profile_software_terms = get_profile_software_terms(profile)
    profile_metadata_terms = get_profile_metadata_terms(profile)

    results = []

    for _, row in df.iterrows():
        msbom = check_sbom_match(row, profile_software_terms)
        mnetwork = check_network_match(row)
        mmetadata = check_metadata_match(row, profile_metadata_terms)

        score = calculate_score(msbom, mnetwork, mmetadata)
        decision = make_decision(score)

        results.append({
            "indicator": row.get("indicator", ""),
            "type": row.get("type", ""),
            "description": row.get("description", ""),
            "Msbom": msbom,
            "Mnetwork": mnetwork,
            "Mmetadata": mmetadata,
            "Score": round(score, 3),
            "Decision": decision
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(output_path, index=False)

    print("Similarity matching finished.")
    print("Output file:", output_path)
    print("Number of rows:", len(result_df))
    print("Push count:", (result_df["Decision"] == "Push").sum())
    print("Filter count:", (result_df["Decision"] == "Filter").sum())


if __name__ == "__main__":
    profile_file = Path("securebank_profile.json")
    cti_file = Path("clean_cti_dataset.csv")
    output_file = Path("similarity_results.csv")

    run_similarity_model(profile_file, cti_file, output_file)