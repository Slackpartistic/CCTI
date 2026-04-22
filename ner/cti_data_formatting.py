import pandas as pd
import re
import json

# Load Attribution sheet
df = pd.read_excel("data/misp/misp_categorized.xlsx", sheet_name="Attribution")

# Print column names 
print("Columns:", df.columns.tolist())

# Rename columns 
df = df.rename(columns={
    "ID": "attr_id",
    "Type": "type",
    "Value": "indicator",
    "Comment": "description",
    "Event ID": "event_id",
    "Event Info": "event_info",
    "Tags": "tags"
})

# Make sure all required columns exist
for col in ["event_id", "attr_id", "indicator", "type", "description", "tags", "event_info"]:
    if col not in df.columns:
        df[col] = ""

# Remove rows where key fields are missing or empty
df = df.dropna(subset=["indicator", "type"])
df = df[df["indicator"].astype(str).str.strip() != ""]
df = df[df["type"].astype(str).str.strip() != ""]


# Keep only text-rich attribution types for NER
allowed_types = {"campaign-name", "threat-actor", "text"}
df = df[df["type"].isin(allowed_types)]

# Fill missing values for text fields
df["description"] = df["description"].fillna("not available")
df["tags"] = df["tags"].fillna("none")
df["event_info"] = df["event_info"].fillna("")

def clean_text(text):
    text = str(text).strip()
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# Apply cleaning to text columns
df["description"] = df["description"].apply(clean_text)
df["tags"] = df["tags"].apply(clean_text)
df["event_info"] = df["event_info"].apply(clean_text)

# Clean key columns
df["indicator"] = df["indicator"].astype(str).str.strip()
df["type"] = df["type"].astype(str).str.strip().str.lower()

# Remove duplicate rows
df = df.drop_duplicates(subset=["indicator", "type"])

# Save cleaned dataset
df.to_csv("ner/clean_cti_dataset.csv", index=False)

# Convert cleaned data into NER input format
ner_input = []

for _, row in df.iterrows():
    text_parts = []

    if row["indicator"]:
        text_parts.append(f"Indicator: {row['indicator']}")

    if row["description"] != "not available":
        text_parts.append(f"Description: {row['description']}")

    if row["event_info"]:
        text_parts.append(f"Context: {row['event_info']}")

    if row["tags"] != "none":
        text_parts.append(f"Tags: {row['tags']}")

    raw_text = " | ".join(text_parts)

    ner_input.append({
        "event_id": str(row["event_id"]),
        "attr_id": str(row["attr_id"]),
        "raw_text": raw_text
    })

# Save JSON file for NER module
with open("ner/cti_ner_input.json", "w", encoding="utf-8") as f:
    json.dump(ner_input, f, indent=2, ensure_ascii=False)

print("Cleaning finished.")
print("clean_cti_dataset.csv has been created.")
print("NER input created: ner/cti_ner_input.json")
print("Number of rows:", len(ner_input))