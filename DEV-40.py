
import pandas as pd
import re

# read
df = pd.read_csv("parsed_cti_dataset.csv")

# remove 
df = df.dropna(subset= ["indicator","type"])
df = df[df["indicator"].astype(str).str.strip() != ""]
df = df[df["type"].astype(str).str.strip() != ""]

# Fill missing values in other columns
df["description"] = df["description"].fillna("not available")
df["tags"]= df["tags"].fillna("none")
df["source"] = df["source"].fillna("unknown")

# clean function
def clean_text(text):
    text = str(text).strip()
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# clean text cilumns
df["description"] = df["description"].apply(clean_text)
df["tags"] = df["tags"].apply(clean_text)
df["source"] = df["source"].apply(clean_text)

# clean key columns
df["indicator"] = df["indicator"].astype(str).str.strip()
df["type"] = df["type"].astype(str).str.strip().str.lower()

#remove duplicates
df = df.drop_duplicates(subset=["indicator", "type"])

# save
df.to_csv("clean_cti_dataset.csv", index=False)

print("Cleaning finished.")
print("clean_cti_dataset.csv has been created.")
print("Number of rows:", len(df))
