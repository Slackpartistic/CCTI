from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

# Directly load the final fine-tuned model
# Path is relative to this file's location so it works on any machine
from pathlib import Path
model_dir = str(Path(__file__).resolve().parent)

print("Loading the fine-tuned SecBERT CTI model...")

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)

# Restore the default aggregation behavior:
# automatically merge subword tokens (simple)
# and automatically hide the 'O' labels
ner_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

test_text = "The attackers used Cobalt Strike to target the IP address 192.168.1.100 and downloaded ransomware."
print(f"\nTest text: {test_text}")

results = ner_pipeline(test_text)

print("\nModel extraction results:")
if not results:
    print(" (No entities found... the model may need more training data)")
else:
    for entity in results:
        # When using the "simple" aggregation strategy,
        # the label key becomes 'entity_group'
        print(
            f" - Entity: {entity['word']}, "
            f"Label: {entity['entity_group']}, "
            f"Confidence: {entity['score']:.4f}"
        )