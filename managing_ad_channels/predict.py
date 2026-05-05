import torch
import spacy
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

SAVE_PATH = "saved_model"
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load once
tokenizer = DistilBertTokenizerFast.from_pretrained(SAVE_PATH)
model     = DistilBertForSequenceClassification.from_pretrained(SAVE_PATH)
model.to(DEVICE)
model.eval()

nlp = spacy.load("en_core_web_sm")

NOISE_WORDS = {
    "monday","tuesday","wednesday","thursday","friday",
    "india","usa","europe","asia","global","new","launch",
}

def extract_brands(text):
    doc = spacy.load("en_core_web_sm")(text)
    brands = set()
    for ent in doc.ents:
        if ent.label_ in ("ORG", "PRODUCT"):
            name = ent.text.strip()
            if name.lower() not in NOISE_WORDS and len(name) > 1:
                brands.add(name)
    # Fallback: proper nouns not caught by NER
    if not brands:
        for token in doc:
            if token.pos_ == "PROPN" and token.text.lower() not in NOISE_WORDS:
                brands.add(token.text)
    return list(brands)

def predict(text: str):
    inputs = tokenizer(
        text, return_tensors="pt",
        truncation=True, padding=True, max_length=128
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    pred_id = logits.argmax().item()
    label   = model.config.id2label[pred_id]
    score   = torch.softmax(logits, dim=-1)[0][pred_id].item()
    brands  = extract_brands(text)
    return {"intent": label, "confidence": round(score, 3), "brands": brands}

if __name__ == "__main__":
    samples = [
        "Nike launches new summer campaign with exclusive discounts — shop now!",
        "Samsung explains how its AMOLED display reduces eye strain.",
        "Apple reports Q3 earnings with revenue of $89 billion.",
    ]
    for s in samples:
        result = predict(s)
        print(f"\nText   : {s}")
        print(f"Intent : {result['intent']}  ({result['confidence']*100:.1f}%)")
        print(f"Brands : {result['brands']}")