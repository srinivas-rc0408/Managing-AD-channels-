import os
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_scheduler
)
from torch.optim import AdamW

# ── Config ──────────────────────────────────────────────
MODEL_NAME   = "distilbert-base-uncased"
SAVE_PATH    = "saved_model"
DATA_PATH    = "data/ads_data.csv"
MAX_LEN      = 128
BATCH_SIZE   = 16
EPOCHS       = 3
LR           = 2e-5
LABEL2ID     = {"Informational": 0, "Neutral": 1, "Promotional": 2}
ID2LABEL     = {v: k for k, v in LABEL2ID.items()}
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ── Dataset ─────────────────────────────────────────────
class AdDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True,
            max_length=MAX_LEN, return_tensors="pt"
        )
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }

# ── Load & split data ────────────────────────────────────
df = pd.read_csv(DATA_PATH)
df["label_id"] = df["label"].map(LABEL2ID)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(), df["label_id"].tolist(),
    test_size=0.2, random_state=42, stratify=df["label_id"]
)

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

train_dataset = AdDataset(X_train, y_train, tokenizer)
test_dataset  = AdDataset(X_test,  y_test,  tokenizer)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE)

# ── Model ────────────────────────────────────────────────
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=ID2LABEL,
    label2id=LABEL2ID
)
model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=LR)
num_steps = EPOCHS * len(train_loader)
scheduler = get_scheduler("linear", optimizer=optimizer,
                           num_warmup_steps=0, num_training_steps=num_steps)

# ── Training loop ────────────────────────────────────────
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} — Loss: {avg_loss:.4f}")

# ── Evaluation ───────────────────────────────────────────
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(batch["labels"].cpu().numpy())

print("\nClassification Report:")
print(classification_report(
    all_labels, all_preds,
    target_names=list(LABEL2ID.keys())
))

# ── Save model & tokenizer ───────────────────────────────
os.makedirs(SAVE_PATH, exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"\nModel saved to: {SAVE_PATH}/")