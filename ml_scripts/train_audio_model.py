# ================================
# Audio Deepfake Model Training
# ================================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import os

# ----------------
# Config
# ----------------
DATA_FILE = "audio_mfcc_features.csv"
MODEL_SAVE_PATH = "ml_models/audio_model.pt"
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

os.makedirs("ml_models", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------
# Dataset
# ----------------
class AudioDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ----------------
# Load Data
# ----------------
df = pd.read_csv(DATA_FILE)

# ASSUMPTION:
# All columns except 'label' are MFCC features
X = df.drop(columns=["label"]).values
y = df["label"].values

# Train / Val / Test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

train_loader = DataLoader(AudioDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(AudioDataset(X_val, y_val), batch_size=BATCH_SIZE)
test_loader  = DataLoader(AudioDataset(X_test, y_test), batch_size=BATCH_SIZE)

print("Dataset loaded successfully")

# ----------------
# Model
# ----------------
class AudioClassifier(nn.Module):
    def __init__(self, input_dim):
        super(AudioClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = AudioClassifier(X.shape[1]).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ----------------
# Training
# ----------------
print("\nStarting Training...\n")

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    preds, labels = [], []

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        preds.extend(torch.argmax(outputs, 1).cpu().numpy())
        labels.extend(y_batch.cpu().numpy())

    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | "
          f"Acc: {acc:.4f} | Prec: {prec:.4f} | Recall: {rec:.4f}")

# ----------------
# Validation
# ----------------
model.eval()
val_preds, val_labels = [], []

with torch.no_grad():
    for X_batch, y_batch in val_loader:
        outputs = model(X_batch.to(device))
        val_preds.extend(torch.argmax(outputs, 1).cpu().numpy())
        val_labels.extend(y_batch.numpy())

print("\nValidation Results:")
print("Accuracy :", accuracy_score(val_labels, val_preds))
print("Precision:", precision_score(val_labels, val_preds, zero_division=0))
print("Recall   :", recall_score(val_labels, val_preds, zero_division=0))

# ----------------
# Test
# ----------------
test_preds, test_labels = [], []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch.to(device))
        test_preds.extend(torch.argmax(outputs, 1).cpu().numpy())
        test_labels.extend(y_batch.numpy())

print("\nTest Results:")
print("Accuracy :", accuracy_score(test_labels, test_preds))
print("Precision:", precision_score(test_labels, test_preds, zero_division=0))
print("Recall   :", recall_score(test_labels, test_preds, zero_division=0))

# ----------------
# Save Model
# ----------------
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\n✅ Model saved successfully at {MODEL_SAVE_PATH}")
