import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

import config
from tools.cnn_model import PneumoniaCNN, CLASS_NAMES, IMAGE_SIZE

torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
MODEL_PATH = config.MODELS_DIR / "pneumonia_cnn.pt"
METRICS_PATH = config.OUTPUTS_DIR / "cnn_metrics.json"

train_tf = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

root = str(config.DATA_DIR)
train_ds = PneumoniaMNIST(split="train", transform=train_tf, download=True, size=IMAGE_SIZE, root=root)
val_ds = PneumoniaMNIST(split="val", transform=eval_tf, download=True, size=IMAGE_SIZE, root=root)
test_ds = PneumoniaMNIST(split="test", transform=eval_tf, download=True, size=IMAGE_SIZE, root=root)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Class weights to handle imbalance
train_labels = train_ds.labels.squeeze()
counts = np.bincount(train_labels, minlength=2)
weights = torch.tensor(len(train_labels) / (2 * counts), dtype=torch.float32).to(DEVICE)
print("Class counts:", counts.tolist(), "| Class weights:", [round(w, 3) for w in weights.tolist()])

model = PneumoniaCNN(num_classes=2).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)


def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.squeeze(1).long()
            preds = model(x).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())
    return np.array(all_labels), np.array(all_preds)


best_val_f1 = -1.0
start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.squeeze(1).long().to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)

    train_loss = running_loss / len(train_ds)
    y_val, p_val = evaluate(val_loader)
    val_f1 = f1_score(y_val, p_val, average="macro")
    val_acc = accuracy_score(y_val, p_val)
    scheduler.step(val_f1)

    marker = ""
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), MODEL_PATH)
        marker = "  <-- saved"

    print(f"Epoch {epoch:02d}/{EPOCHS} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}{marker}")

train_time = time.time() - start_time

# Final test evaluation with best model
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
y_test, p_test = evaluate(test_loader)
test_f1 = f1_score(y_test, p_test, average="macro")
test_acc = accuracy_score(y_test, p_test)
cm = confusion_matrix(y_test, p_test)

print("\n=== Test Results (best model) ===")
print(f"Accuracy: {test_acc:.4f}")
print(f"Macro F1: {test_f1:.4f}")
print("Confusion matrix [rows=true, cols=pred]:")
print(cm)
print(classification_report(y_test, p_test, target_names=CLASS_NAMES, digits=4))
print(f"Training time: {train_time:.1f} sec")

metrics = {
    "best_val_macro_f1": float(best_val_f1),
    "test_accuracy": float(test_acc),
    "test_macro_f1": float(test_f1),
    "confusion_matrix": cm.tolist(),
    "train_time_sec": float(train_time),
    "epochs": EPOCHS,
    "image_size": IMAGE_SIZE,
}
METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"Model saved to: {MODEL_PATH}")
print(f"Metrics saved to: {METRICS_PATH}")