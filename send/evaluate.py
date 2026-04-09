"""
evaluate.py  -  compute accuracy, F1, and ROC-AUC for the saved model
Run: python evaluate.py
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.chdir(_HERE)

import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import label_binarize
from model import HairAnalysisModel

BASE_DIR   = Path(_HERE) / "dataset"
MODEL_PATH = Path(_HERE) / "hair_model.pth"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH      = 32
IMG_SIZE   = 224
MAX_PER_CLASS = 2000

DENSITY_LABELS = ["sparse", "moderate", "dense"]
QUALITY_LABELS = ["damaged", "normal", "healthy"]
SCALP_LABELS   = ["dandruff", "oily", "dry", "healthy"]

DISPLAY = {
    "density": ["Sparse", "Moderate", "Dense"],
    "quality": ["Damaged", "Normal", "Healthy"],
    "scalp":   ["Dandruff", "Oily", "Dry", "Healthy"],
}

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Sentinel value for "not labelled for this head" ──
IGNORE = -1

class HairDataset(Dataset):
    def __init__(self, transform=None):
        self.samples   = []
        self.transform = transform
        self._load()

    def _load(self):
        def get_images(folder, cap=MAX_PER_CLASS):
            imgs = list(folder.glob("*.jpg")) + list(folder.glob("*.png")) + list(folder.glob("*.jpeg"))
            random.shuffle(imgs)
            return imgs[:cap]

        for i, lbl in enumerate(DENSITY_LABELS):
            folder = BASE_DIR / "density" / lbl
            if not folder.exists():
                continue
            for p in get_images(folder):
                self.samples.append((p, i, IGNORE, IGNORE))

        for i, lbl in enumerate(QUALITY_LABELS):
            folder = BASE_DIR / "quality" / lbl
            if not folder.exists():
                continue
            for p in get_images(folder):
                self.samples.append((p, IGNORE, i, IGNORE))

        for i, lbl in enumerate(SCALP_LABELS):
            folder = BASE_DIR / "scalp" / lbl
            if not folder.exists():
                continue
            for p in get_images(folder):
                self.samples.append((p, IGNORE, IGNORE, i))

        random.shuffle(self.samples)
        print(f"[dataset] Loaded {len(self.samples)} samples total")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, d, q, s = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(d), torch.tensor(q), torch.tensor(s)


def evaluate():
    print(f"[evaluate] Device: {DEVICE}")

    random.seed(42)
    full_ds  = HairDataset(transform=val_tf)
    val_size = max(1, int(0.2 * len(full_ds)))
    g = torch.Generator().manual_seed(42)
    _, val_ds = random_split(full_ds, [len(full_ds) - val_size, val_size], generator=g)

    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = HairAnalysisModel().to(DEVICE)
    if MODEL_PATH.exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        print(f"[evaluate] Loaded weights from {MODEL_PATH}")
    else:
        print("[evaluate] WARNING: no trained weights found, using random weights.")
    model.eval()

    all_preds  = {"density": [], "quality": [], "scalp": []}
    all_labels = {"density": [], "quality": [], "scalp": []}
    all_probs  = {"density": [], "quality": [], "scalp": []}

    with torch.no_grad():
        for imgs, d_lbl, q_lbl, s_lbl in val_loader:
            imgs = imgs.to(DEVICE)
            out  = model(imgs)
            for head, lbl in [("density", d_lbl), ("quality", q_lbl), ("scalp", s_lbl)]:
                probs = torch.softmax(out[head], dim=1).cpu().numpy()
                preds = out[head].argmax(1).cpu().numpy()
                all_preds[head].extend(preds)
                all_labels[head].extend(lbl.numpy())
                all_probs[head].extend(probs)

    for head, display_labels in DISPLAY.items():
        y_true  = np.array(all_labels[head])
        y_pred  = np.array(all_preds[head])
        y_probs = np.array(all_probs[head])

        # Only evaluate samples that are labelled for this head
        valid   = y_true != IGNORE
        if valid.sum() == 0:
            print(f"\n  HEAD: {head.upper()} — no labelled samples in val split, skipping")
            continue
        y_true  = y_true[valid]
        y_pred  = y_pred[valid]
        y_probs = y_probs[valid]

        acc = accuracy_score(y_true, y_pred) * 100
        f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100

        try:
            present_classes = sorted(set(y_true))
            if len(present_classes) < 2:
                roc = float("nan")
            else:
                bin_true = label_binarize(y_true, classes=list(range(len(display_labels))))
                # keep only columns for present classes
                bin_true = bin_true[:, present_classes]
                probs_present = y_probs[:, present_classes]
                roc = roc_auc_score(bin_true, probs_present,
                                    multi_class="ovr", average="weighted") * 100
        except ValueError as e:
            roc = float("nan")
            print(f"  [warn] ROC-AUC skipped for {head}: {e}")

        present      = sorted(set(y_true) | set(y_pred))
        present_names = [display_labels[i] for i in present if i < len(display_labels)]

        print(f"\n{'='*52}")
        print(f"  HEAD : {head.upper()}")
        print(f"{'='*52}")
        print(f"  Accuracy  : {acc:.2f}%")
        print(f"  F1 Score  : {f1:.2f}%  (weighted)")
        print(f"  ROC-AUC   : {roc:.2f}%  (weighted OvR)" if not np.isnan(roc) else "  ROC-AUC   : N/A (single class in val)")
        print(f"\n  Classification Report:")
        print(classification_report(y_true, y_pred, labels=present,
                                    target_names=present_names, zero_division=0))
        print(f"  Confusion Matrix  (rows=true, cols=pred)  classes: {present_names}")
        print(confusion_matrix(y_true, y_pred, labels=present))

    print("\n[evaluate] Done.")


if __name__ == "__main__":
    evaluate()
