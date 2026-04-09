"""
train.py  -  trains the multi-head HairAnalysisModel on dermoscopy images
"""
import os, sys, json, random
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.chdir(_HERE)

from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize
import numpy as np
from model import HairAnalysisModel

BASE_DIR   = Path(_HERE) / "dataset"
SAVE_PATH  = Path(_HERE) / "hair_model.pth"
EPOCHS     = 20
BATCH      = 32
LR         = 5e-5          # lower LR — dermoscopy images need careful fine-tuning
IMG_SIZE   = 224
MAX_PER_CLASS = 3000
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

DENSITY_LABELS = ["sparse", "moderate", "dense"]
QUALITY_LABELS = ["damaged", "normal", "healthy"]
SCALP_LABELS   = ["dandruff", "oily", "dry", "healthy"]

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
            if not folder.exists(): continue
            for img_path in get_images(folder):
                self.samples.append((img_path, i, -1, -1))

        for i, lbl in enumerate(QUALITY_LABELS):
            folder = BASE_DIR / "quality" / lbl
            if not folder.exists(): continue
            for img_path in get_images(folder):
                self.samples.append((img_path, -1, i, -1))

        for i, lbl in enumerate(SCALP_LABELS):
            folder = BASE_DIR / "scalp" / lbl
            if not folder.exists(): continue
            for img_path in get_images(folder):
                self.samples.append((img_path, -1, -1, i))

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

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    # Dermoscopy-specific: strong colour jitter (lighting varies a lot)
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

class TransformSubset(torch.utils.data.Dataset):
    """Wraps a Subset and overrides the transform applied to images."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        real_idx = self.subset.indices[idx]
        path, d_lbl, q_lbl, s_lbl = self.subset.dataset.samples[real_idx]
        try:
            pil_img = Image.open(path).convert("RGB")
        except Exception:
            pil_img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        if self.transform:
            pil_img = self.transform(pil_img)
        return pil_img, torch.tensor(d_lbl), torch.tensor(q_lbl), torch.tensor(s_lbl)

def train():
    print(f"[train] Device: {DEVICE}")
    full_ds = HairDataset(transform=train_tf)
    print(f"[train] Total samples: {len(full_ds)}")
    if len(full_ds) == 0:
        print("[ERROR] No images found!")
        return

    val_size   = max(1, int(0.2 * len(full_ds)))
    train_size = len(full_ds) - val_size

    # Use a generator for reproducible splits
    g = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=g)

    # Wrap val subset with proper val transforms (no augmentation)
    val_ds_proper = TransformSubset(val_ds, val_tf)

    train_loader = DataLoader(train_ds,       batch_size=BATCH, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds_proper,  batch_size=BATCH, shuffle=False, num_workers=0)

    model     = HairAnalysisModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc_density": [], "val_f1_density": [], "val_roc_density": [],
        "val_acc_quality": [], "val_f1_quality": [], "val_roc_quality": [],
        "val_acc_scalp":   [], "val_f1_scalp":   [], "val_roc_scalp":   [],
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, d_lbl, q_lbl, s_lbl in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"):
            imgs  = imgs.to(DEVICE); d_lbl = d_lbl.to(DEVICE); q_lbl = q_lbl.to(DEVICE); s_lbl = s_lbl.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = (criterion(out["density"], d_lbl) + criterion(out["quality"], q_lbl) + criterion(out["scalp"], s_lbl))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        model.eval()
        val_loss = 0.0
        all_preds  = {"density": [], "quality": [], "scalp": []}
        all_labels = {"density": [], "quality": [], "scalp": []}
        all_probs  = {"density": [], "quality": [], "scalp": []}
        with torch.no_grad():
            for imgs, d_lbl, q_lbl, s_lbl in val_loader:
                imgs  = imgs.to(DEVICE); d_lbl = d_lbl.to(DEVICE); q_lbl = q_lbl.to(DEVICE); s_lbl = s_lbl.to(DEVICE)
                out   = model(imgs)
                val_loss += (criterion(out["density"], d_lbl) + criterion(out["quality"], q_lbl) + criterion(out["scalp"], s_lbl)).item()
                for head, lbl in [("density", d_lbl), ("quality", q_lbl), ("scalp", s_lbl)]:
                    probs = torch.softmax(out[head], dim=1).cpu().numpy()
                    preds = out[head].argmax(1).cpu().numpy()
                    labels_np = lbl.cpu().numpy()
                    # Only include samples with valid labels (not -1)
                    valid = labels_np != -1
                    if valid.any():
                        all_preds[head].extend(preds[valid])
                        all_labels[head].extend(labels_np[valid])
                        all_probs[head].extend(probs[valid])

        val_loss /= len(val_loader)

        def compute_metrics(labels, preds, probs, n_classes):
            acc  = accuracy_score(labels, preds) * 100
            f1   = f1_score(labels, preds, average="weighted", zero_division=0) * 100
            try:
                bin_labels = label_binarize(labels, classes=list(range(n_classes)))
                roc = roc_auc_score(bin_labels, np.array(probs), multi_class="ovr", average="weighted") * 100
            except ValueError:
                roc = float("nan")
            return acc, f1, roc

        acc_d, f1_d, roc_d = compute_metrics(all_labels["density"], all_preds["density"], all_probs["density"], len(DENSITY_LABELS))
        acc_q, f1_q, roc_q = compute_metrics(all_labels["quality"], all_preds["quality"], all_probs["quality"], len(QUALITY_LABELS))
        acc_s, f1_s, roc_s = compute_metrics(all_labels["scalp"],   all_preds["scalp"],   all_probs["scalp"],   len(SCALP_LABELS))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc_density"].append(acc_d);  history["val_f1_density"].append(f1_d);  history["val_roc_density"].append(roc_d)
        history["val_acc_quality"].append(acc_q);  history["val_f1_quality"].append(f1_q);  history["val_roc_quality"].append(roc_q)
        history["val_acc_scalp"].append(acc_s);    history["val_f1_scalp"].append(f1_s);    history["val_roc_scalp"].append(roc_s)

        print(f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
        print(f"  density  -> acc={acc_d:.1f}%  f1={f1_d:.1f}%  roc_auc={roc_d:.1f}%")
        print(f"  quality  -> acc={acc_q:.1f}%  f1={f1_q:.1f}%  roc_auc={roc_q:.1f}%")
        print(f"  scalp    -> acc={acc_s:.1f}%  f1={f1_s:.1f}%  roc_auc={roc_s:.1f}%")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  [saved] best model -> {SAVE_PATH}")
        scheduler.step()

    with open(Path(_HERE) / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("\n[done] Training complete. Model saved to", SAVE_PATH)

if __name__ == "__main__":
    train()
