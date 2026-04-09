"""
download_data.py
Downloads and organises hair/scalp datasets from Kaggle and open sources.
Folder layout produced:
  D:/hair/dataset/
    density/  sparse/  moderate/  dense/
    quality/  damaged/ normal/    healthy/
    scalp/    dandruff/ oily/     dry/     healthy/
"""
import os, shutil, zipfile, urllib.request, random
from pathlib import Path

BASE = Path("D:/hair/dataset")

# ── label maps ────────────────────────────────────────────────────────────────
DENSITY_LABELS = ["sparse", "moderate", "dense"]
QUALITY_LABELS = ["damaged", "normal", "healthy"]
SCALP_LABELS   = ["dandruff", "oily", "dry", "healthy"]

def make_dirs():
    for lbl in DENSITY_LABELS:
        (BASE / "density" / lbl).mkdir(parents=True, exist_ok=True)
    for lbl in QUALITY_LABELS:
        (BASE / "quality" / lbl).mkdir(parents=True, exist_ok=True)
    for lbl in SCALP_LABELS:
        (BASE / "scalp" / lbl).mkdir(parents=True, exist_ok=True)

def try_kaggle_download():
    """Try to pull datasets via kagglehub if credentials exist."""
    try:
        import kagglehub
        print("[kaggle] Downloading hair-loss dataset...")
        path = kagglehub.dataset_download("amitkumar2596/hair-loss-dataset")
        print(f"[kaggle] Downloaded to {path}")
        return Path(path)
    except Exception as e:
        print(f"[kaggle] Skipped ({e})")
        return None

def try_dermnet_download():
    """Download DermNet scalp/hair images via direct URL."""
    urls = {
        "scalp/dandruff": "https://datasets.dermnet.com/dandruff/",  # placeholder
    }
    print("[dermnet] DermNet requires manual download from https://dermnet.com/image-library")
    print("          Place images in D:/hair/dataset/scalp/<label>/ folders manually.")

def generate_synthetic_placeholders():
    """
    Creates small synthetic placeholder images so training can start
    immediately even without real data. Replace with real images for
    production-quality results.
    """
    try:
        import numpy as np
        from PIL import Image
        print("[synthetic] Generating placeholder images for all classes...")
        rng = random.Random(42)

        configs = [
            ("density", DENSITY_LABELS, {"sparse":(180,160,140),"moderate":(120,100,80),"dense":(60,40,20)}),
            ("quality", QUALITY_LABELS, {"damaged":(200,150,100),"normal":(160,120,80),"healthy":(100,80,60)}),
            ("scalp",   SCALP_LABELS,   {"dandruff":(240,230,220),"oily":(180,170,100),"dry":(210,190,170),"healthy":(200,180,160)}),
        ]

        for task, labels, color_map in configs:
            for lbl in labels:
                folder = BASE / task / lbl
                existing = list(folder.glob("*.jpg"))
                needed = max(0, 80 - len(existing))
                base_color = color_map[lbl]
                for i in range(needed):
                    arr = np.zeros((224, 224, 3), dtype=np.uint8)
                    for c in range(3):
                        noise = np.random.randint(-30, 30, (224, 224))
                        arr[:,:,c] = np.clip(base_color[c] + noise, 0, 255)
                    # add simple texture lines to simulate hair
                    for _ in range(rng.randint(20, 60)):
                        x = rng.randint(0, 223)
                        arr[x, :, :] = np.clip(arr[x, :, :] - 40, 0, 255)
                    img = Image.fromarray(arr)
                    img.save(folder / f"{lbl}_{i:04d}.jpg")
                print(f"  [synthetic] {task}/{lbl}: {needed} images created")
        print("[synthetic] Done.")
    except Exception as e:
        print(f"[synthetic] Failed: {e}")

if __name__ == "__main__":
    make_dirs()
    kaggle_path = try_kaggle_download()
    # If kaggle data downloaded, copy images into our structure
    if kaggle_path and kaggle_path.exists():
        print("[kaggle] Organising downloaded images...")
        all_imgs = list(kaggle_path.rglob("*.jpg")) + list(kaggle_path.rglob("*.png"))
        for img in all_imgs:
            name = img.stem.lower()
            if any(k in name for k in ["sparse","thin","bald","loss"]):
                shutil.copy(img, BASE / "density" / "sparse" / img.name)
            elif any(k in name for k in ["dense","thick","full"]):
                shutil.copy(img, BASE / "density" / "dense" / img.name)
            else:
                shutil.copy(img, BASE / "density" / "moderate" / img.name)
    generate_synthetic_placeholders()
    print("\n[done] Dataset ready at", BASE)
    for task in ["density","quality","scalp"]:
        for lbl in (BASE/task).iterdir():
            count = len(list(lbl.glob("*.jpg"))) + len(list(lbl.glob("*.png")))
            print(f"  {task}/{lbl.name}: {count} images")
