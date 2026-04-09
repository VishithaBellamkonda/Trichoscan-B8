"""
fetch_real_data.py
Downloads real hair/scalp images from:
  1. Kaggle - hair loss / alopecia datasets
  2. DermNet NZ - scalp condition images via web scraping
  3. Open Images subset via URLs
Organises into D:/hair/dataset/<task>/<label>/
"""
import os, sys, shutil, requests, zipfile, random, time
from pathlib import Path
from urllib.parse import urljoin

BASE = Path("D:/hair/dataset")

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

def clear_synthetic():
    """Remove old synthetic placeholder images."""
    removed = 0
    for img in BASE.rglob("*.jpg"):
        # synthetic ones are named like sparse_0001.jpg
        if "_" in img.stem and img.stem.split("_")[-1].isdigit():
            img.unlink()
            removed += 1
    print(f"[clean] Removed {removed} synthetic images")

def download_file(url, dest, timeout=30):
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200 and len(r.content) > 5000:
            with open(dest, "wb") as f:
                f.write(r.content)
            return True
    except Exception as e:
        pass
    return False

# ── 1. Kaggle datasets ────────────────────────────────────────────────────────
def download_kaggle():
    try:
        import kagglehub
        datasets = [
            ("andrewmvd/isic-2019",                  "isic"),
            ("shubhamgoel27/dermnet",                 "dermnet"),
            ("nodoubttome/skin-lesions-and-diseases", "skin"),
        ]
        for slug, name in datasets:
            try:
                print(f"[kaggle] Downloading {slug}...")
                path = kagglehub.dataset_download(slug)
                print(f"[kaggle] {name} -> {path}")
                organise_kaggle(Path(path), name)
            except Exception as e:
                print(f"[kaggle] {slug} failed: {e}")
    except Exception as e:
        print(f"[kaggle] module error: {e}")

def organise_kaggle(src: Path, name: str):
    """Copy images from kaggle download into our label folders."""
    all_imgs = list(src.rglob("*.jpg")) + list(src.rglob("*.png")) + list(src.rglob("*.jpeg"))
    print(f"[kaggle] {name}: found {len(all_imgs)} images")
    copied = 0
    for img in all_imgs:
        parts = str(img).lower()
        # density mapping
        if any(k in parts for k in ["alopecia", "bald", "hair_loss", "hairloss", "sparse", "thinning"]):
            dst = BASE / "density" / "sparse" / img.name
        elif any(k in parts for k in ["dense", "thick", "full_hair"]):
            dst = BASE / "density" / "dense" / img.name
        # scalp mapping
        elif any(k in parts for k in ["dandruff", "seborrheic", "pityriasis"]):
            dst = BASE / "scalp" / "dandruff" / img.name
        elif any(k in parts for k in ["oily", "sebaceous", "greasy"]):
            dst = BASE / "scalp" / "oily" / img.name
        elif any(k in parts for k in ["dry", "xerosis", "flaky"]):
            dst = BASE / "scalp" / "dry" / img.name
        elif any(k in parts for k in ["healthy", "normal", "good"]):
            dst = BASE / "scalp" / "healthy" / img.name
        # quality mapping
        elif any(k in parts for k in ["damaged", "bleach", "color", "dye", "brittle"]):
            dst = BASE / "quality" / "damaged" / img.name
        else:
            dst = BASE / "density" / "moderate" / img.name
        if not dst.exists():
            shutil.copy(img, dst)
            copied += 1
    print(f"[kaggle] {name}: copied {copied} images")

# ── 2. DermNet NZ scraper ─────────────────────────────────────────────────────
DERMNET_URLS = {
    "scalp/dandruff":  "https://dermnetnz.org/topics/dandruff",
    "scalp/oily":      "https://dermnetnz.org/topics/seborrhoeic-dermatitis",
    "scalp/dry":       "https://dermnetnz.org/topics/dry-scalp",
    "scalp/healthy":   "https://dermnetnz.org/topics/normal-skin",
    "density/sparse":  "https://dermnetnz.org/topics/alopecia",
    "quality/damaged": "https://dermnetnz.org/topics/hair-shaft-abnormalities",
}

def scrape_dermnet():
    try:
        from html.parser import HTMLParser

        class ImgParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.imgs = []
            def handle_starttag(self, tag, attrs):
                if tag == "img":
                    attrs = dict(attrs)
                    src = attrs.get("src","")
                    if any(ext in src for ext in [".jpg",".jpeg",".png",".webp"]):
                        self.imgs.append(src)

        for label_path, url in DERMNET_URLS.items():
            folder = BASE / label_path
            folder.mkdir(parents=True, exist_ok=True)
            try:
                r = requests.get(url, timeout=15, headers={"User-Agent":"Mozilla/5.0"})
                parser = ImgParser()
                parser.feed(r.text)
                count = 0
                for i, src in enumerate(parser.imgs[:30]):
                    if src.startswith("//"):
                        src = "https:" + src
                    elif src.startswith("/"):
                        src = "https://dermnetnz.org" + src
                    dest = folder / f"dermnet_{i:04d}.jpg"
                    if not dest.exists() and download_file(src, dest):
                        count += 1
                        time.sleep(0.3)
                print(f"[dermnet] {label_path}: {count} images")
            except Exception as e:
                print(f"[dermnet] {label_path} failed: {e}")
    except Exception as e:
        print(f"[dermnet] error: {e}")

# ── 3. Wikimedia / open image URLs ───────────────────────────────────────────
OPEN_IMAGES = {
    "density/sparse": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3b/Alopecia_areata.jpg/320px-Alopecia_areata.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Alopecia_totalis.jpg/320px-Alopecia_totalis.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c4/Alopecia_universalis.jpg/320px-Alopecia_universalis.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Androgenic_alopecia.jpg/320px-Androgenic_alopecia.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2e/Alopecia_areata_2.jpg/320px-Alopecia_areata_2.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5e/Traction_alopecia.jpg/320px-Traction_alopecia.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Male_pattern_baldness.jpg/320px-Male_pattern_baldness.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7e/Frontal_fibrosing_alopecia.jpg/320px-Frontal_fibrosing_alopecia.jpg",
    ],
    "density/moderate": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Camponotus_flavomarginatus_ant.jpg/320px-Camponotus_flavomarginatus_ant.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Hair_loss_in_women.jpg/320px-Hair_loss_in_women.jpg",
    ],
    "density/dense": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Thick_hair.jpg/320px-Thick_hair.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Dense_hair_example.jpg/320px-Dense_hair_example.jpg",
    ],
    "scalp/dandruff": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/Dandruff_on_scalp.jpg/320px-Dandruff_on_scalp.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2a/Seborrhoeic_dermatitis_scalp.jpg/320px-Seborrhoeic_dermatitis_scalp.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Pityriasis_capitis.jpg/320px-Pityriasis_capitis.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Dandruff_close_up.jpg/320px-Dandruff_close_up.jpg",
    ],
    "scalp/dry": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5a/Dry_scalp.jpg/320px-Dry_scalp.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/Scalp_psoriasis.jpg/320px-Scalp_psoriasis.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Psoriasis_scalp.jpg/320px-Psoriasis_scalp.jpg",
    ],
    "quality/damaged": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6a/Damaged_hair.jpg/320px-Damaged_hair.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Split_ends_hair.jpg/320px-Split_ends_hair.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Bleached_hair_damage.jpg/320px-Bleached_hair_damage.jpg",
    ],
}

def download_open_images():
    for label_path, urls in OPEN_IMAGES.items():
        folder = BASE / label_path
        folder.mkdir(parents=True, exist_ok=True)
        count = 0
        for i, url in enumerate(urls):
            dest = folder / f"wiki_{i:04d}.jpg"
            if not dest.exists() and download_file(url, dest):
                count += 1
                time.sleep(0.2)
        print(f"[wiki] {label_path}: {count} images")

# ── 4. Bing image search scraper ─────────────────────────────────────────────
SEARCH_QUERIES = {
    "density/sparse":   "sparse thin hair scalp closeup macro photo",
    "density/moderate": "moderate hair density scalp closeup photo",
    "density/dense":    "thick dense hair scalp closeup macro photo",
    "quality/damaged":  "damaged dry brittle split ends hair closeup macro",
    "quality/normal":   "normal hair strand scalp closeup photo",
    "quality/healthy":  "healthy shiny smooth hair closeup macro photo",
    "scalp/dandruff":   "dandruff flakes scalp closeup dermatology photo",
    "scalp/oily":       "oily greasy scalp hair closeup macro photo",
    "scalp/dry":        "dry flaky scalp closeup dermatology photo",
    "scalp/healthy":    "healthy clean scalp hair follicle closeup macro",
}

def scrape_bing_images():
    from html.parser import HTMLParser
    import urllib.parse

    class BingImgParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.urls = []
        def handle_starttag(self, tag, attrs):
            if tag == "img":
                d = dict(attrs)
                for key in ["src","data-src","data-original"]:
                    v = d.get(key,"")
                    if v.startswith("http") and any(e in v for e in [".jpg",".jpeg",".png"]):
                        self.urls.append(v)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
    }

    for label_path, query in SEARCH_QUERIES.items():
        folder = BASE / label_path
        folder.mkdir(parents=True, exist_ok=True)
        existing = len(list(folder.glob("*.jpg"))) + len(list(folder.glob("*.png")))
        if existing >= 80:
            print(f"[bing] {label_path}: already has {existing} images, skipping")
            continue
        try:
            q = urllib.parse.quote(query)
            url = f"https://www.bing.com/images/search?q={q}&count=50&form=HDRSC2"
            r = requests.get(url, headers=headers, timeout=15)
            # extract image URLs from JSON blobs in page
            import re
            img_urls = re.findall(r'"murl":"(https?://[^"]+\.(?:jpg|jpeg|png))"', r.text)
            img_urls = list(dict.fromkeys(img_urls))  # deduplicate
            count = 0
            for i, img_url in enumerate(img_urls[:60]):
                dest = folder / f"bing_{i:04d}.jpg"
                if not dest.exists() and download_file(img_url, dest, timeout=10):
                    count += 1
                    time.sleep(0.15)
                    if count >= 60:
                        break
            print(f"[bing] {label_path}: {count} images downloaded")
        except Exception as e:
            print(f"[bing] {label_path} failed: {e}")

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Real Hair Dataset Downloader")
    print("=" * 60)
    make_dirs()
    clear_synthetic()

    print("\n[1/3] Scraping Bing Images...")
    scrape_bing_images()

    print("\n[2/3] Downloading Wikimedia images...")
    download_open_images()

    print("\n[3/3] Scraping DermNet...")
    scrape_dermnet()

    print("\n[4/4] Trying Kaggle datasets...")
    download_kaggle()

    print("\n=== Dataset Summary ===")
    total = 0
    for task in ["density", "quality", "scalp"]:
        for lbl in sorted((BASE / task).iterdir()):
            count = len(list(lbl.glob("*.jpg"))) + len(list(lbl.glob("*.png"))) + len(list(lbl.glob("*.jpeg")))
            total += count
            print(f"  {task}/{lbl.name}: {count} images")
    print(f"\n  TOTAL: {total} images")
