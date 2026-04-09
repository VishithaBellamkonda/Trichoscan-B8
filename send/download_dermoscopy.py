"""
download_dermoscopy.py
======================
Downloads dermoscopy / trichoscopy images from free public sources and
organises them into the existing dataset folder structure:

  dataset/density/sparse/
  dataset/density/moderate/
  dataset/density/dense/
  dataset/quality/damaged/
  dataset/quality/normal/
  dataset/quality/healthy/
  dataset/scalp/dandruff/
  dataset/scalp/oily/
  dataset/scalp/dry/
  dataset/scalp/healthy/

Sources used (all free / no login required):
  1. DermNet NZ  – trichoscopy / scalp condition images (web scrape)
  2. Kaggle       – requires kaggle.json API key (optional, skipped if missing)

Usage:
  python download_dermoscopy.py

For Kaggle datasets, place your kaggle.json in ~/.kaggle/kaggle.json first.
Get it from: https://www.kaggle.com/settings  -> API -> Create New Token
"""

import os, sys, time, random, shutil, zipfile, json, re
from pathlib import Path
from urllib.request import urlretrieve, urlopen, Request
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from html.parser import HTMLParser

_HERE = Path(__file__).parent
DATASET_DIR = _HERE / "dataset"

# ── Folder map ────────────────────────────────────────────────────────────────
FOLDERS = {
    "density/sparse":   DATASET_DIR / "density" / "sparse",
    "density/moderate": DATASET_DIR / "density" / "moderate",
    "density/dense":    DATASET_DIR / "density" / "dense",
    "quality/damaged":  DATASET_DIR / "quality" / "damaged",
    "quality/normal":   DATASET_DIR / "quality" / "normal",
    "quality/healthy":  DATASET_DIR / "quality" / "healthy",
    "scalp/dandruff":   DATASET_DIR / "scalp" / "dandruff",
    "scalp/oily":       DATASET_DIR / "scalp" / "oily",
    "scalp/dry":        DATASET_DIR / "scalp" / "dry",
    "scalp/healthy":    DATASET_DIR / "scalp" / "healthy",
}
for p in FOLDERS.values():
    p.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ── DermNet NZ page → folder mapping ─────────────────────────────────────────
# Each entry: (dermnet_path, target_folder_key, max_images)
DERMNET_PAGES = [
    # Scalp / dandruff
    ("topics/dandruff",                       "scalp/dandruff",   150),
    ("topics/seborrhoeic-dermatitis",         "scalp/dandruff",   150),
    ("topics/pityriasis-capitis",             "scalp/dandruff",   100),
    # Scalp / oily
    ("topics/sebaceous-hyperplasia",          "scalp/oily",       150),
    ("topics/scalp-folliculitis",             "scalp/oily",       150),
    ("topics/folliculitis",                   "scalp/oily",       150),
    ("topics/acne",                           "scalp/oily",       100),
    # Scalp / dry
    ("topics/scalp-psoriasis",               "scalp/dry",         200),
    ("topics/lichen-planopilaris",            "scalp/dry",         150),
    ("topics/eczema",                         "scalp/dry",         150),
    ("topics/atopic-dermatitis",              "scalp/dry",         150),
    ("topics/contact-dermatitis",             "scalp/dry",         100),
    # Scalp / healthy
    ("topics/hair",                           "scalp/healthy",     200),
    ("topics/hair-and-scalp",                 "scalp/healthy",     200),
    ("topics/normal-hair",                    "scalp/healthy",     150),
    # Quality / damaged
    ("topics/trichorrhexis-nodosa",           "quality/damaged",   150),
    ("topics/hair-shaft-abnormalities",       "quality/damaged",   150),
    ("topics/trichotillomania",               "quality/damaged",   100),
    ("topics/alopecia-areata",                "quality/damaged",   200),
    ("topics/scarring-alopecia",              "quality/damaged",   100),
    # Quality / normal
    ("topics/hair-loss",                      "quality/normal",    200),
    ("topics/telogen-effluvium",              "quality/normal",    150),
    # Quality / healthy
    ("topics/hair-care",                      "quality/healthy",   200),
    ("topics/healthy-hair",                   "quality/healthy",   150),
    # Density / sparse  (alopecia = low density)
    ("topics/androgenetic-alopecia",          "density/sparse",    200),
    ("topics/female-pattern-hair-loss",       "density/sparse",    150),
    ("topics/telogen-effluvium",              "density/sparse",    100),
    ("topics/alopecia",                       "density/sparse",    150),
    # Density / moderate
    ("topics/hair-loss",                      "density/moderate",  200),
    ("topics/diffuse-hair-loss",              "density/moderate",  150),
    # Density / dense  (healthy full hair)
    ("topics/hair",                           "density/dense",     200),
    ("topics/hair-and-scalp",                 "density/dense",     150),
    ("topics/hirsutism",                      "density/dense",     100),
]

DERMNET_BASE = "https://dermnetnz.org/"


class ImgSrcParser(HTMLParser):
    """Collect all <img src=...> from a page."""
    def __init__(self):
        super().__init__()
        self.imgs = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            attrs = dict(attrs)
            src = attrs.get("src") or attrs.get("data-src") or ""
            if src:
                self.imgs.append(src)


def fetch_html(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            req = Request(url, headers=HEADERS)
            with urlopen(req, timeout=15) as r:
                return r.read().decode("utf-8", errors="ignore")
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [warn] Could not fetch {url}: {e}")
                return ""
            time.sleep(2 ** attempt)
    return ""


def download_image(url: str, dest: Path, name: str) -> bool:
    """Download a single image. Returns True on success."""
    ext = Path(urlparse(url).path).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ".jpg"
    fpath = dest / f"{name}{ext}"
    if fpath.exists():
        return True
    try:
        req = Request(url, headers=HEADERS)
        with urlopen(req, timeout=15) as r:
            data = r.read()
        if len(data) < 2000:          # skip tiny placeholder images
            return False
        fpath.write_bytes(data)
        return True
    except Exception:
        return False


def scrape_dermnet(page_path: str, folder: Path, max_imgs: int) -> int:
    url  = urljoin(DERMNET_BASE, page_path)
    html = fetch_html(url)
    if not html:
        return 0

    parser = ImgSrcParser()
    parser.feed(html)

    # Also look for gallery / lightbox links in href
    img_urls = set()
    for src in parser.imgs:
        if not src.startswith("http"):
            src = urljoin(url, src)
        # Only keep actual photo URLs (skip icons, logos, SVGs)
        if any(x in src for x in ["/cdn-cgi/", "logo", "icon", ".svg", "placeholder"]):
            continue
        if re.search(r"\.(jpg|jpeg|png|webp)", src, re.I):
            img_urls.add(src)

    # Also scrape linked sub-pages (image gallery pages)
    gallery_links = re.findall(r'href="(/topics/[^"]+)"', html)
    for link in gallery_links[:5]:
        sub_url  = urljoin(DERMNET_BASE, link)
        sub_html = fetch_html(sub_url)
        if sub_html:
            p2 = ImgSrcParser()
            p2.feed(sub_html)
            for src in p2.imgs:
                if not src.startswith("http"):
                    src = urljoin(sub_url, src)
                if re.search(r"\.(jpg|jpeg|png|webp)", src, re.I):
                    img_urls.add(src)

    img_urls = list(img_urls)[:max_imgs]
    saved = 0
    for i, img_url in enumerate(img_urls):
        slug = re.sub(r"[^a-z0-9]", "_", page_path.split("/")[-1])
        name = f"dermnet_{slug}_{i:04d}"
        if download_image(img_url, folder, name):
            saved += 1
        time.sleep(0.3)   # be polite

    return saved


# ── Kaggle datasets ───────────────────────────────────────────────────────────
# Map: (kaggle_dataset_slug, subfolder_inside_zip, target_folder_key)
KAGGLE_DATASETS = [
    # Alopecia / hair loss severity → density sparse
    ("pkdarabi/medical-image-dataset-skin-disease-classification",
     None, "quality/damaged"),
    # Scalp conditions
    ("shubhamgoel27/dermnet",
     "train", None),   # multi-class, handled specially below
]

DERMNET_KAGGLE_MAP = {
    # DermNet Kaggle folder name  →  our folder key
    "Alopecia Areata":            "density/sparse",
    "Androgenetic Alopecia":      "density/sparse",
    "Telogen Effluvium":          "density/sparse",
    "Hair Loss":                  "density/moderate",
    "Dandruff":                   "scalp/dandruff",
    "Seborrhoeic Dermatitis":     "scalp/dandruff",
    "Scalp Psoriasis":            "scalp/dry",
    "Lichen Planopilaris":        "scalp/dry",
    "Trichorrhexis Nodosa":       "quality/damaged",
    "Hair Shaft Abnormalities":   "quality/damaged",
    "Normal Skin":                "scalp/healthy",
    "Healthy":                    "scalp/healthy",
}


def try_kaggle():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("\n[kaggle] kaggle.json not found — skipping Kaggle downloads.")
        print("  To enable: go to https://www.kaggle.com/settings -> API -> Create New Token")
        print("  Save the file to ~/.kaggle/kaggle.json")
        return

    try:
        import kaggle  # noqa
    except ImportError:
        print("[kaggle] kaggle package not installed. Run: pip install kaggle")
        return

    tmp = _HERE / "_kaggle_tmp"
    tmp.mkdir(exist_ok=True)

    # ── DermNet Kaggle (multi-class) ──
    slug = "shubhamgoel27/dermnet"
    print(f"\n[kaggle] Downloading {slug} ...")
    try:
        os.system(f'kaggle datasets download -d {slug} -p "{tmp}" --unzip')
        # Walk downloaded folders and copy to our structure
        for src_dir in (tmp / "train").iterdir() if (tmp / "train").exists() else []:
            folder_name = src_dir.name
            target_key  = None
            for k, v in DERMNET_KAGGLE_MAP.items():
                if k.lower() in folder_name.lower():
                    target_key = v
                    break
            if target_key is None:
                continue
            dest = FOLDERS[target_key]
            imgs = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png"))
            for i, img in enumerate(imgs[:300]):
                shutil.copy(img, dest / f"kaggle_{folder_name.replace(' ','_')}_{i:04d}{img.suffix}")
            print(f"  Copied {min(len(imgs),300)} images → {target_key}")
    except Exception as e:
        print(f"  [warn] Kaggle download failed: {e}")

    shutil.rmtree(tmp, ignore_errors=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Dermoscopy / Trichoscopy Dataset Downloader")
    print("=" * 60)

    total = 0

    # 1. DermNet NZ scraping
    print("\n[1/2] Scraping DermNet NZ ...")
    for page_path, folder_key, max_imgs in DERMNET_PAGES:
        folder = FOLDERS[folder_key]
        existing = len(list(folder.glob("*.jpg")) + list(folder.glob("*.png")))
        if existing >= max_imgs:
            print(f"  [skip] {folder_key} already has {existing} images")
            continue
        print(f"  Scraping {page_path} → {folder_key} (want {max_imgs}) ...", end=" ", flush=True)
        n = scrape_dermnet(page_path, folder, max_imgs - existing)
        print(f"saved {n}")
        total += n
        time.sleep(1)

    # 2. Kaggle (optional)
    print("\n[2/2] Trying Kaggle ...")
    try_kaggle()

    # Summary
    print("\n" + "=" * 60)
    print("  Download complete. Folder summary:")
    for key, folder in FOLDERS.items():
        n = len(list(folder.glob("*.jpg")) + list(folder.glob("*.png")) + list(folder.glob("*.jpeg")))
        print(f"  {key:<25} {n:>5} images")
    print("=" * 60)
    print("\nNow run:  python train.py")


if __name__ == "__main__":
    main()
