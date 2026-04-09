# Trichoscan-B8
A multi-head deep learning system for automated hair and scalp analysis from close-up / dermoscope images.  
Built with EfficientNet-B0 and served via a Gradio web UI.

---

## Dataset

### Source
Images were collected from **DermNet NZ** (https://dermnetnz.org) — a publicly accessible clinical dermatology image library covering a wide range of scalp and hair conditions captured under dermoscopic / close-up conditions.

### Structure & Class Distribution

The dataset is organised into three independent classification tasks (heads), each with its own folder:

#### Hair Density  (`dataset/density/`)
| Class    | Images |
|----------|-------:|
| Sparse   |    305 |
| Moderate | 18,284 |
| Dense    |     52 |
| **Total**| **18,641** |

#### Hair Quality  (`dataset/quality/`)
| Class   | Images |
|---------|-------:|
| Damaged |    256 |
| Normal  |     66 |
| Healthy |      0 |
| **Total**| **322** |

#### Scalp Health  (`dataset/scalp/`)
| Class    | Images |
|----------|-------:|
| Dandruff |  2,060 |
| Oily     |     99 |
| Dry      |    135 |
| Healthy  |     27 |
| **Total**| **2,321** |

**Grand total across all tasks: ~21,284 images**

> Note: Each image belongs to exactly one task head. The dataset is multi-task — a single image is labelled for only one of the three heads (density / quality / scalp), with `-1` (ignore) for the other two.

### Number of Classes
| Task          | Classes | Labels                              |
|---------------|--------:|-------------------------------------|
| Hair Density  |       3 | Sparse, Moderate, Dense             |
| Hair Quality  |       3 | Damaged, Normal, Healthy            |
| Scalp Health  |       4 | Dandruff, Oily, Dry, Healthy        |
| **Total**     |  **10** |                                     |

---

## Training Configuration

### Image Size
All images are resized to **224 × 224 pixels** (standard ImageNet input size, compatible with EfficientNet-B0).

### Train / Validation Split
| Split      | Ratio | Description                        |
|------------|-------|------------------------------------|
| Train      | 80%   | Used for gradient updates          |
| Validation | 20%   | Used for loss & metric evaluation  |

Split is performed with a fixed random seed (`seed=42`) for reproducibility.

### Augmentation (Training Set)

Because several classes have limited samples, aggressive augmentation is applied during training to improve generalisation:

| Augmentation              | Parameters                                      |
|---------------------------|-------------------------------------------------|
| Resize                    | 256 × 256 (then random crop to 224 × 224)       |
| Random Horizontal Flip    | p = 0.5                                         |
| Random Vertical Flip      | p = 0.5                                         |
| Random Rotation           | ±30°                                            |
| Color Jitter              | brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05 |
| Random Grayscale          | p = 0.05                                        |
| Normalize                 | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] (ImageNet) |

Validation images are only resized and normalised — no augmentation.

---

## Model Architecture

**EfficientNet-B0** backbone (pretrained on ImageNet) with three independent classification heads:

```
Input (224×224×3)
    └── EfficientNet-B0 backbone (features)
        └── AdaptiveAvgPool2d → 1280-dim feature vector
            ├── Head: Density  → Dropout(0.3) → Linear(1280, 3)
            ├── Head: Quality  → Dropout(0.3) → Linear(1280, 3)
            └── Head: Scalp    → Dropout(0.3) → Linear(1280, 4)
```

- Loss: `CrossEntropyLoss(ignore_index=-1)` — ignores unlabelled heads per sample
- Optimizer: `AdamW` (lr=5e-5, weight_decay=1e-4)
- Scheduler: `CosineAnnealingLR` (T_max=20)
- Epochs: 20
- Batch size: 32

---

## Evaluation Metrics

Computed per head on the validation split:

| Metric       | Description                              |
|--------------|------------------------------------------|
| Accuracy     | Overall correct predictions              |
| F1 Score     | Weighted F1 across classes               |
| ROC-AUC      | Weighted One-vs-Rest AUC                 |

Run evaluation:
```bash
python evaluate.py
```

Latest results:

| Head    | Accuracy | F1 Score | ROC-AUC |
|---------|----------|----------|---------|
| Density | 98.05%   | 98.07%   | 99.55%  |
| Quality | 96.08%   | 98.00%   | N/A*    |
| Scalp   | 95.34%   | 97.36%   | 99.80%  |

*ROC-AUC not available when only one class is present in the validation split.

---

## Setup & Usage

### Install dependencies
```bash
pip install -r requirements.txt
```

### Download dataset
```bash
python download_dermoscopy.py
```
For Kaggle datasets, place your `kaggle.json` at `~/.kaggle/kaggle.json` first.  
Get it from: https://www.kaggle.com/settings → API → Create New Token

### Train
```bash
python train.py
```

### Evaluate
```bash
python evaluate.py
```

### Run the app
```bash
python app.py
```
Then open the printed URL in your browser.

---

## Project Structure

```
hair/
├── app.py                   # Gradio web UI
├── train.py                 # Training loop
├── evaluate.py              # Metrics evaluation
├── predict.py               # Inference helper
├── model.py                 # EfficientNet-B0 multi-head model
├── download_dermoscopy.py   # Dataset downloader (DermNet + Kaggle)
├── hair_model.pth           # Saved model weights
├── history.json             # Training history (loss + metrics per epoch)
└── dataset/
    ├── density/
    │   ├── sparse/
    │   ├── moderate/
    │   └── dense/
    ├── quality/
    │   ├── damaged/
    │   ├── normal/
    │   └── healthy/
    └── scalp/
        ├── dandruff/
        ├── oily/
        ├── dry/
        └── healthy/
```

---
