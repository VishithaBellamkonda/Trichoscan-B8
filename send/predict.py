"""
predict.py  –  inference helper used by app.py
"""
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image
from model import HairAnalysisModel

MODEL_PATH = Path(__file__).parent / "hair_model.pth"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

DENSITY_LABELS = ["Sparse", "Moderate", "Dense"]
QUALITY_LABELS = ["Damaged", "Normal", "Healthy"]
SCALP_LABELS   = ["Dandruff", "Oily", "Dry", "Healthy"]

ADVICE = {
    "density": {
        "Sparse":   "Hair density is low. Consider consulting a trichologist. Minoxidil or PRP therapy may help.",
        "Moderate": "Hair density is average. Maintain a balanced diet rich in biotin and iron.",
        "Dense":    "Excellent hair density. Keep up your current hair care routine.",
    },
    "quality": {
        "Damaged":  "Hair shows signs of damage. Reduce heat styling, use deep conditioning treatments.",
        "Normal":   "Hair quality is normal. Regular oiling and gentle shampoo will maintain it.",
        "Healthy":  "Hair is in great condition. Continue your current routine.",
    },
    "scalp": {
        "Dandruff": "Dandruff detected. Use anti-dandruff shampoo with zinc pyrithione or ketoconazole.",
        "Oily":     "Scalp is oily. Wash more frequently with a clarifying shampoo.",
        "Dry":      "Scalp is dry. Use moisturising shampoo and scalp oils like jojoba or argan.",
        "Healthy":  "Scalp is healthy. Maintain hydration and a balanced diet.",
    },
}

_model = None

def load_model():
    global _model
    if _model is None:
        _model = HairAnalysisModel().to(DEVICE)
        if MODEL_PATH.exists():
            _model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
            print(f"[predict] Loaded weights from {MODEL_PATH}")
        else:
            print("[predict] WARNING: no trained weights found, using random weights.")
        _model.eval()
    return _model

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def predict(image: Image.Image) -> dict:
    model = load_model()
    tensor = tf(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)

    def top(logits, labels):
        probs = torch.softmax(logits, dim=1)[0]
        idx   = probs.argmax().item()
        return labels[idx], {labels[i]: round(probs[i].item()*100, 1) for i in range(len(labels))}

    d_lbl, d_probs = top(out["density"], DENSITY_LABELS)
    q_lbl, q_probs = top(out["quality"], QUALITY_LABELS)
    s_lbl, s_probs = top(out["scalp"],   SCALP_LABELS)

    return {
        "density":       d_lbl,
        "density_probs": d_probs,
        "quality":       q_lbl,
        "quality_probs": q_probs,
        "scalp":         s_lbl,
        "scalp_probs":   s_probs,
        "advice": {
            "density": ADVICE["density"][d_lbl],
            "quality": ADVICE["quality"][q_lbl],
            "scalp":   ADVICE["scalp"][s_lbl],
        }
    }
