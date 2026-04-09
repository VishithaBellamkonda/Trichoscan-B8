import torch
import torch.nn as nn
from torchvision import models

class HairAnalysisModel(nn.Module):
    """
    Multi-head EfficientNet-B0 model that predicts:
      - hair_density  : sparse / moderate / dense          (3 classes)
      - hair_quality  : damaged / normal / healthy         (3 classes)
      - scalp_health  : dandruff / oily / dry / healthy    (4 classes)
    """
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # keep everything except the classifier
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 1280  # EfficientNet-B0 output channels

        self.head_density = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(feat_dim, 3))
        self.head_quality = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(feat_dim, 3))
        self.head_scalp = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(feat_dim, 4))

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).flatten(1)
        return {
            "density": self.head_density(x),
            "quality": self.head_quality(x),
            "scalp":   self.head_scalp(x),
        }
