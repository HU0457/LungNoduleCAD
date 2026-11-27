"""阶段一（CADe）模型定义：2D ResUNet 肺结节分割网络 + DenseNet-121 切片分类器。

支持在安装 PyTorch 的 GPU 环境中直接训练与推理；
同时提供轻量级纯 NumPy 形态学/阈值基准检测器供无 GPU 环境端到端验证。
"""
from typing import Dict, Tuple
import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class ResidualConvBlock2D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            self.shortcut = (
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
                if in_ch != out_ch
                else nn.Identity()
            )
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.conv(x) + self.shortcut(x))


    class ResUNet2D(nn.Module):
        """用于 Kaggle Lung_Nodule_Dataset 的 2D 残差 U-Net 肺结节分割网络。"""

        def __init__(self, in_channels: int = 1, base_ch: int = 32) -> None:
            super().__init__()
            self.enc1 = ResidualConvBlock2D(in_channels, base_ch)
            self.enc2 = ResidualConvBlock2D(base_ch, base_ch * 2)
            self.enc3 = ResidualConvBlock2D(base_ch * 2, base_ch * 4)
            self.bottleneck = ResidualConvBlock2D(base_ch * 4, base_ch * 8)
            self.pool = nn.MaxPool2d(2)

            self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
            self.dec3 = ResidualConvBlock2D(base_ch * 8, base_ch * 4)
            self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
            self.dec2 = ResidualConvBlock2D(base_ch * 4, base_ch * 2)
            self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
            self.dec1 = ResidualConvBlock2D(base_ch * 2, base_ch)
            self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.bottleneck(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)


    class DiceBCELoss(nn.Module):
        """结合 Dice Loss 与 BCEWithLogitsLoss，缓解肺结节极小目标类别不平衡。"""

        def __init__(self, dice_weight: float = 0.6, bce_weight: float = 0.4) -> None:
            super().__init__()
            self.dice_weight = dice_weight
            self.bce_weight = bce_weight
            self.bce = nn.BCEWithLogitsLoss()

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            probs = torch.sigmoid(logits)
            smooth = 1e-5
            inter = (probs * targets).sum(dim=(1, 2, 3))
            union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
            dice_loss = 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()
            return self.dice_weight * dice_loss + self.bce_weight * self.bce(logits, targets)


    class SliceClassifier2D(nn.Module):
        """面向 Kaggle Lung_CT_Class_Dataset 的 2D 切片分类器（支持 DenseNet-121）。"""

        def __init__(self, backbone: str = "densenet121", num_classes: int = 2, pretrained: bool = False) -> None:
            super().__init__()
            if backbone == "densenet121":
                weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
                net = tv_models.densenet121(weights=weights)
                in_features = net.classifier.in_features
                net.classifier = nn.Sequential(
                    nn.Dropout(p=0.3),
                    nn.Linear(in_features, num_classes),
                )
                self.model = net
            else:
                weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
                net = tv_models.resnet50(weights=weights)
                in_features = net.fc.in_features
                net.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
                self.model = net

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            return self.model(x)


def baseline_nodule_segment_2d(
    slice_norm: np.ndarray,
    lung_mask: np.ndarray,
    intensity_threshold: float = 0.56,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """无 PyTorch 环境下的轻量级肺实质内结节分割与定位基准（供轻量验证）。"""
    inside_lung = slice_norm * lung_mask
    blur = cv2.GaussianBlur(inside_lung.astype(np.float32), (5, 5), 0)
    cand = (blur >= intensity_threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, kernel)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel)

    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
    best_mask = np.zeros_like(cand)
    best_bbox = {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0, "area": 0.0, "score": 0.0}

    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if 12 <= area <= 2500:
            region_score = float(np.mean(inside_lung[labels_im == lbl]))
            if region_score > best_bbox["score"]:
                best_mask = (labels_im == lbl).astype(np.uint8)
                best_bbox = {
                    "x": float(stats[lbl, cv2.CC_STAT_LEFT]),
                    "y": float(stats[lbl, cv2.CC_STAT_TOP]),
                    "w": float(stats[lbl, cv2.CC_STAT_WIDTH]),
                    "h": float(stats[lbl, cv2.CC_STAT_HEIGHT]),
                    "area": area,
                    "score": region_score,
                }
    return best_mask, best_bbox
