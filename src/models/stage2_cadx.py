"""阶段二（CADx）模型定义：3D ResNet + 形态学特征融合良恶性风险分层与温度缩放校准。

面向 TCIA LIDC-IDRI 3D 结节 ROI，将深度影像表征与 6 维临床形态学特征融合，
输出经温度缩放（Temperature Scaling）校准的恶性风险概率，并映射至 ACR Lung-RADS v2022 分级。
"""
from typing import Dict, Tuple
import numpy as np
from scipy.optimize import minimize

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class ResBlock3D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(out_ch)
            self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.shortcut = (
                nn.Sequential(
                    nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm3d(out_ch),
                )
                if stride != 1 or in_ch != out_ch
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + self.shortcut(x))


    class NoduleMalignancy3DFusionNet(nn.Module):
        """3D 残差卷积 + 临床形态学特征双分支融合良恶性分类网络。"""

        def __init__(self, morph_dim: int = 6) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv3d(1, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
            )
            self.layer1 = ResBlock3D(32, 64, stride=2)
            self.layer2 = ResBlock3D(64, 128, stride=2)
            self.layer3 = ResBlock3D(128, 256, stride=2)
            self.gap = nn.AdaptiveAvgPool3d(1)

            self.morph_mlp = nn.Sequential(
                nn.Linear(morph_dim, 32),
                nn.LayerNorm(32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            )
            self.classifier = nn.Sequential(
                nn.Linear(256 + 32, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(64, 1),
            )

        def forward(self, roi_3d: torch.Tensor, morph_feat: torch.Tensor) -> torch.Tensor:
            feat_img = self.gap(self.layer3(self.layer2(self.layer1(self.stem(roi_3d))))).flatten(1)
            feat_m = self.morph_mlp(morph_feat)
            fused = torch.cat([feat_img, feat_m], dim=1)
            return self.classifier(fused).squeeze(-1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """通过最小化验证集负对数似然（NLL）求解温度缩放参数 T > 0。"""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)

    def nll_loss(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = np.clip(sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))

    res = minimize(nll_loss, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(res.x[0]))


def map_to_lung_rads(prob: float, diameter_mm: float) -> Dict[str, str]:
    """将校准后恶性概率与结节直径映射为 ACR Lung-RADS v2022 临床管理建议。"""
    if prob < 0.15 and diameter_mm < 6.0:
        return {
            "category": "Lung-RADS 2 (良性表现/极低风险)",
            "recommendation": "建议继续年度低剂量胸部CT（LDCT）常规随访。",
        }
    elif prob < 0.35 or (6.0 <= diameter_mm < 8.0 and prob < 0.45):
        return {
            "category": "Lung-RADS 3 (可能良性/中低风险)",
            "recommendation": "建议 6 个月后复查低剂量胸部CT，评估体积倍增时间（VDT）。",
        }
    elif prob < 0.65:
        return {
            "category": "Lung-RADS 4A (可疑恶性/中高风险)",
            "recommendation": "建议 3 个月短周期薄层CT复查，必要时行 PET/CT 进一步评估。",
        }
    else:
        return {
            "category": "Lung-RADS 4B/4X (高度可疑恶性/高风险)",
            "recommendation": "建议胸外科/呼吸科多学科会诊（MDT），评估 PET/CT 或穿刺活检。",
        }
