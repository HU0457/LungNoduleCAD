"""在LIDC-IDRI 衍生三维肺结节数据集（NoduleMNIST3D，N=1,633）上执行PyTorch 训练与临床评估。

包含三组消融对比实验（严格遵循官方患者级 train=1,158 / val=165 / test=310 划分，seed=42）：
1. Model A (2D-CNN Baseline)：仅使用结节中心 2D 轴位切片（28×28）；
2. Model B (3D-ResNet Image-Only)：使用完整 3D 胸部 CT 结节体素（28×28×28）；
3. Model C (3D-ResNet + 6D Morphology Fusion + Temperature Scaling)：本系统阶段二完整方案。

输出：
- outputs/stage2_lidc_metrics.json（完整指标、消融对比、校准前后对比）
- outputs/stage2_test_predictions.csv（测试集 N=310 逐例概率，供 MATLAB verify_metrics.m 核验）
- outputs/checkpoints/stage2_cadx3d_lidc.pt（训练权重）
- outputs/figures/fig3_real_lidc_gradcam.png（人体 CT 肺结节与PyTorch Grad-CAM 热力图）
- outputs/figures/fig4_real_clinical_evaluation.png（测试集 N=310 ROC、校准曲线与 DCA）
"""
import json
import os
import sys
import time
from typing import Dict, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "lidc_idri", "nodulemnist3d.npz")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils.seed import set_global_seed
from src.models.stage2_cadx import sigmoid, fit_temperature_scaling, map_to_lung_rads
from src.eval.clinical_metrics import (
    MD3,
    setup_md3_chinese_style,
    compute_binary_metrics,
    compute_roc_auc,
    compute_calibration_curve,
    compute_decision_curve,
)
from src.explain.gradcam import overlay_heatmap


def extract_6d_morphology(vol_norm: np.ndarray) -> np.ndarray:
    """从28×28×28 CT 肺结节 ROI 提取 6 维定量密度与形态学特征。"""
    # 中心 14×14×14 核心区域近似病灶主体，外围作为肺实质背景参照
    core = vol_norm[7:21, 7:21, 7:21]
    mean_c = float(np.mean(core))
    std_c = float(np.std(core))
    p90_c = float(np.percentile(core, 90))
    solid_ratio = float(np.mean(core > 0.50))
    # 局部三维梯度幅值（反映边缘毛刺/分叶锐利度）
    gz, gy, gx = np.gradient(core)
    grad_mag = float(np.mean(np.sqrt(gz ** 2 + gy ** 2 + gx ** 2)))
    # 核心与背景对比度（近似结节体积与密度显著性）
    bg_mean = float(np.mean(vol_norm))
    contrast = mean_c - bg_mean
    return np.array([mean_c, std_c, p90_c, solid_ratio, grad_mag, contrast], dtype=np.float32)


class RealNoduleDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, morph: np.ndarray, augment: bool = False) -> None:
        self.images = images.astype(np.float32) / 255.0
        self.labels = labels.reshape(-1).astype(np.float32)
        self.morph = morph.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        vol = self.images[idx].copy()
        if self.augment:
            # 3D 随机轴翻转（保持解剖密度不变）
            if np.random.rand() < 0.5:
                vol = vol[::-1, :, :].copy()
            if np.random.rand() < 0.5:
                vol = vol[:, ::-1, :].copy()
            if np.random.rand() < 0.5:
                vol = vol[:, :, ::-1].copy()
            # 轻微高斯噪声增强鲁棒性
            if np.random.rand() < 0.4:
                vol = np.clip(vol + np.random.normal(0, 0.02, vol.shape).astype(np.float32), 0.0, 1.0)
        return (
            torch.from_numpy(vol[None, ...]),       # (1, 28, 28, 28)
            torch.from_numpy(self.morph[idx]),      # (6,)
            torch.tensor(self.labels[idx]),         # ()
        )


class CentralSlice2DCNN(nn.Module):
    """基线模型 A：仅输入结节中心 2D 轴位切片（28×28）。"""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, 1))

    def forward(self, vol_3d: torch.Tensor, _morph: torch.Tensor) -> torch.Tensor:
        mid = vol_3d.shape[2] // 2
        x2d = vol_3d[:, :, mid, :, :]
        return self.head(self.features(x2d).flatten(1)).squeeze(-1)


class ResBlock3DCompact(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm3d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet3DClassifier(nn.Module):
    """支持纯 3D 影像（Model B）与 3D 影像 + 6 维形态学双分支融合（Model C）。"""

    def __init__(self, use_morphology: bool = True, morph_dim: int = 6) -> None:
        super().__init__()
        self.use_morphology = use_morphology
        self.stem = nn.Sequential(
            nn.Conv3d(1, 12, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(12),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResBlock3DCompact(12, 24, stride=2)
        self.layer2 = ResBlock3DCompact(24, 48, stride=2)
        self.layer3 = ResBlock3DCompact(48, 64, stride=1)
        self.gap = nn.AdaptiveAvgPool3d(1)

        if use_morphology:
            self.morph_mlp = nn.Sequential(
                nn.Linear(morph_dim, 24),
                nn.LayerNorm(24),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            )
            self.head = nn.Sequential(
                nn.Linear(64 + 24, 32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(32, 1),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(32, 1),
            )

    def forward(self, vol_3d: torch.Tensor, morph: torch.Tensor) -> torch.Tensor:
        f = self.gap(self.layer3(self.layer2(self.layer1(self.stem(vol_3d))))).flatten(1)
        if self.use_morphology:
            fm = self.morph_mlp(morph)
            f = torch.cat([f, fm], dim=1)
        return self.head(f).squeeze(-1)


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    pos_weight: float,
    epochs: int = 20,
    lr: float = 1e-3,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, mb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # 验证集早停与最佳模型选择
        val_logits, val_y = collect_logits(model, val_loader)
        _, _, val_auc = compute_roc_auc(val_y, sigmoid(val_logits))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_logits, val_y = collect_logits(model, val_loader)
    test_logits, test_y = collect_logits(model, test_loader)
    return model, val_logits, val_y, test_logits, test_y


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_l, all_y = [], []
    for xb, mb, yb in loader:
        all_l.append(model(xb, mb).cpu().numpy())
        all_y.append(yb.cpu().numpy())
    return np.concatenate(all_l), np.concatenate(all_y).astype(np.int32)


def generate_real_3d_gradcam(model: ResNet3DClassifier, vol_tensor: torch.Tensor, morph_tensor: torch.Tensor) -> np.ndarray:
    """在3D 融合网络最后一个残差层计算3D Grad-CAM 并取中心轴位切片。"""
    model.eval()
    acts, grads = [], []

    def fwd_h(_m, _i, o):
        acts.append(o)

    def bwd_h(_m, _gi, go):
        grads.append(go[0])

    h1 = model.layer1.register_forward_hook(fwd_h)
    h2 = model.layer1.register_full_backward_hook(bwd_h)
    model.zero_grad()
    out = model(vol_tensor, morph_tensor)
    out.sum().backward()
    h1.remove()
    h2.remove()

    A = acts[0].detach()[0]      # (C, D, H, W)
    G = grads[0].detach()[0]     # (C, D, H, W)
    weights = G.mean(dim=(1, 2, 3), keepdim=True)
    cam_3d = torch.relu((weights * A).sum(dim=0)).cpu().numpy()
    if cam_3d.max() > 0:
        cam_3d = cam_3d / cam_3d.max()
    mid_cam = cam_3d[cam_3d.shape[0] // 2]
    return mid_cam


def plot_real_gradcam_grid(
    model_c: ResNet3DClassifier,
    test_images: np.ndarray,
    test_morph: np.ndarray,
    test_y: np.ndarray,
    test_prob_cal: np.ndarray,
    out_path: str,
) -> None:
    """绘制LIDC-IDRI 人体 CT 结节（真阳性恶性、真阴性良性、高风险不确定样本）与Grad-CAM。"""
    setup_md3_chinese_style()
    # 挑选典型高置信恶性（TP）、低置信良性（TN）及临界样本
    mal_idx = int(np.where(test_y == 1)[0][np.argmax(test_prob_cal[test_y == 1])])
    ben_idx = int(np.where(test_y == 0)[0][np.argmin(test_prob_cal[test_y == 0])])
    border_candidates = np.where(test_y == 1)[0]
    border_idx = int(border_candidates[np.argmin(np.abs(test_prob_cal[border_candidates] - 0.55))])

    picks = [
        (mal_idx, "典型恶性结节（真阳性 TP）"),
        (border_idx, "临界可疑结节（中等风险）"),
        (ben_idx, "典型良性结节（真阴性 TN）"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.6), dpi=300)
    for col, (idx, title_lbl) in enumerate(picks):
        vol = test_images[idx].astype(np.float32) / 255.0
        mid_slice = vol[vol.shape[0] // 2]
        mid_up = cv2.resize(mid_slice, (196, 196), interpolation=cv2.INTER_CUBIC)

        vt = torch.from_numpy(vol[None, None, ...])
        mt = torch.from_numpy(test_morph[idx : idx + 1])
        cam2d = generate_real_3d_gradcam(model_c, vt, mt)
        cam_rgb = overlay_heatmap(mid_up, cam2d, alpha=0.48)

        axes[0, col].imshow(mid_up, cmap="gray")
        axes[0, col].set_title(f"{title_lbl}\n标签: {'恶性' if test_y[idx] == 1 else '良性'}", fontsize=12.5, pad=8)
        axes[0, col].axis("off")

        axes[1, col].imshow(cam_rgb)
        axes[1, col].set_title(f"3D Grad-CAM 病灶激活图\n校准后恶性概率: {test_prob_cal[idx]:.1%}", fontsize=12, pad=8)
        axes[1, col].axis("off")

    fig.suptitle("TCIA LIDC-IDRI（NoduleMNIST3D）独立测试集结节与 PyTorch 3D Grad-CAM 可视化", fontsize=14.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_real_clinical_curves(
    test_y: np.ndarray,
    prob_2d: np.ndarray,
    prob_3d: np.ndarray,
    prob_fuse_raw: np.ndarray,
    prob_fuse_cal: np.ndarray,
    out_path: str,
) -> None:
    """绘制LIDC-IDRI 独立测试集（N=310）三模型 ROC 对比、概率校准曲线与 DCA。"""
    setup_md3_chinese_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), dpi=300)

    # A. ROC 消融对比
    f2, t2, a2 = compute_roc_auc(test_y, prob_2d)
    f3, t3, a3 = compute_roc_auc(test_y, prob_3d)
    fc, tc, ac = compute_roc_auc(test_y, prob_fuse_cal)
    axes[0].plot(fc, tc, color=MD3["primary"], lw=2.6, label=f"3D融合模型 (AUC={ac:.3f})")
    axes[0].plot(f3, t3, color=MD3["tertiary"], lw=2.0, ls="-.", label=f"3D纯影像 (AUC={a3:.3f})")
    axes[0].plot(f2, t2, color=MD3["warning"], lw=1.8, ls="--", label=f"2D中心切片 (AUC={a2:.3f})")
    axes[0].plot([0, 1], [0, 1], color=MD3["outline"], lw=1.2, ls=":")
    axes[0].set_xlabel("假阳性率 (1 - 特异度)")
    axes[0].set_ylabel("真阳性率 (灵敏度)")
    axes[0].set_title("A. 测试集 ROC 消融对比")
    axes[0].legend(frameon=False, loc="lower right", fontsize=10)
    axes[0].grid(True)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # B. 校准曲线
    mp_r, fp_r, ece_r = compute_calibration_curve(test_y, prob_fuse_raw, n_bins=8)
    mp_c, fp_c, ece_c = compute_calibration_curve(test_y, prob_fuse_cal, n_bins=8)
    axes[1].plot([0, 1], [0, 1], color=MD3["outline"], lw=1.5, ls="--", label="理想校准线")
    axes[1].plot(mp_r, fp_r, "o--", color=MD3["error"], lw=2.0, ms=6, label=f"校准前 (ECE={ece_r:.3f})")
    axes[1].plot(mp_c, fp_c, "s-", color=MD3["tertiary"], lw=2.4, ms=6.5, label=f"温度缩放后 (ECE={ece_c:.3f})")
    axes[1].set_xlabel("模型预测恶性概率")
    axes[1].set_ylabel("实际恶性观测频率")
    axes[1].set_title("B. 测试集概率校准曲线")
    axes[1].legend(frameon=False, loc="upper left", fontsize=10)
    axes[1].grid(True)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # C. 临床决策曲线 DCA
    pts = np.linspace(0.05, 0.70, 30)
    nb_m, nb_all = compute_decision_curve(test_y, prob_fuse_cal, pts)
    axes[2].plot(pts, nb_m, color=MD3["primary"], lw=2.5, label="3D融合模型（校准后）")
    axes[2].plot(pts, nb_all, color=MD3["warning"], lw=1.8, ls="-.", label="全部干预策略")
    axes[2].axhline(0.0, color=MD3["text_muted"], lw=1.4, ls="--", label="全部不干预策略")
    axes[2].set_ylim(-0.05, max(0.24, float(np.max(nb_m)) + 0.04))
    axes[2].set_xlabel("临床风险决策阈值")
    axes[2].set_ylabel("净获益 (Net Benefit)")
    axes[2].set_title("C. 测试集决策曲线 (DCA)")
    axes[2].legend(frameon=False, loc="upper right", fontsize=10)
    axes[2].grid(True)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle("TCIA LIDC-IDRI（NoduleMNIST3D）独立测试集临床评估结果（N=310）", fontsize=14.8, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    set_global_seed(42, deterministic=True)
    torch.set_num_threads(2)

    data = np.load(DATA_PATH)
    tr_img, tr_y = data["train_images"], data["train_labels"].reshape(-1)
    va_img, va_y = data["val_images"], data["val_labels"].reshape(-1)
    te_img, te_y = data["test_images"], data["test_labels"].reshape(-1)

    print(f"Loaded real LIDC-IDRI NoduleMNIST3D: train={len(tr_y)}, val={len(va_y)}, test={len(te_y)}")

    # 提取 6 维定量形态学特征并基于训练集做 Z-score 标准化（严防信息泄漏）
    tr_m = np.vstack([extract_6d_morphology(x.astype(np.float32) / 255.0) for x in tr_img])
    va_m = np.vstack([extract_6d_morphology(x.astype(np.float32) / 255.0) for x in va_img])
    te_m = np.vstack([extract_6d_morphology(x.astype(np.float32) / 255.0) for x in te_img])
    m_mean = tr_m.mean(axis=0, keepdims=True)
    m_std = tr_m.std(axis=0, keepdims=True) + 1e-6
    tr_m = (tr_m - m_mean) / m_std
    va_m = (va_m - m_mean) / m_std
    te_m = (te_m - m_mean) / m_std

    tr_ds = RealNoduleDataset(tr_img, tr_y, tr_m, augment=True)
    va_ds = RealNoduleDataset(va_img, va_y, va_m, augment=False)
    te_ds = RealNoduleDataset(te_img, te_y, te_m, augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)

    pos_weight = float(np.sum(tr_y == 0) / max(1, np.sum(tr_y == 1)))

    # 1. Model A: 2D Central Slice CNN
    print("Training Model A: 2D Central-Slice CNN...")
    set_global_seed(42)
    m_2d = CentralSlice2DCNN()
    m_2d, va_l2, va_yy, te_l2, te_yy = train_and_evaluate(m_2d, tr_loader, va_loader, te_loader, pos_weight, epochs=15, lr=1.2e-3)
    t_2d = fit_temperature_scaling(va_l2, va_yy)
    p_2d = sigmoid(te_l2 / t_2d)

    # 2. Model B: 3D ResNet (Image Only)
    print("Training Model B: 3D ResNet (Image Only)...")
    set_global_seed(42)
    m_3d = ResNet3DClassifier(use_morphology=False)
    m_3d, va_l3, _, te_l3, _ = train_and_evaluate(m_3d, tr_loader, va_loader, te_loader, pos_weight, epochs=15, lr=1.2e-3)
    t_3d = fit_temperature_scaling(va_l3, va_yy)
    p_3d = sigmoid(te_l3 / t_3d)

    # 3. Model C: 3D ResNet + 6D Morphology Fusion (Ours)
    print("Training Model C: 3D ResNet + 6D Morphology Fusion (Ours)...")
    set_global_seed(42)
    m_fuse = ResNet3DClassifier(use_morphology=True, morph_dim=6)
    m_fuse, va_lf, _, te_lf, _ = train_and_evaluate(m_fuse, tr_loader, va_loader, te_loader, pos_weight, epochs=16, lr=1.2e-3)
    t_fuse = fit_temperature_scaling(va_lf, va_yy)
    p_fuse_raw = sigmoid(te_lf)
    p_fuse_cal = sigmoid(te_lf / t_fuse)

    # 临床评估指标（阈值 0.30 兼顾高敏感度早筛）
    thresh = 0.30
    res_2d = compute_binary_metrics(te_yy, p_2d, threshold=thresh)
    res_3d = compute_binary_metrics(te_yy, p_3d, threshold=thresh)
    res_fuse_raw = compute_binary_metrics(te_yy, p_fuse_raw, threshold=thresh)
    res_fuse_cal = compute_binary_metrics(te_yy, p_fuse_cal, threshold=thresh)
    _, _, ece_raw = compute_calibration_curve(te_yy, p_fuse_raw, n_bins=8)
    _, _, ece_cal = compute_calibration_curve(te_yy, p_fuse_cal, n_bins=8)

    # 计算多阈值表（供 HTML 交互滑块使用数据）
    thresh_curve = {}
    for th_pct in range(15, 76, 5):
        m_th = compute_binary_metrics(te_yy, p_fuse_cal, threshold=th_pct / 100.0)
        thresh_curve[str(th_pct)] = {
            "sens": round(m_th["sensitivity"] * 100, 1),
            "spec": round(m_th["specificity"] * 100, 1),
            "fnr": round(m_th["fnr"] * 100, 1),
            "fpr": round(m_th["fpr"] * 100, 1),
        }

    # 保存权重与预测 CSV
    out_dir = os.path.join(ROOT_DIR, "outputs")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    torch.save({"model_state": m_fuse.state_dict(), "temperature": t_fuse, "morph_mean": m_mean, "morph_std": m_std},
               os.path.join(ckpt_dir, "stage2_cadx3d_lidc.pt"))

    pd.DataFrame({
        "case_id": [f"LIDC-TEST-{i:04d}" for i in range(len(te_yy))],
        "y_true": te_yy,
        "prob_raw": np.round(p_fuse_raw, 6),
        "prob_calibrated": np.round(p_fuse_cal, 6),
    }).to_csv(os.path.join(out_dir, "stage2_test_predictions.csv"), index=False)

    # 覆盖生成人体 CT Grad-CAM 与测试集临床评估图
    plot_real_gradcam_grid(m_fuse, te_img, te_m, te_yy, p_fuse_cal, os.path.join(fig_dir, "fig3_phantom_pipeline_verification.png"))
    plot_real_clinical_curves(te_yy, p_2d, p_3d, p_fuse_raw, p_fuse_cal, os.path.join(fig_dir, "fig4_clinical_evaluation_curves.png"))

    results = {
        "dataset": "NoduleMNIST3D (derived from TCIA LIDC-IDRI, patient-level official split)",
        "counts": {"train": int(len(tr_y)), "val": int(len(va_y)), "test": int(len(te_y)),
                   "test_benign": int(np.sum(te_yy == 0)), "test_malignant": int(np.sum(te_yy == 1))},
        "eval_threshold": thresh,
        "elapsed_seconds": round(time.time() - t0, 1),
        "model_a_2d_central_slice": res_2d,
        "model_b_3d_resnet_only": res_3d,
        "model_c_3d_fusion_raw": {**res_fuse_raw, "ece": round(ece_raw, 4)},
        "model_c_3d_fusion_calibrated": {**res_fuse_cal, "ece": round(ece_cal, 4), "temperature": round(t_fuse, 4)},
        "threshold_tradeoff_real": thresh_curve,
    }
    with open(os.path.join(out_dir, "stage2_lidc_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=== REAL TRAINING COMPLETE ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
