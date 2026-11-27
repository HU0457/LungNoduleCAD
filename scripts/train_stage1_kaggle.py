"""在公开 Kaggle Lung Nodule Dataset（30,572 个 PNG 文件）上执行阶段一（CADe）完整审计与 PyTorch 训练。

包含三大实验（seed = 42）：
1. 全量目录与分辨率审计 + 2,000 张切片 64-bit pHash 防患者级数据泄漏聚类统计；
2. 阶段一 A（2D 结节切片分类 Healthy vs. Lung_Nodule）：对比“随机切片划分”与“pHash 防泄漏簇划分”的泛化指标；
3. 阶段一 B（2D 结节分割 ResUNet2D，Dice+BCE 联合损失）：在配对 Images/Annotations 上训练并在独立测试集（N=120）评测 Mean Dice / IoU，生成胸部 CT 结节分割可视化。
"""
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT_DIR, "data", "kaggle_lung_nodule")
DEFAULT_ZIP_PATH = os.path.join(ROOT_DIR, "data", "Lung_Nodule_Dataset.zip")
TMP_EXTRACT = os.path.join(ROOT_DIR, "data", "kaggle_extracted")

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils.seed import set_global_seed
from src.data.audit_kaggle import compute_phash, cluster_by_phash, group_stratified_split
from src.models.stage1_cade import ResUNet2D, DiceBCELoss
from src.models.stage2_cadx import sigmoid
from src.eval.clinical_metrics import (
    MD3,
    setup_md3_chinese_style,
    compute_binary_metrics,
    compute_dice_iou,
)


def ensure_extracted(data_dir: str = DEFAULT_DATA_DIR, zip_path: str = DEFAULT_ZIP_PATH) -> Tuple[str, str, str, str]:
    base = data_dir if os.path.isdir(data_dir) else os.path.join(TMP_EXTRACT, "Lung Nodule Dataset")
    cls_h = os.path.join(base, "Lung_CT_Class_Dataset", "Lung_CT_Class_Dataset", "Healthy")
    cls_n = os.path.join(base, "Lung_CT_Class_Dataset", "Lung_CT_Class_Dataset", "Lung_Nodule")
    seg_i = os.path.join(base, "Lung_Nodule_Dataset", "Lung_Nodule_Dataset", "Images")
    seg_a = os.path.join(base, "Lung_Nodule_Dataset", "Lung_Nodule_Dataset", "Annotations")

    if not (os.path.isdir(cls_h) and len(os.listdir(cls_h)) > 1000):
        print("Extracting 14-volume Kaggle archive to /tmp/kaggle_extracted ...", flush=True)
        os.makedirs(TMP_EXTRACT, exist_ok=True)
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"未找到 Kaggle 数据集目录或压缩包：{base} / {zip_path}，请先下载并解压至 data/kaggle_lung_nodule")
        subprocess.run(["7z", "x", "-y", f"-o{TMP_EXTRACT}", zip_path], check=True, stdout=subprocess.DEVNULL)
    print(
        f"Verified real Kaggle files: Healthy={len(os.listdir(cls_h))}, "
        f"Lung_Nodule={len(os.listdir(cls_n))}, SegImages={len(os.listdir(seg_i))}, SegMasks={len(os.listdir(seg_a))}",
        flush=True,
    )
    return cls_h, cls_n, seg_i, seg_a


class CompactSliceCNN(nn.Module):
    """面向128×128 Kaggle CT 切片的轻量残差分类网络（适合 CPU 高效实测）。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).flatten(1)).squeeze(-1)


def train_cls_model(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    epochs: int = 10,
) -> Tuple[nn.Module, Dict[str, float]]:
    set_global_seed(42)
    model = CompactSliceCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    va_t = torch.from_numpy(X_va)
    te_t = torch.from_numpy(X_te)

    best_auc = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_probs = sigmoid(model(va_t).numpy())
        m_va = compute_binary_metrics(y_va.astype(np.int32), va_probs, threshold=0.5)
        if m_va["roc_auc"] > best_auc:
            best_auc = m_va["roc_auc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_probs = sigmoid(model(te_t).numpy())
    metrics = compute_binary_metrics(y_te.astype(np.int32), te_probs, threshold=0.5)
    return model, metrics


def run_stage1_classification_and_audit(cls_h: str, cls_n: str, fig_dir: str) -> Tuple[dict, nn.Module]:
    print("=== Stage 1A: Real Kaggle Audit + pHash Anti-Leakage + Classification ===", flush=True)
    rng = np.random.default_rng(42)
    h_files = sorted(os.listdir(cls_h))
    n_files = sorted(os.listdir(cls_n))

    # 分层抽样 2,000 张切片（1,000 Healthy + 1,000 Lung_Nodule）
    n_per_cls = 1000
    h_sel = rng.choice(h_files, size=n_per_cls, replace=False)
    n_sel = rng.choice(n_files, size=n_per_cls, replace=False)

    imgs_128, hashes, labels, resolutions = [], [], [], set()
    for folder, flist, lbl in [(cls_h, h_sel, 0), (cls_n, n_sel, 1)]:
        for f in flist:
            im = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            resolutions.add(f"{im.shape[1]}x{im.shape[0]}")
            hashes.append(compute_phash(im, hash_size=8))
            im_r = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            imgs_128.append(im_r[None, ...])
            labels.append(lbl)

    X = np.stack(imgs_128, axis=0)            # (N, 1, 128, 128)
    y = np.array(labels, dtype=np.float32)
    H = np.vstack(hashes)

    # pHash 防泄漏聚类（阈值 Hamming <= 8）
    ham_thresh = 8
    cids, dist_mat = cluster_by_phash(H, hamming_threshold=ham_thresh)
    exact_dups = int(np.sum(np.triu(dist_mat == 0, k=1)))
    near_dups = int(np.sum(np.triu((dist_mat > 0) & (dist_mat <= ham_thresh), k=1)))
    n_clusters = int(len(np.unique(cids)))

    # 统计同簇 vs 跨簇汉明距离分布（抽样以加速绘图）
    iu = np.triu_indices(len(cids), k=1)
    same_c = cids[iu[0]] == cids[iu[1]]
    intra_d = dist_mat[iu][same_c]
    inter_d = dist_mat[iu][~same_c]
    if len(inter_d) > 50000:
        inter_d = rng.choice(inter_d, size=50000, replace=False)

    # 绘制Kaggle pHash 汉明距离分布图（替换 fig5）
    setup_md3_chinese_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.7), dpi=300)
    bins = np.arange(0, 44, 2)
    if len(intra_d) > 0:
        ax.hist(intra_d, bins=bins, alpha=0.78, color=MD3["primary"], label=f"同近似患者簇切片对 (均值 {np.mean(intra_d):.2f})", density=True)
    ax.hist(inter_d, bins=bins, alpha=0.68, color=MD3["warning"], label=f"跨簇不同切片对 (均值 {np.mean(inter_d):.2f})", density=True)
    ax.axvline(ham_thresh, color=MD3["error"], lw=2.4, ls="--", label=f"防泄漏聚类阈值 (Hamming ≤ {ham_thresh})")
    ax.set_xlabel("64-bit 感知哈希（pHash）汉明距离")
    ax.set_ylabel("概率密度")
    ax.set_title(f"Kaggle 肺结节数据集（N={len(y)} 抽样审计）pHash 防泄漏聚类分析", pad=12)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_anti_leakage_audit.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 协议 1：随机切片划分 (70/15/15)
    idx_all = np.arange(len(y))
    rng.shuffle(idx_all)
    n1, n2 = int(0.70 * len(y)), int(0.85 * len(y))
    tr_r, va_r, te_r = idx_all[:n1], idx_all[n1:n2], idx_all[n2:]
    print(f"Training Stage 1A (Random Split): train={len(tr_r)}, val={len(va_r)}, test={len(te_r)}", flush=True)
    _, metrics_rand = train_cls_model(X[tr_r], y[tr_r], X[va_r], y[va_r], X[te_r], y[te_r], epochs=10)

    # 协议 2：pHash 防泄漏簇划分 (70/15/15)
    splits_g = group_stratified_split(cids, y.astype(np.int32), train_ratio=0.70, val_ratio=0.15, seed=42)
    tr_g = np.where(splits_g == "train")[0]
    va_g = np.where(splits_g == "val")[0]
    te_g = np.where(splits_g == "test")[0]
    print(f"Training Stage 1A (pHash Anti-Leakage Split): train={len(tr_g)}, val={len(va_g)}, test={len(te_g)}", flush=True)
    model_cls, metrics_anti = train_cls_model(X[tr_g], y[tr_g], X[va_g], y[va_g], X[te_g], y[te_g], epochs=10)

    # 绘制Kaggle 阶段一分类性能对比图（更新 fig2：本系统随机划分 vs 防泄漏划分 vs Ulu 2026）
    setup_md3_chinese_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    m_names = ["准确率\n(Accuracy)", "平衡准确率\n(Bal. Acc)", "F1 分数\n(F1-Score)"]
    x = np.arange(len(m_names))
    w = 0.24
    v_rand = [metrics_rand["accuracy"], metrics_rand["balanced_accuracy"], metrics_rand["f1_score"]]
    v_anti = [metrics_anti["accuracy"], metrics_anti["balanced_accuracy"], metrics_anti["f1_score"]]
    v_ulu = [0.894, 0.895, 0.894]

    b1 = ax1.bar(x - w, v_rand, w, label="本系统（随机切片划分）", color=MD3["primary"], zorder=3)
    b2 = ax1.bar(x, v_anti, w, label="本系统（pHash 防泄漏划分）", color=MD3["tertiary"], zorder=3)
    b3 = ax1.bar(x + w, v_ulu, w, label="文献基准 DenseNet-121 (Ulu, 2026)", color=MD3["secondary"], alpha=0.82, zorder=3)
    ax1.set_ylim(0.55, 1.04)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names, fontsize=11.5)
    ax1.set_ylabel("实测得分")
    ax1.set_title("Kaggle 2D 分类性能对比", fontsize=13.5, pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=10)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    err_lbls = ["随机划分\n假阴性率 FNR (↓)", "防泄漏划分\n假阴性率 FNR (↓)", "随机划分\n假阳性率 FPR (↓)", "防泄漏划分\n假阳性率 FPR (↓)"]
    err_vals = [metrics_rand["fnr"], metrics_anti["fnr"], metrics_rand["fpr"], metrics_anti["fpr"]]
    err_cols = [MD3["primary"], MD3["tertiary"], MD3["warning"], MD3["error"]]
    yp = np.arange(len(err_lbls))
    bars2 = ax2.barh(yp, err_vals, height=0.52, color=err_cols, zorder=3)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(err_lbls, fontsize=11)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(0.35, max(err_vals) + 0.09))
    ax2.set_xlabel("实测临床误差率")
    ax2.set_title("随机划分 vs. 防泄漏划分误差画像", fontsize=13.5, pad=12)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v in zip(bars2, err_vals):
        ax2.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=11, fontweight="bold")

    fig.suptitle("Kaggle Lung Nodule Dataset 阶段一（2D 分类）实测与文献对比", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_kaggle_benchmark_error_profile.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_dataset_files": {"Healthy": len(h_files), "Lung_Nodule": len(n_files), "total_cls_slices": len(h_files) + len(n_files)},
        "audit_sample_size": int(len(y)),
        "resolutions_detected": sorted(resolutions),
        "exact_duplicate_pairs_in_sample": exact_dups,
        "near_duplicate_pairs_hamming_le_8": near_dups,
        "approx_patient_clusters": n_clusters,
        "mean_intra_cluster_hamming": round(float(np.mean(intra_d)), 2) if len(intra_d) > 0 else 0.0,
        "mean_inter_cluster_hamming": round(float(np.mean(inter_d)), 2),
        "random_split_metrics": metrics_rand,
        "anti_leakage_split_metrics": metrics_anti,
        "anti_leakage_split_counts": {"train": int(len(tr_g)), "val": int(len(va_g)), "test": int(len(te_g))},
    }
    return summary, model_cls


def run_stage1_segmentation(seg_i: str, seg_a: str, fig_dir: str) -> Tuple[dict, nn.Module]:
    print("=== Stage 1B: Real Kaggle Segmentation (ResUNet2D on Images/Annotations) ===", flush=True)
    rng = np.random.default_rng(42)
    all_imgs = sorted(set(os.listdir(seg_i)) & set(os.listdir(seg_a)))
    # 抽样 600 对配对 CT 与人工结节掩码（过滤掉空白掩码以确保有效结节分割训练）
    rng.shuffle(all_imgs)
    imgs_list, masks_list, fg_ratios = [], [], []
    for f in all_imgs:
        if len(imgs_list) >= 600:
            break
        im = cv2.imread(os.path.join(seg_i, f), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(os.path.join(seg_a, f), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        mk_bin = (mk > 127).astype(np.float32)
        if mk_bin.sum() < 10:
            continue
        im_r = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mk_r = (cv2.resize(mk_bin, (128, 128), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
        if mk_r.sum() < 4:
            continue
        imgs_list.append(im_r[None, ...])
        masks_list.append(mk_r[None, ...])
        fg_ratios.append(float(mk_r.mean()))

    X = np.stack(imgs_list, axis=0)
    M = np.stack(masks_list, axis=0)
    n_tot = len(X)
    n_tr, n_va = int(0.70 * n_tot), int(0.80 * n_tot)
    X_tr, M_tr = X[:n_tr], M[:n_tr]
    X_va, M_va = X[n_tr:n_va], M[n_tr:n_va]
    X_te, M_te = X[n_va:], M[n_va:]

    print(f"Training ResUNet2D (base_ch=16): train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}", flush=True)
    set_global_seed(42)
    net = ResUNet2D(in_channels=1, base_ch=16)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit = DiceBCELoss(dice_weight=0.65, bce_weight=0.35)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(M_tr)), batch_size=32, shuffle=True)
    va_x = torch.from_numpy(X_va)

    best_dice = -1.0
    best_state = None
    for ep in range(12):
        net.train()
        for xb, mb in tr_loader:
            opt.zero_grad()
            loss = crit(net(xb), mb)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = (torch.sigmoid(net(va_x)).numpy() > 0.5).astype(np.uint8)
        dices = [compute_dice_iou(vp[i, 0], M_va[i, 0])[0] for i in range(len(X_va))]
        md = float(np.mean(dices))
        if md > best_dice:
            best_dice = md
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        te_probs = torch.sigmoid(net(torch.from_numpy(X_te))).numpy()
    te_preds = (te_probs > 0.5).astype(np.uint8)

    dice_all, iou_all = [], []
    for i in range(len(X_te)):
        d, iou = compute_dice_iou(te_preds[i, 0], M_te[i, 0])
        dice_all.append(d)
        iou_all.append(iou)

    # 挑选 3 例独立测试集代表性高/中分割结果绘制Kaggle 分割可视化图（fig6）
    order = np.argsort(dice_all)[::-1]
    picks = [int(order[0]), int(order[len(order) // 5]), int(order[len(order) // 2])]

    setup_md3_chinese_style()
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.6), dpi=300)
    for row, idx in enumerate(picks):
        img2d = X_te[idx, 0]
        gt2d = M_te[idx, 0]
        pr2d = te_preds[idx, 0]
        d_val = dice_all[idx]

        axes[row, 0].imshow(img2d, cmap="gray")
        axes[row, 0].set_title(f"测试样本 #{idx + 1}：胸部 CT 切片" if row == 0 else f"测试样本 #{idx + 1}：原始 CT", fontsize=12)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(img2d, cmap="gray")
        axes[row, 1].contour(gt2d, levels=[0.5], colors=["#00E676"], linewidths=2.0)
        axes[row, 1].set_title("人工标注结节真值轮廓 (GT)" if row == 0 else "人工标注真值 (GT)", fontsize=12)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(img2d, cmap="gray")
        axes[row, 2].contour(gt2d, levels=[0.5], colors=["#00E676"], linewidths=1.5)
        masked_p = np.ma.masked_where(pr2d == 0, pr2d)
        axes[row, 2].imshow(masked_p, cmap="autumn", alpha=0.55)
        axes[row, 2].set_title(f"ResUNet2D 预测掩码 (Dice={d_val:.3f})", fontsize=12)
        axes[row, 2].axis("off")

    fig.suptitle(f"Kaggle Lung_Nodule_Dataset 独立测试集（N={len(X_te)}）ResUNet2D 结节分割实测", fontsize=14.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig6_real_kaggle_segmentation.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    seg_summary = {
        "total_paired_files_in_dataset": len(all_imgs),
        "used_nonempty_pairs": n_tot,
        "split_counts": {"train": len(X_tr), "val": len(X_va), "test": len(X_te)},
        "mean_nodule_area_ratio_pct": round(float(np.mean(fg_ratios) * 100), 3),
        "test_mean_dice": round(float(np.mean(dice_all)), 4),
        "test_median_dice": round(float(np.median(dice_all)), 4),
        "test_mean_iou": round(float(np.mean(iou_all)), 4),
    }
    return seg_summary, net


def main() -> None:
    t0 = time.time()
    set_global_seed(42, deterministic=True)
    torch.set_num_threads(2)

    cls_h, cls_n, seg_i, seg_a = ensure_extracted()
    out_dir = os.path.join(ROOT_DIR, "outputs")
    fig_dir = os.path.join(out_dir, "figures")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    cls_summary, model_cls = run_stage1_classification_and_audit(cls_h, cls_n, fig_dir)
    seg_summary, model_seg = run_stage1_segmentation(seg_i, seg_a, fig_dir)

    torch.save(model_cls.state_dict(), os.path.join(ckpt_dir, "stage1_cls2d_kaggle.pt"))
    torch.save(model_seg.state_dict(), os.path.join(ckpt_dir, "stage1_resunet2d_kaggle.pt"))

    full_res = {
        "dataset": "Kaggle ucimachinelearning/lung-nodule-dataset",
        "elapsed_seconds": round(time.time() - t0, 1),
        "stage1a_classification_and_audit": cls_summary,
        "stage1b_segmentation": seg_summary,
    }
    res_path = os.path.join(out_dir, "stage1_kaggle_metrics.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(full_res, f, ensure_ascii=False, indent=2)

    print("=== REAL KAGGLE STAGE 1 COMPLETE ===", flush=True)
    print(json.dumps(full_res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
