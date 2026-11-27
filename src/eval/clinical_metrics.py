"""临床医学影像评估指标与 Material Design 3 风格中文高清图表生成模块。

包含纯 NumPy 实现的 ROC-AUC、灵敏度/特异度/FNR/FPR、Dice/IoU、Brier Score、
期望校准误差（ECE）、校准曲线与决策曲线分析（DCA），确保无外部依赖亦可复现。
"""
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager
import numpy as np


# Material Design 3 语义配色方案
MD3 = {
    "surface": "#F8FAFD",
    "surface_container": "#EEF2FA",
    "card": "#FFFFFF",
    "primary": "#0B57D0",
    "primary_container": "#D3E3FD",
    "secondary": "#00639B",
    "tertiary": "#146C2E",
    "tertiary_container": "#C4EED0",
    "error": "#B3261E",
    "error_container": "#F9DEDC",
    "warning": "#9A5B00",
    "warning_container": "#FEEFC3",
    "outline": "#C4C7C5",
    "text": "#1F1F1F",
    "text_muted": "#444746",
}


def setup_md3_chinese_style() -> None:
    """配置 Material Design 3 风格与大字号中文字体（优先注册 Noto Sans CJK）。"""
    noto_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    chosen = None
    for npth in noto_paths:
        if os.path.exists(npth):
            font_manager.fontManager.addfont(npth)
            if chosen is None:
                chosen = font_manager.FontProperties(fname=npth).get_name()
    if chosen is None:
        preferred_fonts = ["Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Microsoft YaHei", "PingFang SC"]
        available = {f.name for f in font_manager.fontManager.ttflist}
        chosen = next((f for f in preferred_fonts if f in available), "DejaVu Sans")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": MD3["card"],
            "axes.facecolor": MD3["surface"],
            "axes.edgecolor": MD3["outline"],
            "axes.labelcolor": MD3["text"],
            "axes.titlecolor": MD3["text"],
            "xtick.color": MD3["text_muted"],
            "ytick.color": MD3["text_muted"],
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11.5,
            "grid.color": "#DCE2EC",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
        }
    )


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """计算二分类临床指标：Accuracy, Sensitivity, Specificity, F1, FPR, FNR, Brier。"""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int32)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * sens / max(1e-9, prec + sens)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    brier = float(np.mean((y_prob - y_true) ** 2))
    auc = compute_roc_auc(y_true, y_prob)[2]

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(0.5 * (sens + spec), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "brier_score": round(brier, 4),
        "roc_auc": round(auc, 4),
    }


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """纯 NumPy 计算 ROC 曲线与梯形积分 AUC。"""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    pos = max(1, int(np.sum(y_true == 1)))
    neg = max(1, int(np.sum(y_true == 0)))
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / neg, [1.0]])
    auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def compute_calibration_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, float]:
    """计算分箱校准曲线与期望校准误差（ECE）。"""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos = [], []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            mp = float(np.mean(y_prob[mask]))
            fp = float(np.mean(y_true[mask]))
            mean_pred.append(mp)
            frac_pos.append(fp)
            ece += (np.sum(mask) / n) * abs(fp - mp)
    return np.array(mean_pred), np.array(frac_pos), float(ece)


def compute_decision_curve(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """计算临床决策曲线分析（DCA）的净获益（Net Benefit）与全干预基线。"""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    prevalence = np.mean(y_true)
    nb_model = []
    nb_all = []
    for pt in thresholds:
        pred = (y_prob >= pt).astype(np.int32)
        tp = np.sum((y_true == 1) & (pred == 1))
        fp = np.sum((y_true == 0) & (pred == 1))
        w = pt / (1.0 - pt)
        nb_model.append((tp / n) - (fp / n) * w)
        nb_all.append(prevalence - (1.0 - prevalence) * w)
    return np.array(nb_model), np.array(nb_all)


def compute_dice_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Tuple[float, float]:
    """计算结节分割掩码的 Dice 系数与交并比（IoU）。"""
    p = (pred_mask > 0).astype(np.float32)
    g = (gt_mask > 0).astype(np.float32)
    inter = float(np.sum(p * g))
    union = float(np.sum((p + g) > 0))
    dice = (2.0 * inter + 1e-6) / (float(np.sum(p) + np.sum(g)) + 1e-6)
    iou = (inter + 1e-6) / (union + 1e-6)
    return round(dice, 4), round(iou, 4)


def plot_fig1_system_architecture(out_path: str) -> None:
    """图1：两阶段解耦 + 双数据集协同系统总体架构图（Material Design 3 风格）。"""
    setup_md3_chinese_style()
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=300)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    fig.patch.set_facecolor(MD3["card"])

    ax.text(
        6.25, 6.42,
        "基于胸部CT的肺结节检测与良恶性分类系统：两阶段解耦 + 双数据集协同架构",
        ha="center", va="center", fontsize=16, fontweight="bold", color=MD3["text"],
    )
    ax.text(
        6.25, 6.06,
        "数据审计防泄漏 → 阶段一 2D 结节检出与分割（CADe） → 阶段二 3D 良恶性风险分层（CADx） → MD3 临床交互决策",
        ha="center", va="center", fontsize=11.5, color=MD3["text_muted"],
    )

    def draw_card(x, y, w, h, title, body_lines, fill, border, title_color):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=fill, edgecolor=border, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=title_color)
        for idx, line in enumerate(body_lines):
            ax.text(x + w / 2, y + h - 0.72 - idx * 0.34, line, ha="center", va="center",
                    fontsize=10.8, color=MD3["text"])

    draw_card(
        0.35, 3.35, 3.15, 2.25,
        "数据源 A：Kaggle 2D 切片集",
        [
            "Lung_CT_Class (20,432张切片)",
            "Healthy vs. Lung_Nodule",
            "Lung_Nodule 分割/定位标注",
            "pHash 聚类防患者级数据泄漏",
        ],
        MD3["primary_container"], MD3["primary"], MD3["primary"],
    )
    draw_card(
        0.35, 0.55, 3.15, 2.25,
        "数据源 B：TCIA LIDC-IDRI",
        [
            "1,018 例 3D 胸部 CT DICOM",
            "4 名放射科医师 1–5 级评分",
            "按 Patient ID 严格 5 折划分",
            "肺窗 HU [-1000, 400] 归一化",
        ],
        MD3["tertiary_container"], MD3["tertiary"], MD3["tertiary"],
    )

    draw_card(
        4.35, 3.35, 3.75, 2.25,
        "阶段一（CADe）：结节检出与分割",
        [
            "2D ResUNet 分割（Dice + BCE 损失）",
            "DenseNet-121 / Xception 切片分类",
            "输出：结节掩码、边界框与置信度",
            "目标：最大化敏感度，降低漏检率 FNR",
        ],
        MD3["surface_container"], MD3["primary"], MD3["primary"],
    )
    draw_card(
        4.35, 0.55, 3.75, 2.25,
        "阶段二（CADx）：3D 良恶性风险分层",
        [
            "3D ResNet 体积表征 + 6 维形态学融合",
            "直径 / 实性占比 / 毛刺边缘梯度特征",
            "温度缩放（Temperature Scaling）校准",
            "目标：输出可信恶性概率与校准评估",
        ],
        MD3["surface_container"], MD3["tertiary"], MD3["tertiary"],
    )

    draw_card(
        8.95, 3.35, 3.20, 2.25,
        "临床可解释性与量化评估",
        [
            "Grad-CAM 病灶激活热力图",
            "FROC / ROC-AUC 误差画像",
            "概率校准曲线与 Brier Score",
            "临床决策曲线分析（DCA）",
        ],
        MD3["warning_container"], MD3["warning"], MD3["warning"],
    )
    draw_card(
        8.95, 0.55, 3.20, 2.25,
        "MD3 双语临床辅助交互系统",
        [
            "Material Design 3 界面设计",
            "中 / 英双语一键实时切换",
            "CT 肺窗/纵隔窗交互与热力图",
            "ACR Lung-RADS v2022 建议",
        ],
        MD3["card"], MD3["secondary"], MD3["secondary"],
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=2.0, color=MD3["text_muted"])
    ax.annotate("", xy=(4.25, 4.48), xytext=(3.60, 4.48), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.25, 1.68), xytext=(3.60, 1.68), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.22, 2.92), xytext=(6.22, 3.25),
                arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=2.2, color=MD3["primary"]))
    ax.text(6.40, 3.08, "ROI 定位传递", fontsize=10.2, fontweight="bold", color=MD3["primary"], va="center")
    ax.annotate("", xy=(8.85, 4.48), xytext=(8.20, 4.48), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.85, 1.68), xytext=(8.20, 1.68), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.55, 2.92), xytext=(10.55, 3.25), arrowprops=arrow_kw)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_kaggle_literature_benchmark(out_path: str) -> None:
    """图2：Kaggle 数据集公开基准（Ulu, 2026）模型性能与临床误差特征对比。"""
    setup_md3_chinese_style()
    metrics_verified = ["准确率\n(Accuracy)", "平衡准确率\n(Bal. Acc)", "F1 分数\n(F1-Score)"]
    dn_vals = [0.894, 0.895, 0.894]
    xc_vals = [0.892, 0.894, 0.892]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    x = np.arange(len(metrics_verified))
    w = 0.34
    b1 = ax1.bar(x - w / 2, dn_vals, w, label="DenseNet-121", color=MD3["primary"], edgecolor="none", zorder=3)
    b2 = ax1.bar(x + w / 2, xc_vals, w, label="Xception", color=MD3["tertiary"], edgecolor="none", zorder=3)
    ax1.set_ylim(0.84, 0.922)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_verified, fontsize=12)
    ax1.set_ylabel("指标得分", fontsize=12.5)
    ax1.set_title("综合分类性能对比（Ulu, 2026）", fontsize=14, pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.0018, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=MD3["text"])

    err_labels = ["DenseNet-121\n特异度 (↑)", "DenseNet-121\n假阳性率 FPR (↓)", "Xception\n假阴性率 FNR (↓)"]
    err_vals = [0.946, 0.054, 0.152]
    err_colors = [MD3["primary"], MD3["secondary"], MD3["error"]]
    y_pos = np.arange(len(err_labels))
    bars2 = ax2.barh(y_pos, err_vals, height=0.52, color=err_colors, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(err_labels, fontsize=11.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.14)
    ax2.set_xlabel("实测比率", fontsize=12.5)
    ax2.set_title("文献报告的临床误差特征", fontsize=14, pad=12)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, v in zip(bars2, err_vals):
        ax2.text(v + 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                 va="center", ha="left", fontsize=12, fontweight="bold", color=MD3["text"])

    fig.suptitle("Kaggle 肺结节数据集（20,432 张 2D CT 切片）公开文献基准对比", fontsize=15.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_phantom_pipeline_visual(
    slice_norm: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    bbox: Dict[str, float],
    gradcam_rgb: np.ndarray,
    dice: float,
    prob_cal: float,
    out_path: str,
) -> None:
    """图3：端到端验证管线合成胸部CT体模检测、分割与 Grad-CAM 可视化。"""
    setup_md3_chinese_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), dpi=300)

    axes[0].imshow(slice_norm, cmap="gray")
    if bbox["w"] > 0:
        rect = patches.Rectangle(
            (bbox["x"] - 3, bbox["y"] - 3), bbox["w"] + 6, bbox["h"] + 6,
            linewidth=2.2, edgecolor="#00E676", facecolor="none",
        )
        axes[0].add_patch(rect)
    axes[0].set_title("1. 肺窗CT切片与阶段一检出框", fontsize=13, pad=10)
    axes[0].axis("off")

    axes[1].imshow(slice_norm, cmap="gray")
    axes[1].contour(gt_mask, levels=[0.5], colors=["#00E676"], linewidths=2.0)
    masked_pred = np.ma.masked_where(pred_mask == 0, pred_mask)
    axes[1].imshow(masked_pred, cmap="autumn", alpha=0.45)
    axes[1].set_title(f"2. 结节分割对比 (Dice = {dice:.3f})", fontsize=13, pad=10)
    axes[1].axis("off")

    axes[2].imshow(gradcam_rgb)
    axes[2].set_title(f"3. Grad-CAM 激活图 (恶性风险 {prob_cal:.1%})", fontsize=13, pad=10)
    axes[2].axis("off")

    fig.suptitle("端到端 Python 管线验证示例（合成胸部 CT 结节体模）", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_clinical_evaluation(
    y_true: np.ndarray,
    prob_raw: np.ndarray,
    prob_cal: np.ndarray,
    out_path: str,
) -> None:
    """图4：合成验证队列临床评估曲线（ROC、概率校准曲线与 DCA 决策曲线）。"""
    setup_md3_chinese_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=300)

    fpr_c, tpr_c, auc_c = compute_roc_auc(y_true, prob_cal)
    axes[0].plot(fpr_c, tpr_c, color=MD3["primary"], lw=2.5, label=f"双分支融合模型 (AUC={auc_c:.3f})")
    axes[0].plot([0, 1], [0, 1], color=MD3["outline"], lw=1.5, ls="--", label="随机参考线")
    axes[0].fill_between(fpr_c, tpr_c, alpha=0.12, color=MD3["primary"])
    axes[0].set_xlabel("假阳性率 (1 - 特异度)")
    axes[0].set_ylabel("真阳性率 (灵敏度)")
    axes[0].set_title("A. 受试者工作特征曲线 (ROC)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=10.5)
    axes[0].grid(True)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    mp_r, fp_r, ece_r = compute_calibration_curve(y_true, prob_raw, n_bins=8)
    mp_c, fp_c, ece_c = compute_calibration_curve(y_true, prob_cal, n_bins=8)
    axes[1].plot([0, 1], [0, 1], color=MD3["outline"], lw=1.5, ls="--", label="理想校准线")
    axes[1].plot(mp_r, fp_r, "o--", color=MD3["error"], lw=2.0, ms=6, label=f"校准前 (ECE={ece_r:.3f})")
    axes[1].plot(mp_c, fp_c, "s-", color=MD3["tertiary"], lw=2.4, ms=6.5, label=f"温度缩放后 (ECE={ece_c:.3f})")
    axes[1].set_xlabel("模型预测恶性概率")
    axes[1].set_ylabel("实际阳性观测频率")
    axes[1].set_title("B. 温度缩放概率校准曲线")
    axes[1].legend(frameon=False, loc="upper left", fontsize=10.5)
    axes[1].grid(True)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    pts = np.linspace(0.05, 0.80, 30)
    nb_m, nb_all = compute_decision_curve(y_true, prob_cal, pts)
    axes[2].plot(pts, nb_m, color=MD3["primary"], lw=2.5, label="本系统（校准后）")
    axes[2].plot(pts, nb_all, color=MD3["warning"], lw=1.8, ls="-.", label="全部干预策略")
    axes[2].axhline(0.0, color=MD3["text_muted"], lw=1.4, ls="--", label="全部不干预策略")
    axes[2].set_ylim(-0.08, max(0.45, float(np.max(nb_m)) + 0.08))
    axes[2].set_xlabel("临床风险决策阈值")
    axes[2].set_ylabel("净获益 (Net Benefit)")
    axes[2].set_title("C. 临床决策曲线分析 (DCA)")
    axes[2].legend(frameon=False, loc="upper right", fontsize=10.5)
    axes[2].grid(True)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle("阶段二良恶性风险分层验证指标（合成体模队列，测试集 N=120）", fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_anti_leakage_audit(
    intra_dists: np.ndarray,
    inter_dists: np.ndarray,
    threshold: int,
    out_path: str,
) -> None:
    """图5：感知哈希（pHash）防患者级数据泄漏汉明距离分布验证图。"""
    setup_md3_chinese_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=300)
    bins = np.arange(0, 42, 2)
    ax.hist(intra_dists, bins=bins, alpha=0.78, color=MD3["primary"], label="同患者相邻切片对（应归入同一簇）", density=True)
    ax.hist(inter_dists, bins=bins, alpha=0.68, color=MD3["warning"], label="跨患者不同切片对（允许跨集划分）", density=True)
    ax.axvline(threshold, color=MD3["error"], lw=2.4, ls="--", label=f"防泄漏聚类阈值 (Hamming ≤ {threshold})")
    ax.set_xlabel("64-bit 感知哈希（pHash）汉明距离")
    ax.set_ylabel("概率密度")
    ax.set_title("基于 pHash 的近似患者聚类防数据泄漏机制验证（合成多切片队列）", pad=12)
    ax.legend(frameon=False, loc="upper right", fontsize=11.5)
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
