"""胸部 CT 预处理模块：HU 肺窗截断、归一化、2D 切片预处理与 3D 结节 ROI 提取。"""
from typing import Tuple
import cv2
import numpy as np


def apply_hu_window(
    ct_array: np.ndarray,
    min_hu: float = -1000.0,
    max_hu: float = 400.0,
) -> np.ndarray:
    """将原始 CT HU 值按指定窗宽窗位截断并线性归一化至 [0, 1]。"""
    clipped = np.clip(ct_array.astype(np.float32), min_hu, max_hu)
    return (clipped - min_hu) / max(1e-6, (max_hu - min_hu))


def preprocess_2d_slice(
    image: np.ndarray,
    target_size: int = 256,
    is_hu: bool = False,
    min_hu: float = -1000.0,
    max_hu: float = 400.0,
) -> np.ndarray:
    """标准化 2D CT 切片（兼容 Kaggle PNG/JPG 与原始 HU 数组）。"""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if is_hu:
        norm = apply_hu_window(image, min_hu=min_hu, max_hu=max_hu)
    else:
        img_f = image.astype(np.float32)
        max_val = 65535.0 if img_f.max() > 255.0 else 255.0
        norm = np.clip(img_f / max_val, 0.0, 1.0)

    resized = cv2.resize(norm, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    # 轻度 CLAHE 增强结节边界对比度（针对低对比度磨玻璃结节）
    u8 = (resized * 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(u8).astype(np.float32) / 255.0
    return enhanced


def extract_3d_nodule_roi(
    volume_hu: np.ndarray,
    center_zyx: Tuple[int, int, int],
    roi_size: Tuple[int, int, int] = (32, 32, 32),
    min_hu: float = -1000.0,
    max_hu: float = 400.0,
) -> np.ndarray:
    """从 3D 胸部 CT 体数据中以结节质心为中心提取固定尺寸 3D ROI 并做肺窗归一化。"""
    cz, cy, cx = center_zyx
    dz, dy, dx = roi_size
    hz, hy, hx = dz // 2, dy // 2, dx // 2

    padded = np.pad(
        volume_hu.astype(np.float32),
        ((hz, hz), (hy, hy), (hx, hx)),
        mode="constant",
        constant_values=min_hu,
    )
    pz, py, px = cz + hz, cy + hy, cx + hx
    roi = padded[pz - hz : pz + hz, py - hy : py + hy, px - hx : px + hx]
    return apply_hu_window(roi, min_hu=min_hu, max_hu=max_hu)


def extract_morphology_features(roi_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """提取用于阶段二融合的 6 维基础结节形态学与密度特征。"""
    fg = roi_norm[mask > 0]
    if fg.size == 0:
        return np.zeros(6, dtype=np.float32)
    area_or_vol = float(fg.size)
    equiv_diameter = float((6.0 * area_or_vol / np.pi) ** (1.0 / 3.0)) if roi_norm.ndim == 3 else float(
        2.0 * np.sqrt(area_or_vol / np.pi)
    )
    mean_intensity = float(np.mean(fg))
    std_intensity = float(np.std(fg))
    solidity_proxy = float(np.mean(fg > 0.45))  # 实性成分占比近似
    # 边缘梯度均值作为毛刺/边缘不规则度代理指标
    grads = np.gradient(roi_norm)
    grad_mag = np.sqrt(sum(g ** 2 for g in grads))
    edge_irregularity = float(np.mean(grad_mag[mask > 0]))
    p90_intensity = float(np.percentile(fg, 90))
    return np.array(
        [equiv_diameter, solidity_proxy, edge_irregularity, p90_intensity, mean_intensity, std_intensity],
        dtype=np.float32,
    )
