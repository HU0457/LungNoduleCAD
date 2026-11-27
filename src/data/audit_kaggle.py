"""Kaggle 肺结节数据集审计与感知哈希（pHash）防患者级数据泄漏划分模块。

针对 Kaggle ucimachinelearning/lung-nodule-dataset 缺乏显式 Patient ID 的特点，
本模块通过 DCT 感知哈希（pHash）与汉明距离并查集聚类，将高度相似的相邻 CT 切片
归入同一近似患者簇（Approximate Patient Cluster），从而在集团级完成训练/验证/测试划分，
防止同一患者相邻切片同时出现在训练集与测试集导致的指标虚高。
"""
import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd


@dataclass
class AuditSummary:
    total_images: int
    class_counts: Dict[str, int]
    unique_resolutions: List[str]
    exact_duplicates: int
    approx_patient_clusters: int
    avg_slices_per_cluster: float
    hamming_threshold: int


def compute_phash(image: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """计算 2D 灰度 CT 切片的 DCT 感知哈希二进制向量（默认 64-bit）。"""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    resized = cv2.resize(
        gray.astype(np.float32),
        (hash_size * 4, hash_size * 4),
        interpolation=cv2.INTER_AREA,
    )
    dct = cv2.dct(resized)
    dct_low_freq = dct[:hash_size, :hash_size]
    # 排除直流分量 (0, 0) 后以中位数二值化
    flat = dct_low_freq.flatten()
    median_val = np.median(flat[1:])
    bits = (flat > median_val).astype(np.uint8)
    return bits


def hamming_distance_matrix(hashes: np.ndarray) -> np.ndarray:
    """向量化计算所有哈希向量之间的两两汉明距离矩阵。"""
    # hashes: (N, B) uint8 in {0, 1}
    h = hashes.astype(np.int16)
    # 汉明距离 = |a - b|_1 = sum(a) + sum(b) - 2 * a @ b.T
    sums = h.sum(axis=1, keepdims=True)
    dist = sums + sums.T - 2 * (h @ h.T)
    return np.maximum(dist, 0).astype(np.int32)


class UnionFind:
    """用于近似患者聚类的并查集。"""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1


def cluster_by_phash(
    hashes: np.ndarray, hamming_threshold: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """依据 pHash 汉明距离阈值进行近似患者聚类，返回簇 ID 数组与距离矩阵。"""
    n = len(hashes)
    dist_mat = hamming_distance_matrix(hashes)
    uf = UnionFind(n)
    rows, cols = np.where(np.triu(dist_mat <= hamming_threshold, k=1))
    for i, j in zip(rows, cols):
        uf.union(int(i), int(j))

    root_to_cid: Dict[int, int] = {}
    cluster_ids = np.zeros(n, dtype=np.int32)
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_cid:
            root_to_cid[root] = len(root_to_cid)
        cluster_ids[idx] = root_to_cid[root]
    return cluster_ids, dist_mat


def group_stratified_split(
    cluster_ids: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """按近似患者簇（Cluster）进行防泄漏分层划分，返回 split 标签数组。"""
    rng = np.random.default_rng(seed)
    unique_clusters = np.unique(cluster_ids)
    # 按簇内阳性比例分组以保持分层平衡
    pos_clusters = []
    neg_clusters = []
    for cid in unique_clusters:
        mask = cluster_ids == cid
        if np.mean(labels[mask]) >= 0.5:
            pos_clusters.append(cid)
        else:
            neg_clusters.append(cid)

    splits = np.full(len(cluster_ids), "train", dtype=object)
    for grp in (pos_clusters, neg_clusters):
        grp_arr = np.array(grp)
        rng.shuffle(grp_arr)
        n_g = len(grp_arr)
        n_train = max(1, int(round(n_g * train_ratio)))
        n_val = max(1, int(round(n_g * val_ratio)))
        val_cids = set(grp_arr[n_train : n_train + n_val].tolist())
        test_cids = set(grp_arr[n_train + n_val :].tolist())
        for cid in val_cids:
            splits[cluster_ids == cid] = "val"
        for cid in test_cids:
            splits[cluster_ids == cid] = "test"
    return splits


def audit_kaggle_directory(
    class_dir: str,
    output_dir: str,
    hash_size: int = 8,
    hamming_threshold: int = 8,
    seed: int = 42,
) -> AuditSummary:
    """扫描 Kaggle 分类目录，执行审计、防泄漏聚类并导出划分表。"""
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    records = []
    hashes = []
    resolutions = set()

    for label_name, label_id in [("Healthy", 0), ("Lung_Nodule", 1)]:
        sub = os.path.join(class_dir, label_name)
        if not os.path.isdir(sub):
            continue
        for fname in sorted(os.listdir(sub)):
            if not fname.lower().endswith(valid_ext):
                continue
            fpath = os.path.join(sub, fname)
            img = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            resolutions.add(f"{img.shape[1]}x{img.shape[0]}")
            ph = compute_phash(img, hash_size=hash_size)
            hashes.append(ph)
            records.append(
                {
                    "filepath": fpath,
                    "filename": fname,
                    "class_name": label_name,
                    "label": label_id,
                }
            )

    if not records:
        raise FileNotFoundError(
            f"未在 {class_dir} 中找到 Healthy/Lung_Nodule 图像文件，请检查路径配置。"
        )

    hash_arr = np.vstack(hashes)
    cluster_ids, dist_mat = cluster_by_phash(hash_arr, hamming_threshold=hamming_threshold)
    exact_dups = int(np.sum(np.triu(dist_mat == 0, k=1)))
    labels = np.array([r["label"] for r in records], dtype=np.int32)
    splits = group_stratified_split(cluster_ids, labels, seed=seed)

    df = pd.DataFrame(records)
    df["approx_patient_cluster"] = cluster_ids
    df["split"] = splits

    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "kaggle_anti_leakage_splits.csv"), index=False)

    summary = AuditSummary(
        total_images=len(records),
        class_counts=df["class_name"].value_counts().to_dict(),
        unique_resolutions=sorted(resolutions),
        exact_duplicates=exact_dups,
        approx_patient_clusters=int(len(np.unique(cluster_ids))),
        avg_slices_per_cluster=round(len(records) / max(1, len(np.unique(cluster_ids))), 2),
        hamming_threshold=hamming_threshold,
    )
    with open(os.path.join(output_dir, "kaggle_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, ensure_ascii=False, indent=2)
    return summary
