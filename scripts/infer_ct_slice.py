"""独立单张 CT 切片本地推理脚本（直接加载训练好的PyTorch .pt 模型权重）。

用法示例：
  python3 scripts/infer_ct_slice.py --image path/to/ct_slice.png --out outputs/infer_result.png
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.stage1_cade import ResUNet2D
from src.models.stage2_cadx import map_to_lung_rads
from src.explain.gradcam import overlay_heatmap
from scripts.train_stage1_kaggle import CompactSliceCNN


def infer_image(image_path: str, out_vis_path: str) -> dict:
    ckpt_dir = os.path.join(ROOT_DIR, "outputs", "checkpoints")
    cls_ckpt = os.path.join(ckpt_dir, "stage1_cls2d_kaggle.pt")
    seg_ckpt = os.path.join(ckpt_dir, "stage1_resunet2d_kaggle.pt")

    im_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if im_gray is None:
        raise FileNotFoundError(f"无法读取图像文件：{image_path}")
    im_128 = cv2.resize(im_gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = torch.from_numpy(im_128[None, None, ...])

    # 1. 阶段一2D 分类 + Grad-CAM
    m_cls = CompactSliceCNN()
    m_cls.load_state_dict(torch.load(cls_ckpt, map_location="cpu", weights_only=True))
    m_cls.eval()
    m_cls.net[11].inplace = False
    acts, grads = [], []
    h1 = m_cls.net[11].register_forward_hook(lambda _m, _i, o: acts.append(o))
    h2 = m_cls.net[11].register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0]))
    m_cls.zero_grad()
    logit = m_cls(x)
    logit.sum().backward()
    h1.remove()
    h2.remove()
    nodule_prob = float(torch.sigmoid(logit).item())

    A, G = acts[0].detach()[0], grads[0].detach()[0]
    cam = torch.relu((G.mean(dim=(1, 2), keepdim=True) * A).sum(dim=0)).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    # 2. 阶段一ResUNet2D 分割
    m_seg = ResUNet2D(in_channels=1, base_ch=16)
    m_seg.load_state_dict(torch.load(seg_ckpt, map_location="cpu", weights_only=True))
    m_seg.eval()
    with torch.no_grad():
        seg_prob = torch.sigmoid(m_seg(x))[0, 0].numpy()
    seg_mask = (seg_prob > 0.5).astype(np.uint8)
    fg_pixels = int(seg_mask.sum())
    equiv_diam_mm = round(float(2.0 * np.sqrt(fg_pixels / np.pi) * 0.7), 1) if fg_pixels > 0 else 0.0

    # 保存可视化对比图
    vis = overlay_heatmap(im_128, cam, alpha=0.45)
    cnts, _ = cv2.findContours(seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 230, 118), 1)
    os.makedirs(os.path.dirname(os.path.abspath(out_vis_path)), exist_ok=True)
    cv2.imwrite(out_vis_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    rads = map_to_lung_rads(nodule_prob * 0.75 if fg_pixels > 0 else 0.05, equiv_diam_mm)
    result = {
        "image": image_path,
        "stage1_nodule_probability": round(nodule_prob, 4),
        "stage1_segmented_pixels_128": fg_pixels,
        "estimated_diameter_mm": equiv_diam_mm,
        "lung_rads_reference": rads,
        "visualization_saved": out_vis_path,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LungNoduleCAD 单张 CT 模型推理")
    ap.add_argument("--image", required=True, help="输入胸部 CT 切片路径（PNG/JPG）")
    ap.add_argument("--out", default="outputs/infer_result.png", help="输出可视化热力图路径")
    args = ap.parse_args()
    infer_image(args.image, args.out)
