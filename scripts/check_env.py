"""LungNoduleCAD 环境依赖与预训练权重一键自检脚本（无需下载原始数据集）。

用法示例：
  python3 scripts/check_env.py
"""
import importlib
import json
import os
import platform
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def check_packages() -> bool:
    required = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("PIL", "Pillow"),
        ("cv2", "opencv-python"),
        ("yaml", "PyYAML"),
        ("torch", "torch"),
        ("sklearn", "scikit-learn"),
    ]
    all_ok = True
    print(f"[1/3] Python 环境检查: {platform.python_version()} ({platform.system()})")
    for mod_name, pkg_label in required:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg_label:<14} -> {ver}")
        except Exception as exc:
            print(f"  [MISSING] {pkg_label:<14} -> {exc}")
            all_ok = False
    return all_ok


def check_checkpoints_and_smoke_test() -> bool:
    import torch
    from scripts.train_stage1_kaggle import CompactSliceCNN
    from src.models.stage1_cade import ResUNet2D

    ckpt_dir = os.path.join(ROOT_DIR, "outputs", "checkpoints")
    expected = [
        "stage1_cls2d_kaggle.pt",
        "stage1_cls2d_web_weights.json",
        "stage1_resunet2d_kaggle.pt",
        "stage2_cadx3d_lidc.pt",
    ]
    print("\n[2/3] 预训练权重完整性检查:")
    for fname in expected:
        fpath = os.path.join(ckpt_dir, fname)
        if not os.path.isfile(fpath):
            print(f"  [MISSING] {fname}")
            return False
        print(f"  [OK] {fname:<32} ({os.path.getsize(fpath) / 1024:.1f} KB)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[3/3] 前向推理烟雾测试（运行设备: {device}）:")

    # 1. Stage 1 2D 分类器
    m_cls = CompactSliceCNN()
    m_cls.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "stage1_cls2d_kaggle.pt"), map_location="cpu", weights_only=True)
    )
    m_cls.eval()
    dummy = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    with torch.no_grad():
        cls_prob = float(torch.sigmoid(m_cls(dummy)).item())
    print(f"  [OK] Stage 1 CompactSliceCNN 前向推理通过 (dummy prob={cls_prob:.4f})")

    # 2. Stage 1 ResUNet2D 分割器
    m_seg = ResUNet2D(in_channels=1, base_ch=16)
    m_seg.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "stage1_resunet2d_kaggle.pt"), map_location="cpu", weights_only=True)
    )
    m_seg.eval()
    with torch.no_grad():
        seg_out = m_seg(dummy)
    print(f"  [OK] Stage 1 ResUNet2D 前向推理通过 (output shape={tuple(seg_out.shape)})")

    # 3. Stage 2 权重字典与前端 JSON 权重可读性校验
    stage2_state = torch.load(os.path.join(ckpt_dir, "stage2_cadx3d_lidc.pt"), map_location="cpu", weights_only=True)
    with open(os.path.join(ckpt_dir, "stage1_cls2d_web_weights.json"), "r", encoding="utf-8") as f:
        web_w = json.load(f)
    print(f"  [OK] Stage 2 权重读取正常 (keys={len(stage2_state)}), Web JSON 权重读取正常 (top keys={len(web_w)})")
    return True


def main() -> None:
    pkg_ok = check_packages()
    if not pkg_ok:
        print("\n[FAIL] 存在缺失依赖，请先执行: pip install -r requirements.txt")
        sys.exit(1)
    smoke_ok = check_checkpoints_and_smoke_test()
    if not smoke_ok:
        print("\n[FAIL] 权重或前向推理检查未通过。")
        sys.exit(1)
    print("\n[PASS] 所有依赖、预训练权重与推理链路均校验通过，可开始使用。")


if __name__ == "__main__":
    main()
