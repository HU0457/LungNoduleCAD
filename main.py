"""LungNoduleCAD 命令行统一入口。

用法示例：
  python3 main.py --mode audit --config config/default_config.yaml
  python3 main.py --mode train_stage1 --config config/default_config.yaml
  python3 main.py --mode train_stage2 --config config/default_config.yaml
  python3 main.py --mode infer --image path/to/ct_slice.png --out outputs/infer_vis.png
"""
import argparse
import json
import os
import sys
import yaml

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils.seed import set_global_seed
from src.utils.logger import get_logger
from src.data.audit_kaggle import audit_kaggle_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="基于胸部CT的肺结节检测与良恶性分类系统（两阶段解耦 + 双数据集协同）"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="audit",
        choices=["audit", "train_stage1", "train_stage2", "infer"],
        help="运行模式：audit(Kaggle防泄漏审计) | train_stage1 | train_stage2 | infer(单张CT推理)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_config.yaml",
        help="YAML 参数配置文件路径",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="单张 2D 胸部 CT 图像路径（--mode infer 时必填）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/infer_result.png",
        help="推理可视化结果保存路径（--mode infer 时使用）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(ROOT_DIR, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_global_seed(int(cfg["project"]["seed"]), bool(cfg["project"]["deterministic"]))
    logger = get_logger("Main")

    if args.mode == "audit":
        class_dir = os.path.join(cfg["data"]["kaggle_root"], cfg["data"]["kaggle_class_subdir"])
        summary = audit_kaggle_directory(
            class_dir=class_dir,
            output_dir=os.path.join(ROOT_DIR, cfg["project"]["output_dir"]),
            hash_size=int(cfg["data"]["phash_size"]),
            hamming_threshold=int(cfg["data"]["phash_hamming_threshold"]),
            seed=int(cfg["project"]["seed"]),
        )
        logger.info("Kaggle 数据审计完成：%s", summary)
    elif args.mode == "train_stage1":
        from scripts.train_stage1_kaggle import main as run_stage1
        run_stage1()
    elif args.mode == "train_stage2":
        from scripts.train_stage2_lidc import main as run_stage2
        run_stage2()
    elif args.mode == "infer":
        if not args.image:
            raise ValueError("使用 --mode infer 时必须通过 --image 指定胸部 CT 图像路径。")
        from scripts.infer_ct_slice import infer_image
        res = infer_image(args.image, args.out)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
