"""全局随机种子锁定模块，确保实验可复现性。"""
import os
import random
import numpy as np


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """同步锁定 Python、NumPy 及 PyTorch（若已安装）的随机种子。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
