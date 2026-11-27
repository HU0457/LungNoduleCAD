"""Grad-CAM 梯度加权类激活映射模块（支持 PyTorch 卷积层与轻量验证热力图）。"""
from typing import Optional
import cv2
import numpy as np


def overlay_heatmap(
    base_gray_norm: np.ndarray,
    cam_norm: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """将归一化 Grad-CAM 热力图叠加至 2D CT 灰度图像（返回 RGB uint8）。"""
    base_u8 = (np.clip(base_gray_norm, 0.0, 1.0) * 255).astype(np.uint8)
    base_rgb = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2RGB)
    cam_resized = cv2.resize(cam_norm.astype(np.float32), (base_rgb.shape[1], base_rgb.shape[0]))
    cam_u8 = (np.clip(cam_resized, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return blended


def compute_synthetic_gradcam(slice_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """无 PyTorch 环境下的病灶响应激活图（用于轻量验证管线可视化）。"""
    if mask.sum() == 0:
        return np.zeros_like(slice_norm, dtype=np.float32)
    dist = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), sigmaX=9.0)
    weighted = dist * (0.4 + 0.6 * slice_norm)
    if weighted.max() > 0:
        weighted = weighted / weighted.max()
    return weighted.astype(np.float32)


class PyTorchGradCAM:
    """标准 PyTorch 2D/3D Grad-CAM 封装（Selvaraju et al., ICCV 2017）。"""

    def __init__(self, model, target_layer) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(_module, _inp, out):
            self.activations = out.detach()

        def bwd_hook(_module, _grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    def generate(self, input_tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if logits.ndim == 2:
            score = logits[:, class_idx if class_idx is not None else logits.argmax(dim=1).item()].sum()
        else:
            score = logits.sum()
        score.backward()

        dims = tuple(range(2, self.gradients.ndim))
        weights = self.gradients.mean(dim=dims, keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=False)
        cam = cam.clamp(min=0.0)[0].cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam
