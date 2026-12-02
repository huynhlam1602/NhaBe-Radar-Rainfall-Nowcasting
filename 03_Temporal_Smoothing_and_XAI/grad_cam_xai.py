# -*- coding: utf-8 -*-
"""
Explainable AI (XAI) với Grad-CAM cho kiến trúc ConvNeXt
Kiểm chứng vùng kích hoạt không gian của mô hình dự báo mưa trên ảnh Radar Nhà Bè.
"""

from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ConvNeXtGradCAM:
    """Trích xuất bản đồ nhiệt Grad-CAM tại tầng đặc trưng cuối cùng (stages[-1].blocks[-1])."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.stages[-1].blocks[-1]
        self.feature: Optional[torch.Tensor] = None
        self.gradient: Optional[torch.Tensor] = None
        self._hook_f = self.target_layer.register_forward_hook(self._save_feature)
        self._hook_b = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_feature(self, _module, _inp, output):
        self.feature = output

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradient = grad_out[0]

    def remove_hooks(self):
        self._hook_f.remove()
        self._hook_b.remove()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> Tuple[np.ndarray, torch.Tensor]:
        """Tính Saliency Map (224x224, chuẩn hóa [0, 1]) và logits đầu ra cho lớp class_idx."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        weights = torch.mean(self.gradient, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.feature, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, output.detach()


def overlay_gradcam_on_image(rgb_image_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phủ bản đồ nhiệt Grad-CAM (COLORMAP_JET) lên ảnh radar gốc.
    Trả về (heatmap_rgb_float, overlay_rgb_float) trong dải [0, 1].
    """
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_float = rgb_image_uint8.astype(np.float32) / 255.0
    overlay = np.clip((1.0 - alpha) * img_float + alpha * heatmap_rgb, 0.0, 1.0)
    return heatmap_rgb, overlay
