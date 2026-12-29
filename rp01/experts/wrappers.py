"""Unified expert inference wrappers for RP01 Phase A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn

from rp01.experts.architectures import AttentionUNet, UNet, sliding_window_inference
from rp01.utils.image import ben_graham_equalize, detect_fov_mask, letterbox_rgb, unpad_mask

BranchName = Literal["vessel", "av", "od_oc", "lesion"]


@dataclass
class ExpertOutput:
    prob_map: np.ndarray
    pred_mask: np.ndarray
    pad_meta: dict[str, Any]


class BaseExpert:
    def __init__(
        self,
        branch: BranchName,
        model: nn.Module,
        device: str | torch.device = "cpu",
        image_size: int = 512,
        threshold: float | tuple[float, ...] = 0.5,
        use_amp: bool = False,
        base_size: int = 2048,
        patch_size: int = 512,
        stride: int = 512,
        batch_size: int = 4,
    ):
        self.branch = branch
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.image_size = image_size
        self.threshold = threshold
        self.use_amp = use_amp and self.device.type == "cuda"
        self.base_size = base_size
        self.patch_size = patch_size
        self.stride = stride
        self.batch_size = batch_size

    def _preprocess(self, rgb: np.ndarray) -> tuple[torch.Tensor, dict[str, Any], np.ndarray | None]:
        if self.branch == "lesion":
            img_lb, pad_meta = letterbox_rgb(rgb, target_size=self.base_size)
            fov_lb = detect_fov_mask(img_lb, threshold=10)
            img_eq = ben_graham_equalize(img_lb, sigma=30.0, fov_mask=fov_lb)
            tensor = torch.from_numpy(img_eq.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
            return tensor, pad_meta, fov_lb
        img_lb, pad_meta = letterbox_rgb(rgb, target_size=self.image_size)
        tensor = torch.from_numpy((img_lb.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0)
        return tensor, pad_meta, None

    def predict(self, rgb: np.ndarray, fov_mask: np.ndarray | None = None) -> ExpertOutput:
        tensor, pad_meta, fov_lb = self._preprocess(rgb)
        with torch.no_grad():
            if self.branch == "lesion":
                probs_lb = sliding_window_inference(
                    self.model,
                    tensor,
                    patch_size=self.patch_size,
                    stride=self.stride,
                    batch_size=self.batch_size,
                    device=self.device,
                    use_amp=self.use_amp,
                )[0].cpu().numpy()
                if fov_lb is not None:
                    probs_lb = probs_lb * fov_lb[None, :, :]
                prob_orig = unpad_mask(probs_lb, pad_meta, interpolation=cv2.INTER_LINEAR)
                ths = self.threshold if isinstance(self.threshold, tuple) else (float(self.threshold),) * 4
                pred_orig = np.stack([(prob_orig[c] > ths[c]).astype(np.uint8) for c in range(4)], axis=0)
            else:
                x = tensor.to(self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    logits = self.model(x)
                if self.branch == "av":
                    probs_lb = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
                    prob_orig = unpad_mask(probs_lb, pad_meta, interpolation=cv2.INTER_LINEAR)
                    pred_orig = np.argmax(prob_orig, axis=0).astype(np.uint8)
                elif self.branch == "vessel":
                    probs_lb = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
                    prob_orig = unpad_mask(probs_lb, pad_meta, interpolation=cv2.INTER_LINEAR)
                    pred_orig = (prob_orig > float(self.threshold)).astype(np.uint8)
                else:  # od_oc
                    probs_lb = torch.sigmoid(logits.float())[0].cpu().numpy()
                    prob_orig = unpad_mask(probs_lb, pad_meta, interpolation=cv2.INTER_LINEAR)
                    pred_orig = (prob_orig > float(self.threshold)).astype(np.uint8)

        if fov_mask is not None:
            fm = (fov_mask > 0).astype(np.uint8)
            if pred_orig.ndim == 2:
                pred_orig = pred_orig * fm
            else:
                pred_orig = pred_orig * fm[None, :, :]

        return ExpertOutput(prob_map=prob_orig, pred_mask=pred_orig, pad_meta=pad_meta)


def load_expert(
    branch: BranchName,
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    use_amp: bool = False,
    **kwargs: Any,
) -> BaseExpert:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    if branch == "vessel":
        model: nn.Module = UNet(in_channels=3, num_classes=1, norm_type="batch")
        default_th: float | tuple[float, ...] = 0.5
    elif branch == "av":
        model = UNet(in_channels=3, num_classes=3, norm_type="batch")
        default_th = 0.5
    elif branch == "od_oc":
        model = UNet(in_channels=3, num_classes=2, norm_type="group", num_groups=8)
        default_th = 0.5
    elif branch == "lesion":
        model = AttentionUNet(in_channels=3, num_classes=4)
        default_th = (0.60, 0.65, 0.55, 0.55)
    else:
        raise ValueError(f"Unknown branch: {branch!r}. Expected one of ('vessel', 'av', 'od_oc', 'lesion').")

    state = torch.load(str(path), map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=True)
    return BaseExpert(
        branch=branch,
        model=model,
        device=device,
        threshold=kwargs.pop("threshold", default_th),
        use_amp=use_amp,
        **kwargs,
    )
