"""Unified expert inference wrappers for RP01 Phase A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self._gauss_kh: torch.Tensor | None = None
        self._gauss_kv: torch.Tensor | None = None
        if self.branch == "lesion" and self.device.type == "cuda":
            k1d = cv2.getGaussianKernel(181, 30.0).astype(np.float32).ravel()
            kt = torch.from_numpy(k1d).to(self.device)
            self._gauss_kh = kt.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
            self._gauss_kv = kt.view(1, 1, -1, 1).repeat(3, 1, 1, 1)

    def _ben_graham_gpu(self, img_lb: np.ndarray, fov_lb: np.ndarray) -> torch.Tensor:
        assert self._gauss_kh is not None and self._gauss_kv is not None
        x = torch.from_numpy(img_lb.transpose(2, 0, 1)).to(self.device, dtype=torch.float32).unsqueeze(0)
        pad = self._gauss_kh.shape[-1] // 2
        blurred = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), self._gauss_kh, groups=3)
        blurred = F.conv2d(F.pad(blurred, (0, 0, pad, pad), mode="reflect"), self._gauss_kv, groups=3).round()
        enh = (4.0 * x - 4.0 * blurred + 128.0).clamp(0.0, 255.0).round()
        fm = torch.from_numpy(fov_lb).to(self.device, dtype=torch.float32).view(1, 1, fov_lb.shape[0], fov_lb.shape[1])
        return (enh * fm) / 255.0

    def _preprocess(self, rgb: np.ndarray) -> tuple[torch.Tensor, dict[str, Any], np.ndarray | None]:
        if self.branch == "lesion":
            img_lb, pad_meta = letterbox_rgb(rgb, target_size=self.base_size)
            fov_lb = detect_fov_mask(img_lb, threshold=10)
            if self._gauss_kh is not None:
                return self._ben_graham_gpu(img_lb, fov_lb), pad_meta, fov_lb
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
                probs_t = sliding_window_inference(
                    self.model,
                    tensor,
                    patch_size=self.patch_size,
                    stride=self.stride,
                    batch_size=self.batch_size,
                    device=self.device,
                    use_amp=self.use_amp,
                )
                if self.device.type == "cuda":
                    if fov_lb is not None:
                        fm_t = torch.from_numpy(fov_lb).to(self.device, dtype=probs_t.dtype).view(1, 1, fov_lb.shape[0], fov_lb.shape[1])
                        probs_t = probs_t * fm_t
                    pt, pb = pad_meta["pad_top"], pad_meta["pad_bottom"]
                    pl, pr = pad_meta["pad_left"], pad_meta["pad_right"]
                    ts = pad_meta["target_size"]
                    cropped = probs_t[:, :, pt : ts - pb, pl : ts - pr]
                    resized = F.interpolate(
                        cropped, size=(pad_meta["orig_h"], pad_meta["orig_w"]), mode="bilinear", align_corners=False
                    )
                    prob_orig = resized[0].cpu().numpy()
                else:
                    probs_lb = probs_t[0].cpu().numpy()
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
