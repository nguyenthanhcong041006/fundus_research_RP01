"""Aspect-ratio letterboxing, unpadding, FOV detection, and Ben Graham equalization.

Matches the exact train-time preprocessing used by the pre-trained expert checkpoints.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def detect_fov_mask(image_rgb: np.ndarray, threshold: int = 10) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    return (gray > threshold).astype(np.uint8)


def letterbox_rgb(
    image: np.ndarray,
    target_size: int = 512,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, dict[str, Any]]:
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    border_val: Any = [0] * image.shape[2] if image.ndim == 3 else 0
    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=border_val
    )
    meta = {
        "scale": scale,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "orig_h": orig_h,
        "orig_w": orig_w,
        "target_size": target_size,
    }
    return padded, meta


def letterbox_mask(
    mask: np.ndarray,
    target_size: int = 512,
    pad_meta: dict[str, Any] | None = None,
) -> np.ndarray:
    if pad_meta is None:
        if mask.ndim == 2:
            h, w = mask.shape
        elif mask.ndim == 3 and mask.shape[0] <= 16 and mask.shape[0] < mask.shape[2]:
            h, w = mask.shape[1], mask.shape[2]
        else:
            h, w = mask.shape[0], mask.shape[1]
        _, pad_meta = letterbox_rgb(np.zeros((h, w), dtype=np.uint8), target_size=target_size)

    pad_top = pad_meta["pad_top"]
    pad_bottom = pad_meta["pad_bottom"]
    pad_left = pad_meta["pad_left"]
    pad_right = pad_meta["pad_right"]
    new_w = target_size - (pad_left + pad_right)
    new_h = target_size - (pad_top + pad_bottom)

    if mask.ndim == 2:
        r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        return cv2.copyMakeBorder(r, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    if mask.ndim == 3 and mask.shape[0] <= 16 and mask.shape[0] < mask.shape[2]:
        return np.stack(
            [
                cv2.copyMakeBorder(
                    cv2.resize(mask[c], (new_w, new_h), interpolation=cv2.INTER_NEAREST),
                    pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0,
                )
                for c in range(mask.shape[0])
            ],
            axis=0,
        )
    return np.stack(
        [
            cv2.copyMakeBorder(
                cv2.resize(mask[:, :, c], (new_w, new_h), interpolation=cv2.INTER_NEAREST),
                pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0,
            )
            for c in range(mask.shape[2])
        ],
        axis=2,
    )


def unpad_mask(
    padded_mask: np.ndarray,
    pad_meta: dict[str, Any],
    interpolation: int = cv2.INTER_NEAREST,
) -> np.ndarray:
    pad_top = pad_meta["pad_top"]
    pad_bottom = pad_meta["pad_bottom"]
    pad_left = pad_meta["pad_left"]
    pad_right = pad_meta["pad_right"]
    target_size = pad_meta["target_size"]
    h_end = target_size - pad_bottom
    w_end = target_size - pad_right
    orig_size = (pad_meta["orig_w"], pad_meta["orig_h"])

    if padded_mask.ndim == 3 and padded_mask.shape[0] <= 16 and padded_mask.shape[0] < padded_mask.shape[2]:
        return np.stack(
            [cv2.resize(padded_mask[c, pad_top:h_end, pad_left:w_end], orig_size, interpolation=interpolation)
             for c in range(padded_mask.shape[0])],
            axis=0,
        )
    return cv2.resize(padded_mask[pad_top:h_end, pad_left:w_end], orig_size, interpolation=interpolation)


def ben_graham_equalize(
    image_rgb: np.ndarray,
    sigma: float = 30.0,
    fov_mask: np.ndarray | None = None,
) -> np.ndarray:
    if fov_mask is None:
        fov_mask = detect_fov_mask(image_rgb, threshold=10)
    blurred = cv2.GaussianBlur(image_rgb, (0, 0), sigma)
    enhanced = cv2.addWeighted(image_rgb, 4.0, blurred, -4.0, 128)
    enhanced[fov_mask == 0] = 0
    return enhanced


def downsample_max_side(image_rgb: np.ndarray, max_side: int = 512) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_rgb
    scale = max_side / longest
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
