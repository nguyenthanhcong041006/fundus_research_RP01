"""Frozen RETFound (ViT-Large MAE CFP) encoder wrapper.

Verified against RETFound_mae_natureCFP.pth (294 encoder keys loaded strict=True
after stripping mask_token and decoder_* keys). Use global_pool='token' (default)
or global_pool='avg' with fc_norm=False to preserve pretrained norm weights.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from rp01.data.cimt_dataset import IMAGENET_MEAN, IMAGENET_STD


class RETFoundEncoder:
    embed_dim = 1024

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        use_amp: bool = False,
        global_pool: str = "token",
        input_size: int = 224,
        mock: bool = False,
    ):
        self.device = torch.device(device)
        self.use_amp = use_amp and self.device.type == "cuda"
        self.global_pool = global_pool
        self.input_size = input_size
        self.mock = mock
        self.model: torch.nn.Module | None = None

        if mock:
            return

        if ckpt_path is None:
            raise FileNotFoundError("RETFound checkpoint path must be provided when mock=False.")
        path = Path(ckpt_path)
        if not path.is_file():
            raise FileNotFoundError(f"RETFound checkpoint not found: {path}")

        kwargs: dict = {"num_classes": 0, "global_pool": global_pool}
        if global_pool == "avg":
            kwargs["fc_norm"] = False
        model = timm.create_model("vit_large_patch16_224", **kwargs)

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        encoder_sd = {
            k: v for k, v in raw_sd.items() if k != "mask_token" and not k.startswith("decoder_")
        }
        model.load_state_dict(encoder_sd, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self.model = model.to(self.device)

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        if self.mock:
            # Deterministic lightweight proxy embedding for offline unit tests.
            small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            stats = np.concatenate([small.mean(axis=(0, 1)), small.std(axis=(0, 1)), np.percentile(small, [10, 50, 90], axis=(0, 1)).ravel()])
            tiled = np.resize(stats, (self.embed_dim,)).astype(np.float32)
            return np.nan_to_num(tiled, nan=0.0, posinf=0.0, neginf=0.0)

        assert self.model is not None
        interp = cv2.INTER_AREA if max(rgb.shape[:2]) > self.input_size else cv2.INTER_LINEAR
        img = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=interp).astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                feat = self.model(x)
        out = feat.float()[0].cpu().numpy().astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
