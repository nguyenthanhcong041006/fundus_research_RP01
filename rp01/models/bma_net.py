"""Official BMA-Net baseline port (MultiMeDIA-Oxford/BMA-Net).

Architecture matches the reference paper/repo:
  - CBAM(channels=160, reduction=16, kernel_size=7) + Dropout2d inserted after EfficientNet-B4 blocks[4]
  - Siamese_EfficientNetB4_CBAM: concat(1792, 1792) -> Dropout -> Linear(3584, 512) -> ReLU -> Dropout -> Linear(512, num_classes)
Reference: Bioengineering (2026), github.com/MultiMeDIA-Oxford/BMA-Net
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from rp01.config import PhaseBConfig
from rp01.evaluation.plots import plot_learning_curves


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg = self.avg_pool(x).view(b, c)
        mx = self.max_pool(x).view(b, c)
        channel_att = self.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        x = x * channel_att

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.sigmoid(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * spatial_att


class EfficientNetB4_CBAM(nn.Module):
    def __init__(self, model: nn.Module, cbam_dropout_rate: float = 0.2):
        super().__init__()
        self.cbam = CBAM(160)
        self.cbam_dropout = nn.Dropout2d(p=cbam_dropout_rate)
        self.model = model
        self.conv_stem = model.conv_stem
        self.bn1 = model.bn1
        self.conv_head = model.conv_head
        self.bn2 = model.bn2
        self.blocks = nn.ModuleList(model.blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = self.bn1(x)
        for i in range(5):
            x = self.blocks[i](x)
        x = self.cbam(x)
        x = self.cbam_dropout(x)
        for i in range(5, len(self.blocks)):
            x = self.blocks[i](x)
        x = self.conv_head(x)
        x = self.bn2(x)
        x = self.avg_pool(x)
        return torch.flatten(x, 1)


class BMANet(nn.Module):
    """Siamese_EfficientNetB4_CBAM bilateral CIMT classifier."""

    def __init__(
        self,
        pretrained: bool = True,
        cbam_dropout_rate: float = 0.2,
        classifier_dropout_rate1: float = 0.4,
        classifier_dropout_rate2: float = 0.3,
        num_classes: int = 1,
    ):
        super().__init__()
        base = timm.create_model("efficientnet_b4", pretrained=pretrained)
        self.backbone = EfficientNetB4_CBAM(base, cbam_dropout_rate=cbam_dropout_rate)
        self.num_classes = num_classes
        self.classifier_dropout1 = nn.Dropout(p=classifier_dropout_rate1)
        self.classifier_dropout2 = nn.Dropout(p=classifier_dropout_rate2)
        self.linear1 = nn.Linear(3584, 512)
        self.linear2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()

    def forward(self, left_image: torch.Tensor, right_image: torch.Tensor) -> torch.Tensor:
        left_features = self.backbone(left_image)
        right_features = self.backbone(right_image)
        fused = torch.cat((left_features, right_features), dim=1)
        fused = self.classifier_dropout1(fused)
        fused = self.relu(self.linear1(fused))
        fused = self.classifier_dropout2(fused)
        out = self.linear2(fused)
        return out.squeeze(-1) if self.num_classes == 1 else out

    @staticmethod
    def _set_grad(module: nn.Module, state: bool) -> None:
        for p in module.parameters():
            p.requires_grad = state

    def freeze(self, block_index: int, freeze_stem: bool = True) -> None:
        if freeze_stem:
            self._set_grad(self.backbone.conv_stem, False)
            self._set_grad(self.backbone.bn1, False)
            for m in self.backbone.bn1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        for i in range(block_index + 1):
            self._set_grad(self.backbone.blocks[i], False)
            for m in self.backbone.blocks[i].modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

    def unfreeze(self, block_index: int | None, unfreeze_stem: bool = True) -> None:
        if unfreeze_stem:
            self._set_grad(self.backbone.conv_stem, True)
            self._set_grad(self.backbone.bn1, True)
            for m in self.backbone.bn1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()
        if block_index is not None:
            self._set_grad(self.backbone.blocks[block_index], True)
            for m in self.backbone.blocks[block_index].modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()

    def freeze_cbam(self) -> None:
        self._set_grad(self.backbone.cbam, False)
        for m in self.backbone.cbam.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def unfreeze_cbam(self) -> None:
        self._set_grad(self.backbone.cbam, True)
        for m in self.backbone.cbam.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()


def train_bma_net_fold(
    cfg: PhaseBConfig,
    train_loader,
    val_loader,
    seed: int,
    device: str,
    out_ckpt: str | Path,
    pretrained: bool = True,
    epochs: int | None = None,
    show_progress: bool = True,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    use_amp = (dev.type == "cuda") and (cfg.hardware.amp == "bf16")
    n_epochs = epochs if epochs is not None else cfg.baselines.bma_net.epochs

    model = BMANet(pretrained=pretrained, num_classes=1).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.baselines.bma_net.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
    criterion = nn.BCEWithLogitsLoss()

    best_auroc = -1.0
    best_state = None
    best_logits = np.array([], dtype=np.float64)
    best_labels = np.array([], dtype=int)
    best_pids: list[str] = []
    history: list[dict[str, float]] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xl, xr, y, _ in tqdm(train_loader, desc=f"BMA-Net ep {epoch}/{n_epochs}", leave=False, disable=not show_progress):
            xl, xr = xl.to(dev), xr.to(dev)
            yf = y.float().to(dev)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xl, xr)
                loss = criterion(logits, yf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bs = int(yf.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        lr_now = float(optimizer.param_groups[0]["lr"])
        train_loss = tr_loss_sum / max(1, tr_n)
        scheduler.step()

        model.eval()
        val_logits_l, val_labels_l, val_pids_l = [], [], []
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xl, xr, y, pids in val_loader:
                yf = y.float().to(dev)
                logits = model(xl.to(dev), xr.to(dev))
                va_loss_sum += float(criterion(logits, yf).item()) * int(yf.shape[0])
                va_n += int(yf.shape[0])
                val_logits_l.append(logits.float().cpu().numpy())
                val_labels_l.append(y.numpy())
                val_pids_l.extend(str(p) for p in pids)
        val_loss = va_loss_sum / max(1, va_n)
        vl = np.concatenate(val_logits_l).astype(np.float64)
        vy = np.concatenate(val_labels_l).astype(int)
        auroc = float(roc_auc_score(vy, vl)) if len(np.unique(vy)) > 1 else 0.5
        history.append(
            {"model": "bma_net", "seed": seed, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auroc": auroc, "lr": lr_now}
        )
        print(
            f"[bma_net s{seed}] ep {epoch:03d}/{n_epochs:03d} | tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_auroc={auroc:.4f} | lr={lr_now:.2e}",
            flush=True,
        )
        if auroc >= best_auroc:
            best_auroc = auroc
            best_state = copy.deepcopy(model.state_dict())
            best_logits = vl
            best_labels = vy
            best_pids = val_pids_l

    ckpt_path = Path(out_ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "best_val_auroc": best_auroc, "seed": seed}, ckpt_path)
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(ckpt_path.parent / "bma_net_history.csv", index=False)
    if not hist_df.empty:
        plot_learning_curves(hist_df, ckpt_path.parent / "bma_net_learning_curves.png", model_name="bma_net")
    return {
        "best_val_auroc": best_auroc,
        "val_logits": best_logits,
        "val_labels": best_labels,
        "val_patient_ids": best_pids,
        "history": history,
        "ckpt_path": str(ckpt_path),
    }
