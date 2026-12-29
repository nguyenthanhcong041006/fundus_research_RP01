"""Tests for official MultiMeDIA-Oxford BMA-Net baseline port (Task B5)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from rp01.config import PhaseBConfig
from rp01.models.bma_net import BMANet, train_bma_net_fold


def test_bma_net_cbam_forward_backward_and_freeze_api():
    model = BMANet(pretrained=False, num_classes=1)
    xl = torch.randn(2, 3, 224, 224)
    xr = torch.randn(2, 3, 224, 224)
    logits = model(xl, xr)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

    loss = logits.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)

    model.freeze(block_index=2, freeze_stem=True)
    assert all(not p.requires_grad for p in model.backbone.conv_stem.parameters())
    assert all(not p.requires_grad for p in model.backbone.blocks[2].parameters())
    assert any(p.requires_grad for p in model.backbone.blocks[6].parameters())

    model.unfreeze(block_index=2, unfreeze_stem=True)
    assert all(p.requires_grad for p in model.backbone.conv_stem.parameters())
    assert all(p.requires_grad for p in model.backbone.blocks[2].parameters())

    model.freeze_cbam()
    assert all(not p.requires_grad for p in model.backbone.cbam.parameters())
    model.unfreeze_cbam()
    assert all(p.requires_grad for p in model.backbone.cbam.parameters())


def test_train_bma_net_fold_smoke(tmp_path: Path):
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    xl = torch.randn(4, 3, 128, 128)
    xr = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    pids = ["P0", "P1", "P2", "P3"]

    class _NamedDS(TensorDataset):
        def __getitem__(self, idx):
            a, b, c = super().__getitem__(idx)
            return a, b, int(c.item()), pids[idx]

    ds = _NamedDS(xl, xr, y)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    ckpt = tmp_path / "bma_best.pth"
    res = train_bma_net_fold(
        cfg=cfg,
        train_loader=loader,
        val_loader=loader,
        seed=42,
        device="cpu",
        out_ckpt=ckpt,
        pretrained=False,
        epochs=1,
    )
    assert ckpt.is_file()
    assert (tmp_path / "bma_net_history.csv").is_file()
    assert (tmp_path / "bma_net_learning_curves.png").is_file()
    assert 0.0 <= res["best_val_auroc"] <= 1.0
    assert len(res["val_logits"]) == 4
