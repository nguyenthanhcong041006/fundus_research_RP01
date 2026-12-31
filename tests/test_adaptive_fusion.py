"""Tests for RP01 AdaptiveFusionNet and 4 parameter-matched ablation modes (Task B6)."""

from __future__ import annotations

import pytest
import torch

from rp01.models.adaptive_fusion import AdaptiveFusionNet

DIMS = {"global_image": 1024, "lesion": 24, "vessel_av": 16}


def _dummy_inputs(batch: int = 3, demo_dim: int = 0):
    feats = {k: torch.randn(batch, 2, d) for k, d in DIMS.items()}
    r = torch.rand(batch, 2, 3)
    m = torch.zeros(batch, 2, 3, dtype=torch.bool)
    qc = torch.rand(batch, 2, 4) * 100.0
    demo = torch.randn(batch, demo_dim) if demo_dim > 0 else None
    return feats, r, m, qc, demo


def test_masked_softmax_weights_zero_for_missing_branch():
    model = AdaptiveFusionNet(DIMS, mode="branch_reliability_gating").eval()
    feats, r, m, qc, _ = _dummy_inputs(batch=2)
    m[0, 0, 1] = True  # mask lesion on eye 0 of patient 0
    out = model(feats, r, m, qc)
    assert out.weights.shape == (2, 2, 3)
    assert float(out.weights[0, 0, 1].item()) == 0.0
    assert float(out.weights[0, 0].sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(out.weights[1, 1].sum().item()) == pytest.approx(1.0, abs=1e-6)


def test_all_missing_eye_and_patient_safe_no_nan():
    model = AdaptiveFusionNet(DIMS, mode="branch_reliability_gating")
    feats, r, m, qc, _ = _dummy_inputs(batch=2)
    m[0, 0, :] = True  # eye 0 of patient 0 rejected
    m[1, :, :] = True  # BOTH eyes of patient 1 rejected

    out = model(feats, r, m, qc)
    assert bool(out.eye_rejected[0, 0].item()) is True
    assert bool(out.eye_rejected[0, 1].item()) is False
    assert bool(out.patient_rejected[0].item()) is False
    assert bool(out.patient_rejected[1].item()) is True
    assert float(out.logits[1].item()) == 0.0
    assert torch.isfinite(out.logits).all()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out.logits, torch.tensor([1.0, 0.0])
    )
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_parameter_parity_global_qc_vs_branch_reliability():
    m_global = AdaptiveFusionNet(DIMS, mode="global_qc_gating")
    m_branch = AdaptiveFusionNet(DIMS, mode="branch_reliability_gating")
    n_global = sum(p.numel() for p in m_global.parameters())
    n_branch = sum(p.numel() for p in m_branch.parameters())
    rel_diff = abs(n_global - n_branch) / max(n_global, n_branch)
    assert rel_diff < 0.05


def test_all_four_ablation_modes_and_incremental_demographics():
    feats, r, m, qc, demo = _dummy_inputs(batch=4, demo_dim=2)
    for mode in ("concat", "equal_weight", "global_qc_gating", "branch_reliability_gating"):
        model = AdaptiveFusionNet(DIMS, mode=mode, demo_dim=2)
        out = model(feats, r, m, qc, demographics=demo)
        assert out.logits.shape == (4,)
        assert torch.isfinite(out.logits).all()
        out.logits.sum().backward()

    # Branch-drop ablation subset
    sub_model = AdaptiveFusionNet(
        DIMS,
        mode="branch_reliability_gating",
        active_branches=("global_image", "vessel_av"),
    ).eval()
    out_sub = sub_model(feats, r, m, qc)
    assert out_sub.logits.shape == (4,)
    assert out_sub.weights.shape == (4, 2, 2)
    assert torch.allclose(out_sub.weights.sum(dim=-1), torch.ones(4, 2), atol=1e-5)


def test_demo_skip_and_reliability_log_prior_behavior():
    model = AdaptiveFusionNet(DIMS, mode="branch_reliability_gating", demo_dim=2).eval()
    assert model.demo_skip is not None
    # Zero visual gate MLP so only log(r_j) prior determines weights.
    with torch.no_grad():
        for g in model.gates.values():
            for m in g.modules():
                if isinstance(m, torch.nn.Linear):
                    m.weight.zero_()
                    if m.bias is not None:
                        m.bias.zero_()
    feats, _, m, qc, demo = _dummy_inputs(batch=1, demo_dim=2)
    r = torch.tensor([[[0.2, 0.2, 0.9], [0.9, 0.2, 0.2]]])
    out = model(feats, r, m, qc, demographics=demo)
    assert float(out.weights[0, 0, 2].item()) > float(out.weights[0, 0, 0].item())
    assert float(out.weights[0, 1, 0].item()) > float(out.weights[0, 1, 2].item())
    assert torch.isfinite(out.logits).all()
