"""RP01 Reliability-Guided Adaptive Fusion network with 4 parameter-matched ablation modes.

Implements:
  s_j = g_j(z_j, r_j),  w_j = softmax_A(s_j),  z = sum_{j in A} w_j * phi_j(z_j)
with explicit empty-set A = {} guards at both eye and patient levels (zero NaN in forward/backward).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

FusionMode = Literal["concat", "equal_weight", "global_qc_gating", "branch_reliability_gating"]


@dataclass
class FusionOutput:
    logits: torch.Tensor
    weights: torch.Tensor
    eye_rejected: torch.Tensor
    patient_rejected: torch.Tensor


class AdaptiveFusionNet(nn.Module):
    def __init__(
        self,
        dims: dict[str, int],
        proj_dim: int = 128,
        gating_hidden_dim: int = 64,
        dropout: float = 0.3,
        mode: FusionMode = "branch_reliability_gating",
        eye_aggregation: str = "mean_and_max",
        demo_dim: int = 0,
        active_branches: tuple[str, ...] | None = None,
    ):
        super().__init__()
        if mode not in ("concat", "equal_weight", "global_qc_gating", "branch_reliability_gating"):
            raise ValueError(f"Unknown fusion mode: {mode!r}")
        self.all_branches = tuple(dims.keys())
        self.branches = tuple(active_branches) if active_branches is not None else self.all_branches
        self.branch_indices = [self.all_branches.index(b) for b in self.branches]
        self.proj_dim = proj_dim
        self.mode = mode
        self.eye_aggregation = eye_aggregation
        self.demo_dim = demo_dim

        self.projectors = nn.ModuleDict(
            {
                b: nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(dims[b], proj_dim),
                    nn.LayerNorm(proj_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for b in self.branches
            }
        )

        if mode in ("global_qc_gating", "branch_reliability_gating"):
            # Shared gate architecture (proj_dim + 1 scalar) ensures parameter parity (<5%).
            self.gates = nn.ModuleDict(
                {
                    b: nn.Sequential(
                        nn.Linear(proj_dim + 1, gating_hidden_dim),
                        nn.GELU(),
                        nn.Linear(gating_hidden_dim, 1),
                    )
                    for b in self.branches
                }
            )
            self.rel_scale = nn.Parameter(torch.tensor(1.0))
            if mode == "global_qc_gating":
                self.qc_proj = nn.Linear(4, 1)

        eye_dim = proj_dim * len(self.branches) if mode == "concat" else proj_dim
        agg_dim = eye_dim * 2 if eye_aggregation == "mean_and_max" else eye_dim
        self.head = nn.Sequential(
            nn.Linear(agg_dim, gating_hidden_dim),
            nn.LayerNorm(gating_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gating_hidden_dim, 1),
        )
        self.demo_skip: nn.Linear | None = nn.Linear(demo_dim, 1) if demo_dim > 0 else None
        if self.demo_skip is not None:
            # Start visual branch as a small residual over the clean demographic hyperplane.
            with torch.no_grad():
                last = self.head[-1]
                assert isinstance(last, nn.Linear)
                last.weight.mul_(0.1)
                if last.bias is not None:
                    last.bias.zero_()

    def forward(
        self,
        branch_feats: dict[str, torch.Tensor],
        r_branches: torch.Tensor,
        m_branches: torch.Tensor,
        qc_global: torch.Tensor,
        demographics: torch.Tensor | None = None,
    ) -> FusionOutput:
        # Select active branch columns if full-width (B, 2, K_full) tensors were supplied.
        if r_branches.shape[-1] == len(self.all_branches) and len(self.branches) != len(self.all_branches):
            idx = torch.tensor(self.branch_indices, device=r_branches.device, dtype=torch.long)
            r_use = r_branches.index_select(-1, idx)
            m_use = m_branches.index_select(-1, idx)
        else:
            r_use = r_branches
            m_use = m_branches

        available = ~m_use.bool()  # (B, 2, K)
        eye_rejected = ~available.any(dim=-1)  # (B, 2)
        b_size = available.shape[0]
        k = len(self.branches)

        proj_list = [self.projectors[b](branch_feats[b]) for b in self.branches]  # each (B, 2, D)
        proj_stack = torch.stack(proj_list, dim=2)  # (B, 2, K, D)
        # Zero out unavailable branches before fusion.
        proj_masked = proj_stack * available.unsqueeze(-1).float()

        if self.mode == "concat":
            z_eye = proj_masked.reshape(b_size, 2, k * self.proj_dim)
            counts = available.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            weights = available.float() / counts
        elif self.mode == "equal_weight":
            counts = available.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            weights = available.float() / counts
            z_eye = (proj_masked * weights.unsqueeze(-1)).sum(dim=2)
        else:
            if self.mode == "global_qc_gating":
                q_scalar = torch.sigmoid(self.qc_proj(qc_global))  # (B, 2, 1)
                gate_scalars = q_scalar.expand(-1, -1, k)
            else:
                gate_scalars = r_use.clamp(0.0, 1.0)

            raw_scores = torch.cat(
                [
                    self.gates[b](torch.cat([proj_list[i], gate_scalars[:, :, i : i + 1]], dim=-1))
                    for i, b in enumerate(self.branches)
                ],
                dim=-1,
            )  # (B, 2, K)
            raw_scores = raw_scores + self.rel_scale * torch.log(gate_scalars.clamp(1.0e-3, 1.0))
            masked_scores = torch.where(available, raw_scores, torch.full_like(raw_scores, -1.0e9))
            w_raw = torch.softmax(masked_scores, dim=-1) * available.float()
            w_sum = w_raw.sum(dim=-1, keepdim=True)
            weights = torch.where(w_sum > 0.0, w_raw / w_sum.clamp_min(1.0e-12), torch.zeros_like(w_raw))
            z_eye = (proj_masked * weights.unsqueeze(-1)).sum(dim=2)

        valid_eye = (~eye_rejected).float().unsqueeze(-1)  # (B, 2, 1)
        n_valid = valid_eye.sum(dim=1)  # (B, 1)
        patient_rejected = n_valid.squeeze(-1) == 0.0

        z_mean = (z_eye * valid_eye).sum(dim=1) / n_valid.clamp_min(1.0)
        if self.eye_aggregation == "mean_and_max":
            z_for_max = torch.where(valid_eye > 0.0, z_eye, torch.full_like(z_eye, -1.0e9))
            z_max = z_for_max.max(dim=1).values
            z_max = torch.where(patient_rejected.unsqueeze(-1), torch.zeros_like(z_max), z_max)
            z_patient = torch.cat([z_mean, z_max], dim=-1)
        else:
            z_patient = z_mean

        logits = self.head(z_patient).squeeze(-1)
        if self.demo_skip is not None:
            if demographics is None:
                demographics = torch.zeros(b_size, self.demo_dim, device=z_patient.device, dtype=z_patient.dtype)
            logits = self.demo_skip(demographics).squeeze(-1) + logits
        logits = torch.where(patient_rejected, torch.zeros_like(logits), logits)
        return FusionOutput(
            logits=logits,
            weights=weights,
            eye_rejected=eye_rejected,
            patient_rejected=patient_rejected,
        )
