"""Multi-seed 5-fold Dev training & ablation engine for RP01 Phase B."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from tqdm.auto import tqdm

from rp01.config import PhaseBConfig
from rp01.data.splits import PatientSplitBundle
from rp01.evaluation.plots import plot_ablation_comparison, plot_learning_curves
from rp01.models.adaptive_fusion import AdaptiveFusionNet, FusionMode
from rp01.models.baselines import evaluate_baselines_cv

BRANCH_ARRAY_KEYS = {
    "global_image": "z_img",
    "lesion": "z_les",
    "vessel_av": "z_ves",
}

DEFAULT_DEV_GRID: list[dict[str, Any]] = [
    {"proj_dim": 32, "gating_hidden_dim": 32, "dropout": 0.5, "weight_decay": 0.10, "lr": 3.0e-4},
    {"proj_dim": 32, "gating_hidden_dim": 32, "dropout": 0.5, "weight_decay": 0.25, "lr": 3.0e-4},
    {"proj_dim": 64, "gating_hidden_dim": 32, "dropout": 0.5, "weight_decay": 0.10, "lr": 3.0e-4},
    {"proj_dim": 64, "gating_hidden_dim": 64, "dropout": 0.4, "weight_decay": 0.05, "lr": 5.0e-4},
]


def load_feature_cache(cache_dir: str | Path) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    cdir = Path(cache_dir)
    npz = np.load(cdir / "patient_features.npz")
    arrays = {k: npz[k] for k in npz.files}
    meta = pd.read_csv(cdir / "patient_metadata.csv")
    meta["patient_id"] = meta["patient_id"].astype(str)
    return arrays, meta


def fit_fold_scalers(
    cache_arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    train_idx: list[int],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    scalers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for b, key in BRANCH_ARRAY_KEYS.items():
        tr = cache_arrays[key][train_idx].reshape(-1, cache_arrays[key].shape[-1])
        mean = tr.mean(axis=0).astype(np.float32)
        std = tr.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        scalers[b] = (mean, std)

    qc_tr = cache_arrays["qc_global"][train_idx].reshape(-1, cache_arrays["qc_global"].shape[-1])
    qc_mean = qc_tr.mean(axis=0).astype(np.float32)
    qc_std = qc_tr.std(axis=0).astype(np.float32)
    qc_std[qc_std < 1e-6] = 1.0
    scalers["qc_global"] = (qc_mean, qc_std)

    demo_tr = meta_df.iloc[train_idx][["true_age", "gender"]].to_numpy(dtype=np.float32)
    d_mean = demo_tr.mean(axis=0).astype(np.float32)
    d_std = demo_tr.std(axis=0).astype(np.float32)
    d_std[d_std < 1e-6] = 1.0
    scalers["demo"] = (d_mean, d_std)
    return scalers


def apply_scalers(
    cache_arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    indices: list[int],
    scalers: dict[str, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    branch_feats: dict[str, torch.Tensor] = {}
    for b, key in BRANCH_ARRAY_KEYS.items():
        mean, std = scalers[b]
        arr = (cache_arrays[key][indices] - mean) / std
        branch_feats[b] = torch.from_numpy(arr.astype(np.float32)).to(device)
    r_b = torch.from_numpy(cache_arrays["r_branches"][indices].astype(np.float32)).to(device)
    m_b = torch.from_numpy(cache_arrays["m_branches"][indices].astype(bool)).to(device)
    qc_mean, qc_std = scalers["qc_global"]
    qc = torch.from_numpy(((cache_arrays["qc_global"][indices] - qc_mean) / qc_std).astype(np.float32)).to(device)
    d_mean, d_std = scalers["demo"]
    demo_raw = meta_df.iloc[indices][["true_age", "gender"]].to_numpy(dtype=np.float32)
    demo = torch.from_numpy(((demo_raw - d_mean) / d_std).astype(np.float32)).to(device)
    labels = torch.from_numpy(meta_df.iloc[indices]["label"].to_numpy(dtype=np.float32)).to(device)
    return branch_feats, r_b, m_b, qc, demo, labels


def _slice_batch(tensors, idx: np.ndarray):
    feats, r_b, m_b, qc, demo, labels = tensors
    b_feats = {k: v[idx] for k, v in feats.items()}
    return b_feats, r_b[idx], m_b[idx], qc[idx], demo[idx], labels[idx]


def train_fusion_fold(
    cfg: PhaseBConfig,
    cache_arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    train_idx: list[int],
    val_idx: list[int],
    mode: FusionMode,
    seed: int,
    device: str = "cpu",
    demo_dim: int = 0,
    hparams: dict[str, Any] | None = None,
    out_ckpt: str | Path | None = None,
    active_branches: tuple[str, ...] | None = None,
    epochs_override: int | None = None,
    log_every: int = 10,
    run_label: str = "",
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    hp = hparams or {}
    fh = cfg.training.fusion_head
    epochs = int(epochs_override if epochs_override is not None else hp.get("epochs", fh.epochs))
    lr = float(hp.get("lr", fh.lr))
    wd = float(hp.get("weight_decay", fh.weight_decay))
    proj_dim = int(hp.get("proj_dim", cfg.fusion.proj_dim))
    gate_h = int(hp.get("gating_hidden_dim", cfg.fusion.gating_hidden_dim))
    dropout = float(hp.get("dropout", cfg.fusion.dropout))
    bs = int(hp.get("batch_size", fh.batch_size))

    dims = {b: int(cache_arrays[key].shape[-1]) for b, key in BRANCH_ARRAY_KEYS.items()}
    scalers = fit_fold_scalers(cache_arrays, meta_df, train_idx)
    tr_tensors = apply_scalers(cache_arrays, meta_df, train_idx, scalers, dev)
    va_tensors = apply_scalers(cache_arrays, meta_df, val_idx, scalers, dev)

    y_tr = np.asarray(meta_df.iloc[train_idx]["label"], dtype=int)
    n_pos = max(1, int(y_tr.sum()))
    n_neg = max(1, int(len(y_tr) - n_pos))
    pos_weight = torch.tensor([n_neg / n_pos], device=dev, dtype=torch.float32) if fh.pos_weight_auto else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = AdaptiveFusionNet(
        dims=dims,
        proj_dim=proj_dim,
        gating_hidden_dim=gate_h,
        dropout=dropout,
        mode=mode,
        eye_aggregation=cfg.fusion.eye_aggregation,
        demo_dim=demo_dim,
        active_branches=active_branches,
    ).to(dev)
    if model.demo_skip is not None:
        if len(np.unique(y_tr)) > 1 and tr_tensors[4].shape[1] == demo_dim:
            clf_as = LogisticRegression(
                C=cfg.baselines.tabular_age_sex.C, max_iter=1000, random_state=seed
            ).fit(tr_tensors[4].cpu().numpy(), y_tr)
            with torch.no_grad():
                model.demo_skip.weight.copy_(torch.from_numpy(clf_as.coef_.astype(np.float32)).to(dev))
                model.demo_skip.bias.copy_(torch.from_numpy(clf_as.intercept_.astype(np.float32)).to(dev))
                last = model.head[-1]
                assert isinstance(last, nn.Linear)
                last.weight.zero_()
                if last.bias is not None:
                    last.bias.zero_()
        demo_params = list(model.demo_skip.parameters())
        demo_ids = {id(p) for p in demo_params}
        vis_params = [p for p in model.parameters() if id(p) not in demo_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": demo_params, "lr": lr * 0.2, "weight_decay": 1.0e-4},
                {"params": vis_params, "lr": lr, "weight_decay": wd},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=fh.min_lr)

    best_auroc = -1.0
    best_brier = float("nan")
    best_nll = float("nan")
    best_state = None
    best_logits = np.zeros(len(val_idx), dtype=np.float64)
    best_rej = np.zeros(len(val_idx), dtype=bool)
    patience_counter = 0
    n_train = len(train_idx)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        ep_loss_sum = 0.0
        ep_n = 0
        for start in range(0, n_train, bs):
            b_idx = order[start : start + bs]
            bf, rb, mb, qc, dm, yb = _slice_batch(tr_tensors, b_idx)
            optimizer.zero_grad()
            out = model(bf, rb, mb, qc, demographics=dm if demo_dim > 0 else None)
            keep = ~out.patient_rejected
            if not bool(keep.any()):
                continue
            loss = criterion(out.logits[keep], yb[keep])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), fh.grad_clip_norm)
            optimizer.step()
            k_n = int(keep.sum().item())
            ep_loss_sum += float(loss.item()) * k_n
            ep_n += k_n
        lr_now = float(optimizer.param_groups[0]["lr"])
        train_loss = ep_loss_sum / max(1, ep_n)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vf, vr, vm, vq, vd, vy = va_tensors
            vout = model(vf, vr, vm, vq, demographics=vd if demo_dim > 0 else None)
            vkeep = ~vout.patient_rejected
            val_loss = float(criterion(vout.logits[vkeep], vy[vkeep]).item()) if bool(vkeep.any()) else float("nan")
            vl = vout.logits.cpu().numpy().astype(np.float64)
            vrj = vout.patient_rejected.cpu().numpy().astype(bool)
            y_np = vy.cpu().numpy().astype(int)
        valid = ~vrj
        if valid.sum() > 1 and len(np.unique(y_np[valid])) > 1:
            auroc = float(roc_auc_score(y_np[valid], vl[valid]))
        else:
            auroc = 0.5
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auroc": auroc, "lr": lr_now}
        )
        improved = auroc > best_auroc
        if improved:
            best_auroc = auroc
            best_state = copy.deepcopy(model.state_dict())
            best_logits = vl
            best_rej = vrj
            if valid.sum() > 0:
                vp = np.clip(1.0 / (1.0 + np.exp(-np.clip(vl[valid], -30.0, 30.0))), 1e-6, 1.0 - 1e-6)
                best_brier = float(brier_score_loss(y_np[valid], vp))
                best_nll = float(log_loss(y_np[valid], vp, labels=[0, 1]))
            patience_counter = 0
        else:
            patience_counter += 1

        early_stop = patience_counter >= fh.early_stopping_patience
        if log_every > 0 and (epoch == 1 or epoch % log_every == 0 or epoch == epochs or early_stop):
            prefix = f"[{run_label}] " if run_label else ""
            print(
                f"{prefix}ep {epoch:03d}/{epochs:03d} | tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
                f"| val_auroc={auroc:.4f} | best={best_auroc:.4f} | lr={lr_now:.2e}",
                flush=True,
            )
        if early_stop:
            break

    ckpt_str = ""
    if out_ckpt is not None:
        cp = Path(out_ckpt)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "scalers": scalers,
                "dims": dims,
                "mode": mode,
                "demo_dim": demo_dim,
                "proj_dim": proj_dim,
                "gating_hidden_dim": gate_h,
                "dropout": dropout,
                "eye_aggregation": cfg.fusion.eye_aggregation,
                "active_branches": active_branches,
                "best_val_auroc": best_auroc,
                "seed": seed,
            },
            cp,
        )
        ckpt_str = str(cp)

    return {
        "best_val_auroc": best_auroc,
        "best_val_brier": best_brier,
        "best_val_nll": best_nll,
        "val_logits": best_logits,
        "val_labels": meta_df.iloc[val_idx]["label"].to_numpy(dtype=int),
        "val_patient_ids": meta_df.iloc[val_idx]["patient_id"].astype(str).tolist(),
        "val_rejected": best_rej,
        "n_patient_rejected": int(best_rej.sum()),
        "history": history,
        "ckpt_path": ckpt_str,
    }


def run_dev_experiments(
    cfg: PhaseBConfig,
    cache_dir: str | Path,
    split_bundle: PatientSplitBundle,
    output_dir: str | Path,
    config_grid: list[dict[str, Any]] | None = None,
    modes: tuple[FusionMode, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    include_incremental_demo: bool = True,
    epochs_override: int | None = None,
    device: str = "cpu",
    show_progress: bool = True,
    log_every: int = 10,
) -> dict[str, Any]:
    grid = config_grid if config_grid is not None else [{}]
    if len(grid) > cfg.experiment.max_configs_per_family:
        raise ValueError(
            f"Config grid size {len(grid)} exceeds max_configs_per_family={cfg.experiment.max_configs_per_family}."
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    arrays, meta_df = load_feature_cache(cache_dir)
    pid_to_idx = {str(pid): i for i, pid in enumerate(meta_df["patient_id"].astype(str))}

    baseline_df = evaluate_baselines_cv(
        cache_dir=cache_dir,
        split_bundle=split_bundle,
        C_age_sex=cfg.baselines.tabular_age_sex.C,
        seed=cfg.experiment.seeds[0],
    )

    use_modes: tuple[FusionMode, ...] = modes if modes is not None else cfg.fusion.ablation_modes  # type: ignore[assignment]
    use_seeds = seeds if seeds is not None else cfg.experiment.seeds
    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    total_runs = sum(
        (2 if (include_incremental_demo and m in ("equal_weight", "branch_reliability_gating")) else 1)
        * len(grid) * len(use_seeds) * len(split_bundle.cv_folds)
        for m in use_modes
    )
    pbar = tqdm(total=total_runs, desc="Phase B Dev CV", unit="run", disable=not show_progress)

    best_entry: dict[str, Any] | None = None
    best_by_model: dict[str, tuple[float, list[str]]] = {}
    for mode in use_modes:
        demo_settings = [0, 2] if (include_incremental_demo and mode in ("equal_weight", "branch_reliability_gating")) else [0]
        for demo_dim in demo_settings:
            run_name = f"{mode}_plus_age_sex" if demo_dim > 0 else mode
            for hp_idx, hp in enumerate(grid):
                fold_aurocs: list[float] = []
                fold_briers: list[float] = []
                fold_nlls: list[float] = []
                fold_ckpts: list[str] = []
                fold_rejs: int = 0
                for seed in use_seeds:
                    for fold_idx, (tr_ids, va_ids) in sorted(split_bundle.cv_folds.items()):
                        tr_idx = [pid_to_idx[p] for p in tr_ids]
                        va_idx = [pid_to_idx[p] for p in va_ids]
                        cp = ckpt_dir / f"{run_name}_hp{hp_idx}_s{seed}_f{fold_idx}.pth"
                        res = train_fusion_fold(
                            cfg=cfg,
                            cache_arrays=arrays,
                            meta_df=meta_df,
                            train_idx=tr_idx,
                            val_idx=va_idx,
                            mode=mode,
                            seed=seed,
                            device=device,
                            demo_dim=demo_dim,
                            hparams=hp,
                            out_ckpt=cp,
                            epochs_override=epochs_override,
                            log_every=log_every,
                            run_label=f"{run_name} hp{hp_idx} s{seed} f{fold_idx}",
                        )
                        pbar.update(1)
                        fold_aurocs.append(res["best_val_auroc"])
                        fold_briers.append(res["best_val_brier"])
                        fold_nlls.append(res["best_val_nll"])
                        fold_ckpts.append(res["ckpt_path"])
                        fold_rejs += res["n_patient_rejected"]
                        for h_row in res["history"]:
                            history_rows.append(
                                {"model": run_name, "hp_idx": hp_idx, "seed": seed, "fold": fold_idx, **h_row}
                            )
                        for pid, yv, lv, rj in zip(
                            res["val_patient_ids"], res["val_labels"], res["val_logits"], res["val_rejected"]
                        ):
                            oof_rows.append(
                                {
                                    "model": run_name,
                                    "hp_idx": hp_idx,
                                    "seed": seed,
                                    "fold": fold_idx,
                                    "patient_id": pid,
                                    "label": int(yv),
                                    "logit": float(lv),
                                    "rejected": bool(rj),
                                }
                            )
                mean_auc = float(np.mean(fold_aurocs))
                row = {
                    "model": run_name,
                    "mode": mode,
                    "demo_dim": demo_dim,
                    "hp_idx": hp_idx,
                    "val_auroc_mean": mean_auc,
                    "val_auroc_std": float(np.std(fold_aurocs)),
                    "val_brier_mean": float(np.nanmean(fold_briers)),
                    "val_nll_mean": float(np.nanmean(fold_nlls)),
                    "total_patient_rejected": fold_rejs,
                    "n_runs": len(fold_aurocs),
                }
                summary_rows.append(row)
                if run_name not in best_by_model or mean_auc > best_by_model[run_name][0]:
                    best_by_model[run_name] = (mean_auc, fold_ckpts)
                if best_entry is None or mean_auc > best_entry["best_val_auroc"]:
                    best_entry = {
                        "best_model": run_name,
                        "best_mode": mode,
                        "best_demo_dim": demo_dim,
                        "best_hp_idx": hp_idx,
                        "best_hparams": hp,
                        "best_val_auroc": mean_auc,
                        "checkpoint_paths": fold_ckpts,
                        "split_mode": split_bundle.mode,
                        "split_sha256": split_bundle.sha256,
                        "dims": {b: int(arrays[key].shape[-1]) for b, key in BRANCH_ARRAY_KEYS.items()},
                    }

    pbar.close()
    summary_df = pd.concat(
        [
            baseline_df.assign(mode="baseline", demo_dim=0, hp_idx=0, total_patient_rejected=0, n_runs=len(split_bundle.cv_folds)),
            pd.DataFrame(summary_rows),
        ],
        ignore_index=True,
        sort=False,
    )
    summary_df.to_csv(out / "dev_cv_summary.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(out / "oof_predictions.csv", index=False)
    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(out / "training_history.csv", index=False)

    assert best_entry is not None
    best_entry["comparator_checkpoints"] = {name: ckpts for name, (_, ckpts) in best_by_model.items()}
    fig_dir = out / "figures"
    plot_ablation_comparison(summary_df, fig_dir / "ablation_comparison.png")
    if not hist_df.empty:
        best_hist = hist_df[
            (hist_df["model"] == best_entry["best_model"]) & (hist_df["hp_idx"] == best_entry["best_hp_idx"])
        ]
        plot_learning_curves(best_hist, fig_dir / "learning_curves.png", model_name=best_entry["best_model"])

    lock_payload = {k: v for k, v in best_entry.items() if k != "sha256"}
    sha = hashlib.sha256(json.dumps(lock_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    best_entry["sha256"] = sha
    (out / "best_dev_config.json").write_text(json.dumps(best_entry, indent=2), encoding="utf-8")
    return best_entry
