"""Patient-level paired bootstrap confidence intervals and Holm-Bonferroni correction."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def paired_bootstrap_metric(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    patient_ids: Sequence[str],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    pids = np.asarray([str(p) for p in patient_ids])

    unique_pids = np.unique(pids)
    pid_to_indices = {pid: np.where(pids == pid)[0] for pid in unique_pids}
    n_clusters = len(unique_pids)

    point_a = float(metric_fn(y, sa))
    point_b = float(metric_fn(y, sb))
    point_diff = point_a - point_b

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choice(unique_pids, size=n_clusters, replace=True)
        idx = np.concatenate([pid_to_indices[p] for p in drawn])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(float(metric_fn(y[idx], sa[idx]) - metric_fn(y[idx], sb[idx])))

    if not diffs:
        return {
            "metric_a": point_a,
            "metric_b": point_b,
            "diff": point_diff,
            "ci_low": point_diff,
            "ci_high": point_diff,
            "p_value": 1.0,
            "n_boot": 0,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(arr, alpha))
    ci_high = float(np.quantile(arr, 1.0 - alpha))
    # Two-sided paired bootstrap p-value against null diff = 0.
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "diff": point_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "n_boot": int(len(arr)),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted
