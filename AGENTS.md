# AGENTS.md — Mandatory Rules for RP01 (`fundus_research_RP01`)

All AI agents and contributors working in this repository MUST follow these rules without exception.

---

## Rule 1 — Git Safety (MANDATORY)
- **NEVER** run `git commit`, `git push`, `git tag`, force-push, or create/delete remote branches **without explicit user permission in the current turn**.
- After editing files, show a concise summary of changes and `git status --short`, then **stop and wait** for explicit confirmation before committing or pushing to GitHub.
- Verify `.gitignore` continues to exclude `dataset/`, `checkpoints/`, `outputs/`, `MAPLES-DR/`, and binary artifacts (`*.pth`, `*.joblib`, `*.zip`, `*.rar`, `*.tif`, `*.tiff`, `*.mat`, `*.docx`, `*.xlsx`).

## Rule 2 — Persistent Context (`CONTEXT.md`) (MANDATORY)
- **At the start of every session/task:** read `CONTEXT.md` first before exploring, planning, or editing code.
- **After every meaningful action** (code change, bug fix, dataset update, experiment run, architecture/method decision, or Phase gate): **immediately update `CONTEXT.md`** — keep both **Current State** and the append-only **Session Log** accurate so no context is ever lost across sessions.
- Never claim a step or experiment is complete without recording the verified command/output summary in `CONTEXT.md`.

## Rule 3 — Project Invariants & Code Standards
1. **Relative / portable paths only:** Never hardcode machine-specific absolute paths (drive-letter, home-directory, or local file-URI paths) in any tracked file. Use `Path(__file__).resolve().parent`, relative repo paths, or environment variables (e.g., `RP01_EYES_REF_DIR` for optional parity tests against the original training repo).
2. **READ-ONLY raw assets:** Never edit, rename, delete, or overwrite files inside `dataset/`, `checkpoints/`, or `MAPLES-DR/`.
3. **Zero data leakage:**
   - Never evaluate `best_patch_lesion_model.pth` on `IDRiD Train` or `RETA Train` (both share the exact 54 `IDRiD` training images).
   - Never feed ground-truth `od_mask` into `compute_region_qc`; always pass the predicted `pred_od_mask` from the `od_oc` expert (with deterministic fallback to `qc_center_blur` and `qc_od_detected = 0.0`).
   - Never feed class probabilities/logits/entropy/confidence into `ReliabilityEstimator` (enforce whitelist `qc_*`, `stab_*` AND `FORBIDDEN_TOKENS`).
   - Keep `ReliabilityEstimator` anti-overfit locks: `Ridge`-only when `n_fit < 40` (including `av` on `LES-AV`, `n=22`); `od_oc` fits `r_j` only on the 192 `MAPLES-DR` images with both OD & OC; `lesion` excludes empty-GT healthy images from fitting and logs `n_empty_gt_excluded`.
4. **Testing & minimal diffs:** Follow TDD for non-trivial logic, keep changes minimal and clean, and verify with `python -m pytest tests/ -v` before reporting completion.
5. **No guessing:** Every dataset count, tensor shape, metric, and status must come directly from running scripts/commands on real data.
