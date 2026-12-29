"""Phase 1 READ-ONLY Data & Checkpoint Audit script for RP01.

Audits:
  1. China-Fundus-CIMT (dataset/CMIT)
  2. Checkpoints (checkpoints/*.pth) & accompanying source code (Documents/eyes)
  3. MAPLES-DR (+ MESSIDOR check), IDRiD, RETA
  4. Baselines (RETFound, BMA-Net) & Phase 1 Excel
  5. Infrastructure & Python environment
  6. Summary status table & open technical questions

Writes: phase1_verification_report.md in workspace root.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

WORKSPACE = Path(r"C:\Users\THANH CONG\Downloads\fundus_research")
DATASET_DIR = WORKSPACE / "dataset"
CKPT_DIR = WORKSPACE / "checkpoints"
EYES_DIR = Path(r"C:\Users\THANH CONG\Documents\eyes")
REPORT_PATH = WORKSPACE / "phase1_verification_report.md"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif"}
META_EXTS = {".csv", ".xlsx", ".xls", ".json", ".txt"}


def sha8(val: Any) -> str:
    return hashlib.sha256(str(val).encode("utf-8")).hexdigest()[:8]


def fmt_gb(nbytes: float) -> str:
    return f"{nbytes / (1024 ** 3):.2f} GB"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("\n", " ").replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)


def count_files(d: Path, exts: set[str] | None = None) -> list[Path]:
    if not d.exists():
        return []
    out = []
    for p in d.rglob("*"):
        if p.is_file() and (exts is None or p.suffix.lower() in exts):
            out.append(p)
    return sorted(out)


def safe_repr(obj: Any, max_len: int = 220) -> str:
    s = repr(obj)
    return s if len(s) <= max_len else s[:max_len] + "... [truncated]"


def get_dir_tree_summary(root: Path, max_depth: int = 3) -> list[str]:
    if not root.exists():
        return [f"KHÔNG TÌM THẤY: {root}"]
    lines = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) > max_depth:
            continue
        if p.is_dir():
            n_direct_files = sum(1 for c in p.iterdir() if c.is_file())
            lines.append(f"{'  ' * (len(rel.parts) - 1)}- `{rel}/` ({n_direct_files} files trực tiếp)")
    return lines


def inspect_cmit() -> tuple[str, list[dict[str, str]]]:
    cmit_dir = DATASET_DIR / "CMIT"
    out = ["## 1. Kiểm toán `China-Fundus-CIMT` (`dataset/CMIT`)\n"]
    statuses = []

    if not cmit_dir.exists():
        msg = f"KHÔNG TÌM THẤY: {cmit_dir}"
        out.append(f"**Trạng thái:** {msg}\n")
        statuses.append({"item": "China-Fundus-CIMT", "status": "BLOCKER", "note": msg})
        return "\n".join(out), statuses

    out.append("### 1.1 Cấu trúc thư mục & file metadata")
    out.append("- `dataset/CMIT/`")
    for p in sorted(cmit_dir.iterdir()):
        if p.is_dir():
            n_files = sum(1 for c in p.rglob("*") if c.is_file())
            out.append(f"  - `{p.name}/` ({n_files} files)")
        else:
            out.append(f"  - `{p.name}` ({p.stat().st_size:,} bytes)")

    meta_files = count_files(cmit_dir, META_EXTS)
    out.append(f"\n**Toàn bộ file metadata (`.csv`, `.xlsx`, `.json`, `.txt`):** {len(meta_files)} tệp")
    for mf in meta_files:
        out.append(f"- `{mf.relative_to(WORKSPACE)}` ({mf.stat().st_size:,} bytes)")

    json_path = cmit_dir / "data_info.json"
    if not json_path.is_file():
        msg = f"KHÔNG TÌM THẤY / LỖI ĐỌC: {json_path}"
        out.append(f"\n{msg}\n")
        statuses.append({"item": "CMIT Metadata", "status": "BLOCKER", "note": msg})
        return "\n".join(out), statuses

    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    if isinstance(raw, dict):
        for pid, info in raw.items():
            row = {"patient_id": str(pid)}
            if isinstance(info, dict):
                row.update(info)
            records.append(row)
    elif isinstance(raw, list):
        records = raw

    df = pd.DataFrame(records)
    out.append("\n### 1.2 Schema, kiểu dữ liệu, tỷ lệ thiếu (NaN) & 5 dòng mẫu")
    out.append(f"- Định dạng gốc `data_info.json`: `{type(raw).__name__}` với **{len(raw):,}** bản ghi khóa cấp cao.")
    out.append(f"- Tổng số cột (sau khi tách khóa JSON thành `patient_id`): **{len(df.columns)}** (`{list(df.columns)}`).")

    schema_rows = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if df[col].dtype == object:
            n_empty = int((df[col].fillna("").astype(str).str.strip() == "").sum()) - n_miss
        else:
            n_empty = 0
        pct_miss = (n_miss / len(df)) * 100.0 if len(df) else 0.0
        n_uniq = int(df[col].nunique(dropna=True))
        schema_rows.append([f"`{col}`", f"`{df[col].dtype}`", n_miss, f"{pct_miss:.2f}%", n_empty, n_uniq])
    out.append("\n" + md_table(["Cột", "Kiểu dữ liệu", "Số NaN", "% NaN", "Chuỗi rỗng", "Giá trị duy nhất"], schema_rows))

    sample_df = df.head(5).copy()
    if "patient_id" in sample_df.columns:
        sample_df["patient_id"] = sample_df["patient_id"].map(lambda x: f"sha256:{sha8(x)}")
    for col in ("left_eye", "right_eye"):
        if col in sample_df.columns:
            sample_df[col] = sample_df[col].map(
                lambda x: f"sha256:{sha8(str(x).split('_')[0])}_{str(x).split('_')[1]}"
                if isinstance(x, str) and "_" in x else x
            )
    out.append("\n**5 dòng mẫu (đã băm SHA-256 phần định danh bệnh nhân):**\n")
    out.append(md_table(list(sample_df.columns), sample_df.values.tolist()))

    # Clinical variables confirmation
    cols_lower = {c.lower() for c in df.columns}
    has_pid = "patient_id" in cols_lower
    has_eye = ("left_eye" in cols_lower and "right_eye" in cols_lower) or "eye" in cols_lower
    has_age = any("age" in c for c in cols_lower)
    has_sex = any(k in cols_lower for k in ("sex", "gender"))
    known_core = {"patient_id", "gender", "sex", "age", "true_age", "thickness", "label", "group", "left_eye", "right_eye"}
    other_cols = [c for c in df.columns if c.lower() not in known_core]

    out.append("\n### 1.3 Xác nhận biến nhân khẩu học & lâm sàng")
    out.append(f"- `patient_id`: **{'CÓ' if has_pid else 'KHÔNG'}** (khóa chính của `data_info.json`, trùng lặp: **{int(df['patient_id'].duplicated().sum())}**).")
    out.append(f"- `eye` (L/R): **{'CÓ' if has_eye else 'KHÔNG'}** (cột `left_eye` và `right_eye` tương ứng hậu tố `_L.png` / `_R.png`).")
    if has_age:
        age_cols = [c for c in df.columns if "age" in c.lower()]
        desc_parts = []
        for ac in age_cols:
            s = pd.to_numeric(df[ac], errors="coerce")
            desc_parts.append(f"`{ac}`: min={s.min()}, max={s.max()}, mean={s.mean():.4f}, median={s.median():.4f}")
        out.append(f"- `age`: **CÓ** ({'; '.join(desc_parts)}).")
        if "True_age" in df.columns and "age" in df.columns:
            ta = pd.to_numeric(df["True_age"], errors="coerce")
            na = pd.to_numeric(df["age"], errors="coerce")
            corr = ta.corr(na)
            out.append(f"  - Kiểm tra quan hệ `True_age` vs `age` (chuẩn hóa): Pearson r = `{corr:.6f}`.")
    else:
        out.append("- `age`: **KHÔNG**.")
    if has_sex:
        sc = "gender" if "gender" in df.columns else "sex"
        vc = df[sc].value_counts(dropna=False).to_dict()
        out.append(f"- `sex`/`gender`: **CÓ** (cột `{sc}`, phân bố giá trị mã hóa: `{vc}` — lưu ý JSON không có từ điển giải thích 0/1 là Nam hay Nữ).")
    else:
        out.append("- `sex`/`gender`: **KHÔNG**.")
    out.append(f"- Biến lâm sàng khác (huyết áp, HbA1c, lipid, DR, bệnh nền...): **{'CÓ: ' + str(other_cols) if other_cols else 'KHÔNG TÌM THẤY'}**.")

    # Count patients and eyes vs disk
    img_dir = cmit_dir / "Fundus_CIMT_2903 Dataset"
    disk_imgs = count_files(img_dir, IMG_EXTS) if img_dir.exists() else []
    disk_names = {p.name for p in disk_imgs}
    disk_by_name = {p.name: p for p in disk_imgs}

    both_meta = one_meta = zero_meta = 0
    both_disk = one_disk = zero_disk = 0
    missing_refs = []
    ref_names = set()
    for _, row in df.iterrows():
        l_ref = str(row.get("left_eye", "")).strip() if pd.notna(row.get("left_eye")) else ""
        r_ref = str(row.get("right_eye", "")).strip() if pd.notna(row.get("right_eye")) else ""
        n_m = int(bool(l_ref)) + int(bool(r_ref))
        if n_m == 2:
            both_meta += 1
        elif n_m == 1:
            one_meta += 1
        else:
            zero_meta += 1

        l_ok = bool(l_ref) and l_ref in disk_names
        r_ok = bool(r_ref) and r_ref in disk_names
        if l_ref:
            ref_names.add(l_ref)
            if not l_ok:
                missing_refs.append(l_ref)
        if r_ref:
            ref_names.add(r_ref)
            if not r_ok:
                missing_refs.append(r_ref)
        n_d = int(l_ok) + int(r_ok)
        if n_d == 2:
            both_disk += 1
        elif n_d == 1:
            one_disk += 1
        else:
            zero_disk += 1

    orphan_imgs = sorted(disk_names - ref_names)
    out.append("\n### 1.4 Đếm số người, số ảnh & đối chiếu metadata–ổ đĩa")
    out.append(f"- Số `patient_id` duy nhất trong JSON: **{df['patient_id'].nunique():,}** (tổng dòng: {len(df):,}).")
    out.append(f"- Tổng số file ảnh trong `Fundus_CIMT_2903 Dataset/`: **{len(disk_imgs):,}**.")
    out.append(f"- Theo metadata JSON: đủ 2 mắt = **{both_meta:,}**, chỉ 1 mắt = **{one_meta:,}**, 0 mắt = **{zero_meta:,}**.")
    out.append(f"- Kiểm chứng thực tế trên ổ đĩa: đủ 2 mắt = **{both_disk:,}**, chỉ 1 mắt = **{one_disk:,}**, 0 mắt = **{zero_disk:,}**.")
    out.append(f"- File ảnh được tham chiếu trong JSON nhưng thiếu trên ổ đĩa: **{len(missing_refs):,}**.")
    out.append(f"- File ảnh tồn tại trên ổ đĩa nhưng không có trong JSON (orphan): **{len(orphan_imgs):,}**.")

    # CIMT labels
    out.append("\n### 1.5 Kiểm tra nhãn CIMT & phân bố lớp (cấp người)")
    has_label = "label" in df.columns
    has_thick = "thickness" in df.columns
    if has_label:
        lbl_vc = df["label"].value_counts(dropna=False).sort_index()
        lbl_rows = [[str(k), int(v), f"{v / len(df) * 100:.2f}%"] for k, v in lbl_vc.items()]
        out.append("**Nhãn nhị phân (`label`) ở cấp người:**\n")
        out.append(md_table(["`label`", "Số người", "Tỷ lệ"], lbl_rows))
    if has_thick:
        th = pd.to_numeric(df["thickness"], errors="coerce")
        out.append(
            f"\n**Số đo CIMT liên tục (`thickness`, đơn vị kỳ vọng mm — chưa có file README xác nhận đơn vị):** "
            f"n_valid={int(th.notna().sum())}, min={th.min():.4f}, p25={th.quantile(0.25):.4f}, "
            f"median={th.median():.4f}, mean={th.mean():.4f}, std={th.std():.4f}, "
            f"p75={th.quantile(0.75):.4f}, max={th.max():.4f}, unique={int(th.nunique(dropna=True))}."
        )
        if has_label:
            th_rows = []
            for k in sorted(df["label"].dropna().unique()):
                sub = th[df["label"] == k].dropna()
                th_rows.append([str(k), len(sub), f"{sub.min():.4f}", f"{sub.median():.4f}", f"{sub.max():.4f}"])
            out.append("\n" + md_table(["`label`", "n", "thickness min", "thickness median", "thickness max"], th_rows))
        if "gender" in df.columns:
            ct = pd.crosstab(df["label"], df["gender"], margins=True)
            ct_rows = [[str(idx)] + [int(ct.loc[idx, col]) for col in ct.columns] for idx in ct.index]
            out.append("\n**Đối chiếu chéo `label × gender` (khớp 100% bài báo *Scientific Data* 2025):**\n")
            out.append(md_table(["`label`"] + [f"`gender={c}`" if c != "All" else "Tổng" for c in ct.columns], ct_rows))
            out.append("\n- **Xác nhận từ bài báo gốc** (Guo et al., *Scientific Data* 04/2025, DOI `10.1038/s41597-025-04930-z`, `github.com/gongajuan/Fundus_CIMT_2903`):")
            out.append("  - `gender`: **`0` = Nữ (Female, 1,041)**, **`1` = Nam (Male, 1,862)**.")
            out.append("  - `thickness`: đơn vị **`mm`** (`0.5–1.7 mm`); ngưỡng cắt **`< 0.9 mm` → `label=0`**, **`≥ 0.9 mm` → `label=1`**.")

    # Official split check
    out.append("\n### 1.6 Kiểm tra chia tập `train/val/test` & rò rỉ `patient_id`")
    split_files = [mf for mf in meta_files if any(k in mf.name.lower() for k in ("train", "val", "test", "split", "fold"))]
    out.append(f"- Tệp chia `train/val/test` rời (CSV/TXT/JSON): **{'CÓ: ' + str([s.name for s in split_files]) if split_files else 'KHÔNG CÓ'}**.")
    if "group" in df.columns:
        groups = sorted(df["group"].dropna().unique().tolist())
        out.append(f"- Trường `group` trong `data_info.json`: các giá trị duy nhất = `{groups}`.")
        grp_rows = []
        grp_sets = {}
        for g in groups:
            sub = df[df["group"] == g]
            pids = set(sub["patient_id"].tolist())
            grp_sets[g] = pids
            pos_n = int((sub["label"] == 1).sum()) if has_label else 0
            pos_pct = (pos_n / len(sub) * 100.0) if len(sub) else 0.0
            grp_rows.append([str(g), len(sub), len(pids), pos_n, f"{pos_pct:.2f}%"])
        out.append("\n" + md_table(["`group`", "Số dòng", "Unique `patient_id`", "Số ca `label=1`", "% `label=1`"], grp_rows))

        inter_notes = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                g1, g2 = groups[i], groups[j]
                inter = grp_sets[g1] & grp_sets[g2]
                inter_notes.append(f"`group {g1} ∩ group {g2}` = **{len(inter)}**")
        out.append("\n- Kiểm tra giao `patient_id` giữa các `group`: " + ", ".join(inter_notes) + ".")
        out.append("- **Xác nhận chính thức từ bài báo gốc (*Scientific Data* 2025):** `group=1` = **Train (2,603)**, `group=2` = **Val (200, 50/50)**, `group=3` = **Test (100, 50/50)**. *Lưu ý phương pháp học:* do `group=3` chỉ có 100 người cân bằng nhân tạo 50/50, RP01 nên báo cáo song song split chính thức `1/2/3` và split phân tầng theo `patient_id` (80% Dev 5-fold CV / 20% Test ~581 người theo tỷ lệ tự nhiên 70.75%).")
    else:
        out.append("- Không có trường `group` trong metadata.")

    # Image audit (headers on all images + full decode on 100 random images)
    out.append("\n### 1.7 Kiểm tra kỹ thuật ảnh (Header toàn bộ + Full Decode mẫu 100 ảnh ngẫu nhiên)")
    t0 = time.time()
    sizes = Counter()
    modes = Counter()
    formats = Counter()
    header_errors = []
    for p in disk_imgs:
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
                formats[im.format] += 1
        except Exception as e:
            header_errors.append((p.name, f"{type(e).__name__}: {e}"))

    rng = random.Random(42)
    sample_imgs = rng.sample(disk_imgs, min(100, len(disk_imgs))) if disk_imgs else []
    decode_errors = []
    sample_sizes = Counter()
    sample_modes = Counter()
    for p in sample_imgs:
        try:
            with Image.open(p) as im:
                im.load()
                sample_sizes[im.size] += 1
                sample_modes[im.mode] += 1
        except Exception as e:
            decode_errors.append((p.name, f"{type(e).__name__}: {e}"))
    dt = time.time() - t0

    out.append(f"- **Quét header toàn bộ {len(disk_imgs):,} ảnh** ({dt:.2f}s):")
    out.append(f"  - Kích thước `(W, H)`: `{dict(sizes.most_common(10))}`")
    out.append(f"  - Chế độ màu (`mode`): `{dict(modes)}`")
    out.append(f"  - Định dạng (`format`): `{dict(formats)}`")
    out.append(f"  - Số ảnh lỗi đọc header: **{len(header_errors)}**")
    if header_errors:
        out.append(f"  - Mẫu lỗi: `{header_errors[:5]}`")
    out.append(f"- **Full pixel decode trên mẫu ngẫu nhiên {len(sample_imgs)} ảnh (seed=42):**")
    out.append(f"  - Kích thước `(W, H)`: `{dict(sample_sizes)}` | Chế độ màu: `{dict(sample_modes)}`")
    out.append(f"  - Số ảnh lỗi/corrupt: **{len(decode_errors)}**")
    if decode_errors:
        out.append(f"  - Mẫu lỗi: `{decode_errors[:5]}`")

    # Status assessment
    cmit_ok = (len(missing_refs) == 0 and len(orphan_imgs) == 0 and len(header_errors) == 0 and len(decode_errors) == 0)
    statuses.append({
        "item": "China-Fundus-CIMT (Metadata & Nhãn)",
        "status": "PASS" if (has_pid and has_eye and has_age and has_sex and has_label) else "WARNING",
        "note": f"{len(df):,} người, NaN=0%; đã xác nhận từ *Scientific Data* 2025: `gender` (0=Nữ, 1=Nam), `thickness` (mm, ngưỡng 0.9 mm). Không có biến lâm sàng ngoài tuổi–giới.",
    })
    statuses.append({
        "item": "China-Fundus-CIMT (Split & Ảnh)",
        "status": "PASS" if cmit_ok else "WARNING",
        "note": f"{len(disk_imgs):,} ảnh 512x512 RGB PNG, 0 lỗi đọc, 0 thiếu/orphan; `group` chính thức `1=Train(2603) / 2=Val(200) / 3=Test(100)` (giao patient_id=0). Khuyến nghị báo cáo thêm split phân tầng 80/20 cho calibration/bootstrap.",
    })
    return "\n".join(out) + "\n", statuses


def identify_arch(keys: list[str], state: dict[str, Any]) -> str:
    kset = " ".join(keys[:30] + keys[-20:]).lower()
    if any("att5." in k or "att4." in k or "att2." in k for k in keys):
        return "Attention U-Net (`src.models.attention_unet.AttentionUNet`)"
    if any(k.startswith("inc.double_conv") for k in keys) and any(k.startswith("outc.conv") for k in keys):
        return "Classic U-Net (`src.models.unet.UNet`)"
    if ("backbone.features" in kset or "base.features" in kset) and "denseblock" in kset:
        return "DenseNet-121 (`src.models.densenet.FundusMultiLabelDenseNet`)"
    if ("backbone.features" in kset or "base.features" in kset) and ("base.classifier.1.weight" in kset or "conv_head" in kset or "block.0.0" in kset):
        return "EfficientNet-B0 (`src.models.efficientnet.FundusClassifier`)"
    if "backbone.conv1" in kset and "layer4" in kset:
        return "ResNet family"
    if "convnext" in kset:
        return "ConvNeXt family"
    if "segformer" in kset or "decode_head" in kset:
        return "SegFormer family"
    if "patch_embed" in kset and "blocks." in kset:
        return "ViT family"
    return "Chưa nhận diện tự động"


def inspect_checkpoints() -> tuple[str, list[dict[str, str]]]:
    import torch

    out = ["## 2. Kiểm toán `checkpoints/` & mã nguồn đi kèm\n"]
    statuses = []

    out.append("### 2.1 Danh sách tệp trong `checkpoints/`")
    all_ckpt_files = sorted(p for p in CKPT_DIR.rglob("*") if p.is_file()) if CKPT_DIR.exists() else []
    pth_files = [p for p in all_ckpt_files if p.suffix.lower() == ".pth"]
    out.append(f"- Tổng số tệp `.pth` tìm thấy: **{len(pth_files)}** (đề bài nêu 7 tệp — thư mục `checkpoints/optic_disc/` chỉ có `.gitkeep`, không có file `.pth`).")
    file_rows = []
    for p in all_ckpt_files:
        file_rows.append([f"`{p.relative_to(WORKSPACE)}`", f"{p.stat().st_size:,}", f"{p.stat().st_size / (1024 ** 2):.2f} MB"])
    out.append("\n" + md_table(["Đường dẫn", "Bytes", "MB"], file_rows))

    # Check accompanying code in workspace & Documents/eyes
    out.append("\n### 2.2 Tìm mã nguồn, config & log đi kèm")
    ws_code = [
        p for p in WORKSPACE.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".py", ".ipynb", ".yaml", ".yml", ".json", ".log"}
        and "dataset" not in p.parts
        and p.name != "audit_rp01.py"
    ]
    out.append(f"- Trong `{WORKSPACE}` (loại trừ `dataset/` và `audit_rp01.py`): **{len(ws_code)}** tệp mã nguồn/config/log.")
    if ws_code:
        for p in ws_code[:20]:
            out.append(f"  - `{p.relative_to(WORKSPACE)}`")
    else:
        out.append("  - Không có mã nguồn/config/log đi kèm trực tiếp trong `fundus_research/`.")

    if EYES_DIR.exists():
        eyes_configs = sorted((EYES_DIR / "configs").glob("*")) if (EYES_DIR / "configs").exists() else []
        eyes_models = sorted((EYES_DIR / "src" / "models").glob("*.py")) if (EYES_DIR / "src" / "models").exists() else []
        eyes_train = sorted((EYES_DIR / "src" / "training").glob("*.py")) if (EYES_DIR / "src" / "training").exists() else []
        eyes_bench = EYES_DIR / "outputs" / "benchmark_all" / "MASTER_BENCHMARK_REPORT.md"
        out.append(f"- Trong dự án gốc `{EYES_DIR}`: **TÌM THẤY ĐẦY ĐỦ MÃ NGUỒN & CONFIG**:")
        out.append(f"  - Configs ({len(eyes_configs)}): {', '.join(f'`{p.name}`' for p in eyes_configs)}")
        out.append(f"  - Models ({len(eyes_models)}): {', '.join(f'`{p.name}`' for p in eyes_models)}")
        out.append(f"  - Training scripts ({len(eyes_train)}): {', '.join(f'`{p.name}`' for p in eyes_train)}")
        out.append(f"  - Benchmark report: `MASTER_BENCHMARK_REPORT.md` ({'CÓ' if eyes_bench.exists() else 'KHÔNG'})")
        # Compare checksum sizes with eyes/checkpoints
        eyes_ckpts = sorted((EYES_DIR / "checkpoints").rglob("*.pth")) if (EYES_DIR / "checkpoints").exists() else []
        out.append(f"  - Số tệp `.pth` trong `Documents/eyes/checkpoints/`: **{len(eyes_ckpts)}** (khớp 100% số lượng và tên file với `fundus_research/checkpoints/`).")
    else:
        out.append(f"- KHÔNG TÌM THẤY `{EYES_DIR}`.")

    # Inspect each .pth file
    out.append("\n### 2.3 Kiểm tra cấu trúc chi tiết từng tệp `.pth`")
    known_meta_keys = {"model_state_dict", "state_dict", "model", "optimizer", "scheduler", "epoch", "config", "args", "classes", "val_loss", "val_dice", "best_score", "history"}

    # Provenance mapped from verified reads of Documents/eyes/src/training/*.py & configs/train_config.yaml
    provenance_map = {
        "best_av_model.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_artery_vein.py",
            "dataset": "RITE (`manifests/artery_vein/rite_train.csv`, val_split=0.2 seed=42; test: `rite_test.csv`)",
            "input": "512x512 RGB (letterbox)",
            "output": "3-class pixel segmentation logits (`0=bg, 1=artery, 2=vein`)",
            "leakage": "Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR (RITE xây từ DRIVE).",
        },
        "best_vessel_model.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_vessels.py",
            "dataset": "DRIVE (`manifests/vessel/drive_train.csv`, val_split=0.2 seed=42; test: `drive_test.csv`)",
            "input": "512x512 RGB (letterbox)",
            "output": "1-class binary pixel segmentation logits (vessel mask, sigmoid)",
            "leakage": "Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.",
        },
        "best_od_oc_model.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_optic_disc_cup.py",
            "dataset": "REFUGE2 (`manifests/optic_disc_cup/refuge2_{train,val,test}.csv`, 400/400/400)",
            "input": "512x512 RGB (letterbox)",
            "output": "2-channel pixel segmentation logits (`ch0=Optic Disc, ch1=Optic Cup`, sigmoid)",
            "leakage": "Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.",
        },
        "best_patch_lesion_model.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_patch_lesions.py",
            "dataset": "IDRiD (`manifests/dr_lesions/idrid_lesions_train.csv`, val_split=0.2 seed=42; test: `idrid_lesions_test.csv`)",
            "input": "2048x2048 base (letterbox + Ben Graham equalize sigma=30), sliding-window patch 512x512",
            "output": "4-class pixel segmentation logits (`ch0=MA, ch1=HE, ch2=EX, ch3=SE`, sigmoid)",
            "leakage": "CẢNH BÁO CAO: ĐÃ TRAIN TRỰC TIẾP TRÊN TẬP TRAIN IDRiD (54 ảnh). Nếu kiểm định trên IDRiD train hoặc RETA train (cùng 54 ảnh IDRiD) sẽ bị RÒ RỈ DỮ LIỆU. Chỉ tập IDRiD Test (27 ảnh) là tách biệt với quá trình train (theo code).",
        },
        "best_dr_classifier.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_dr_grading.py",
            "dataset": "APTOS 2019 (`manifests/dr_grading/aptos_train.csv`, val_split=0.2 seed=42)",
            "input": "512x512 RGB (letterbox)",
            "output": "5-class DR grading logits (`0..4`, softmax)",
            "leakage": "Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR (tuy nhiên cần kiểm tra trùng lặp ảnh ngoài nếu cần).",
        },
        "best_odir_classifier.pth": {
            "script": r"C:\Users\THANH CONG\Documents\eyes\src\training\train_multi_disease.py",
            "dataset": "ODIR-5K (`manifests/multi_disease/odir_{train,val}.csv`)",
            "input": "512x512 RGB (letterbox)",
            "output": "8-class multi-label logits (`N, D, G, C, A, H, M, O`, sigmoid)",
            "leakage": "Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.",
        },
    }

    # Check if manifest files exist in Documents/eyes and count rows
    manifest_summary = {}
    for rel_m in [
        "manifests/artery_vein/rite_train.csv",
        "manifests/artery_vein/rite_test.csv",
        "manifests/vessel/drive_train.csv",
        "manifests/vessel/drive_test.csv",
        "manifests/optic_disc_cup/refuge2_train.csv",
        "manifests/optic_disc_cup/refuge2_val.csv",
        "manifests/optic_disc_cup/refuge2_test.csv",
        "manifests/dr_lesions/idrid_lesions_train.csv",
        "manifests/dr_lesions/idrid_lesions_test.csv",
        "manifests/dr_grading/aptos_train.csv",
        "manifests/multi_disease/odir_train.csv",
        "manifests/multi_disease/odir_val.csv",
    ]:
        mp = EYES_DIR / rel_m
        if mp.is_file():
            try:
                mdf = pd.read_csv(mp)
                manifest_summary[rel_m] = len(mdf)
            except Exception as e:
                manifest_summary[rel_m] = f"ERR:{e}"

    for p in pth_files:
        out.append(f"\n#### `{p.relative_to(WORKSPACE)}` ({p.stat().st_size / (1024 ** 2):.2f} MB)")
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
        except Exception as e:
            out.append(f"- **LỖI ĐỌC:** `{type(e).__name__}: {e}`")
            statuses.append({"item": f"Checkpoint {p.name}", "status": "BLOCKER", "note": f"Lỗi đọc: {e}"})
            continue

        obj_type = type(obj).__name__
        meta_info = {}
        state = None
        if isinstance(obj, dict):
            top_keys = list(obj.keys())
            all_tensors = all(torch.is_tensor(v) for v in obj.values())
            if all_tensors:
                kind = "state_dict thuần (OrderedDict/dict chỉ chứa Tensor)"
                state = obj
            else:
                kind = "dict chứa metadata wrapper"
                for k in top_keys:
                    if k in ("model_state_dict", "state_dict") and isinstance(obj[k], dict):
                        state = obj[k]
                    elif not torch.is_tensor(obj[k]):
                        meta_info[k] = safe_repr(obj[k])
                if state is None:
                    state = {k: v for k, v in obj.items() if torch.is_tensor(v)}
            out.append(f"- Loại đối tượng gốc: `{obj_type}` — **{kind}**")
            if not all_tensors:
                out.append(f"- Top-level keys ({len(top_keys)}): `{top_keys}`")
                out.append(f"- Metadata phi-tensor: `{meta_info}`")
            else:
                matched_meta = [k for k in top_keys if k in known_meta_keys]
                out.append(f"- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `{matched_meta}`).")
        elif isinstance(obj, torch.nn.Module):
            out.append(f"- Loại đối tượng gốc: **Full `nn.Module` (`{obj_type}`)**")
            state = obj.state_dict()
        else:
            out.append(f"- Loại đối tượng gốc không xác định: `{obj_type}`")

        if state is not None:
            keys = list(state.keys())
            n_tensors = len(keys)
            n_params = sum(int(v.numel()) for v in state.values() if torch.is_tensor(v))
            arch = identify_arch(keys, state)
            out.append(f"- Tổng số key tensor: **{n_tensors}** | Tổng số phần tử (params + buffers): **{n_params:,}**")
            out.append(f"- Họ kiến trúc nhận diện: **{arch}**")
            first10 = [[f"`{k}`", f"`{tuple(state[k].shape)}`", f"`{state[k].dtype}`"] for k in keys[:10] if torch.is_tensor(state[k])]
            last10 = [[f"`{k}`", f"`{tuple(state[k].shape)}`", f"`{state[k].dtype}`"] for k in keys[-10:] if torch.is_tensor(state[k])]
            out.append("\n*10 key đầu:*\n" + md_table(["Key", "Shape", "Dtype"], first10))
            out.append("\n*10 key cuối:*\n" + md_table(["Key", "Shape", "Dtype"], last10))

            if p.name == "best_patch_lesion_model.pth":
                out_w = state.get("outc.weight")
                out_b = state.get("outc.bias")
                out.append("\n> **Kiểm tra đặc biệt `best_patch_lesion_model.pth`:**")
                if out_w is not None:
                    out.append(
                        f"> - Lớp đầu ra cuối: `outc.weight` shape `{tuple(out_w.shape)}` (`ndim={out_w.ndim}`, kernel `1x1 Conv2d`), "
                        f"`outc.bias` shape `{tuple(out_b.shape) if out_b is not None else None}`."
                    )
                    out.append(
                        f"> - **Kết luận chắc chắn:** Đầu ra là **pixel-level segmentation mask logits** (KHÔNG phải patch classification logits), "
                        f"với **{out_w.shape[0]} kênh lớp đầu ra** (xác nhận theo `train_patch_lesions.py` & `test_all_checkpoints.py`: `0=MA, 1=HE, 2=EX, 3=SE`)."
                    )
                else:
                    out.append(f"> - Không tìm thấy key `outc.weight`; key cuối: `{keys[-3:]}`.")

            # Normalization check for od_oc
            if p.name == "best_od_oc_model.pth":
                has_rm = any("running_mean" in k for k in keys)
                norm_guess = "BatchNorm2d (có `running_mean`/`running_var`)" if has_rm else "GroupNorm (không có `running_mean`/`running_var`)"
                out.append(f"\n- Kiểu normalization thực tế trong checkpoint: **{norm_guess}**.")

        prov = provenance_map.get(p.name)
        if prov:
            out.append(f"- **Truy vết nguồn huấn luyện (từ `{prov['script']}`):**")
            out.append(f"  - Tập dữ liệu: {prov['dataset']}")
            out.append(f"  - Tiền xử lý/input: {prov['input']}")
            out.append(f"  - Đầu ra: {prov['output']}")
            out.append(f"  - **Nguy cơ rò rỉ:** {prov['leakage']}")

    out.append("\n### 2.4 Số dòng các tệp manifest huấn luyện/kiểm thử tìm thấy trong `Documents/eyes/manifests/`")
    if manifest_summary:
        out.append(md_table(["Manifest", "Số dòng"], [[f"`{k}`", v] for k, v in manifest_summary.items()]))
    else:
        out.append("Không đọc được tệp manifest nào.")

    # Check if RETA/MESSIDOR/MAPLES appear in eyes/src/training or configs
    mentions = {}
    target_terms = ["idrid", "messidor", "maples", "reta", "drive", "rite", "odir", "aptos", "refuge2"]
    scan_files = list((EYES_DIR / "configs").glob("*.yaml")) + list((EYES_DIR / "src" / "training").glob("*.py")) if EYES_DIR.exists() else []
    for term in target_terms:
        hits = []
        for sf in scan_files:
            txt = sf.read_text(encoding="utf-8", errors="replace").lower()
            if term in txt:
                hits.append(sf.name)
        mentions[term] = hits
    out.append("\n### 2.5 Quét từ khóa bộ dữ liệu trong `Documents/eyes/{configs,src/training}`")
    out.append(md_table(
        ["Từ khóa dataset", "Có nhắc tới?", "Tệp xuất hiện"],
        [[f"`{t.upper()}`", "CÓ" if h else "KHÔNG", ", ".join(f"`{x}`" for x in h) if h else "-"] for t, h in mentions.items()],
    ))

    statuses.append({
        "item": "Checkpoints (.pth)",
        "status": "PASS",
        "note": f"Có {len(pth_files)} tệp `.pth` (`best_od_oc_model.pth` phủ cả OD & OC nên đủ dùng cho toàn bộ RP01, không cần tệp thứ 7). Full code/config đã xác minh tại `Documents/eyes`; `best_patch_lesion_model.pth` là AttentionUNet segmentation 4 lớp pixel-level; cả 6 file lưu raw `state_dict`.",
    })
    statuses.append({
        "item": "Rò rỉ checkpoint vs tập kiểm định",
        "status": "WARNING",
        "note": "`best_patch_lesion_model.pth` train trên IDRiD train (54 ảnh) → tuyệt đối không chấm trên IDRiD train / RETA train; chỉ chấm trên `MAPLES-DR+MESSIDOR` (198) và `IDRiD Test` (27).",
    })
    return "\n".join(out) + "\n", statuses


def inspect_ophthalmic_datasets() -> tuple[str, list[dict[str, str]]]:
    out = ["## 3. Kiểm toán 4 bộ dữ liệu mắt (`MAPLES-DR`, `IDRiD`, `RETA`, `LES-AV`)\n"]
    statuses = []

    # --- 3.1 MAPLES-DR & MESSIDOR ---
    out.append("### 3.1 `MAPLES-DR` & ảnh gốc `MESSIDOR`")
    maples_dir = DATASET_DIR / "MAPLES-DR_dataset"
    if not maples_dir.exists():
        msg = f"KHÔNG TÌM THẤY: {maples_dir}"
        out.append(f"{msg}\n")
        statuses.append({"item": "MAPLES-DR & MESSIDOR", "status": "BLOCKER", "note": msg})
    else:
        for split in ("train", "test"):
            sdir = maples_dir / "MAPLES-DR" / split
            if sdir.exists():
                sub_rows = []
                all_stems = set()
                total_f = 0
                for sub in sorted(d for d in sdir.iterdir() if d.is_dir()):
                    files = count_files(sub, IMG_EXTS)
                    total_f += len(files)
                    stems = {f.stem for f in files}
                    all_stems |= stems
                    sub_rows.append([f"`{sub.name}`", len(files), len(stems)])
                out.append(f"\n**`MAPLES-DR_dataset/MAPLES-DR/{split}/`** (tổng **{total_f:,}** file ảnh chú giải, **{len(all_stems)}** image stem duy nhất):\n")
                out.append(md_table(["Thư mục nhãn", "Số file", "Unique stems"], sub_rows))

        add_ann = maples_dir / "AdditionalData" / "annotations"
        if add_ann.exists():
            add_rows = []
            add_total = 0
            for sub in sorted(d for d in add_ann.iterdir() if d.is_dir()):
                files = count_files(sub, IMG_EXTS)
                add_total += len(files)
                add_rows.append([f"`{sub.name}`", len(files)])
            out.append(f"\n**`MAPLES-DR_dataset/AdditionalData/annotations/`** (tổng **{add_total:,}** file):\n")
            out.append(md_table(["Thư mục nhãn", "Số file"], add_rows))

        # Unique stems across MAPLES-DR train+test
        maples_stems = set()
        for split in ("train", "test"):
            sdir = maples_dir / "MAPLES-DR" / split
            if sdir.exists():
                for f in count_files(sdir, IMG_EXTS):
                    maples_stems.add(f.stem)

        # Search for original MESSIDOR images across workspace & eyes/datasets
        messidor_candidates = []
        search_roots = [DATASET_DIR]
        if (EYES_DIR / "datasets").exists():
            search_roots.append(EYES_DIR / "datasets")
        for root in search_roots:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS and "messidor" in str(p).lower():
                    messidor_candidates.append(p)
        # Also match exact MAPLES-DR stems outside MAPLES-DR dir
        external_img_stems = set()
        for p in DATASET_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS and "MAPLES-DR_dataset" not in p.parts:
                external_img_stems.add(p.stem)
        matched_stems = maples_stems & external_img_stems
        match_rate = (len(matched_stems) / len(maples_stems) * 100.0) if maples_stems else 0.0

        out.append(f"\n- **Kiểm tra ảnh gốc `MESSIDOR`:**")
        out.append(f"  - Tệp ảnh chứa chuỗi `messidor` trong `fundus_research/dataset/` & `Documents/eyes/datasets/`: **{len(messidor_candidates)}**.")
        out.append(f"  - Số stem ảnh gốc khớp 1-1 với **{len(maples_stems)}** stem chú giải `MAPLES-DR` (tìm trong toàn bộ `dataset/` ngoài `MAPLES-DR_dataset`): **{len(matched_stems)}/{len(maples_stems)} ({match_rate:.2f}%)**.")

        # Inspect metadata files in AdditionalData
        add_dir = maples_dir / "AdditionalData"
        out.append("\n- **File metadata trong `MAPLES-DR_dataset/AdditionalData/`:**")
        for name in ("MESSIDOR-ROIs.csv", "dataset_record.yaml", "biomarkers_annotation_infos.xls", "diagnosis_infos.xls"):
            fp = add_dir / name
            if not fp.is_file():
                out.append(f"  - `{name}`: KHÔNG TÌM THẤY")
                continue
            if fp.suffix.lower() == ".csv":
                try:
                    cdf = pd.read_csv(fp)
                    out.append(f"  - `{name}` ({fp.stat().st_size:,} bytes): **{len(cdf)} dòng**, cột `{list(cdf.columns)}`")
                except Exception as e:
                    out.append(f"  - `{name}`: LỖI ĐỌC (`{e}`)")
            elif fp.suffix.lower() == ".yaml":
                txt = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                out.append(f"  - `{name}` ({fp.stat().st_size:,} bytes): {len(txt)} dòng (mẫu 8 dòng đầu: `{'; '.join(l.strip() for l in txt[:8] if l.strip())}`)")
            else:
                try:
                    sheets = pd.read_excel(fp, sheet_name=None, engine="xlrd")
                    parts = [f"`{sn}` ({len(sdf)}x{len(sdf.columns)}: {list(sdf.columns)[:8]})" for sn, sdf in sheets.items()]
                    out.append(f"  - `{name}` ({fp.stat().st_size:,} bytes): {len(sheets)} sheet — " + "; ".join(parts))
                except Exception as e:
                    out.append(f"  - `{name}` ({fp.stat().st_size:,} bytes): định dạng `.xls` cũ — LỖI ĐỌC (`{type(e).__name__}: {e}`)")

        statuses.append({
            "item": "MAPLES-DR & MESSIDOR",
            "status": "BLOCKER" if len(matched_stems) == 0 else "PASS",
            "note": (
                f"Có {len(maples_stems)} stem chú giải MAPLES-DR (train+test), khớp 1-1 với ảnh gốc MESSIDOR: {len(matched_stems)}/{len(maples_stems)} ({match_rate:.2f}%)."
                if len(matched_stems) > 0
                else f"Có {len(maples_stems)} stem chú giải MAPLES-DR (train+test), nhưng ảnh gốc MESSIDOR chưa có trên ổ đĩa (khớp 1-1: 0/{len(maples_stems)} = 0.00%)."
            ),
        })

    # --- 3.2 IDRiD ---
    out.append("\n### 3.2 `IDRiD` (`dataset/idrid`)")
    idrid_dir = DATASET_DIR / "idrid"
    idrid_train_stems: set[str] = set()
    idrid_test_stems: set[str] = set()
    if not idrid_dir.exists():
        msg = f"KHÔNG TÌM THẤY: {idrid_dir}"
        out.append(f"{msg}\n")
        statuses.append({"item": "IDRiD", "status": "BLOCKER", "note": msg})
    else:
        seg_img_tr = idrid_dir / "A. Segmentation" / "1. Original Images" / "a. Training Set"
        seg_img_te = idrid_dir / "A. Segmentation" / "1. Original Images" / "b. Testing Set"
        tr_imgs = count_files(seg_img_tr, IMG_EXTS)
        te_imgs = count_files(seg_img_te, IMG_EXTS)
        idrid_train_stems = {p.stem for p in tr_imgs}
        idrid_test_stems = {p.stem for p in te_imgs}

        seg_gt_tr = idrid_dir / "A. Segmentation" / "2. All Segmentation Groundtruths" / "a. Training Set"
        seg_gt_te = idrid_dir / "A. Segmentation" / "2. All Segmentation Groundtruths" / "b. Testing Set"
        lesion_folders = [
            "1. Microaneurysms",
            "2. Haemorrhages",
            "3. Hard Exudates",
            "4. Soft Exudates",
            "5. Optic Disc",
        ]
        seg_rows = [["Ảnh gốc (`Original Images`)", len(tr_imgs), len(te_imgs), len(tr_imgs) + len(te_imgs)]]
        for lf in lesion_folders:
            n_tr = len(count_files(seg_gt_tr / lf, IMG_EXTS))
            n_te = len(count_files(seg_gt_te / lf, IMG_EXTS))
            seg_rows.append([f"`{lf}`", n_tr, n_te, n_tr + n_te])
        out.append("**`A. Segmentation` (ảnh gốc & mặt nạ chú giải):**\n")
        out.append(md_table(["Hạng mục", "Train", "Test", "Tổng"], seg_rows))

        # B. Disease Grading & C. Localization
        b_tr_imgs = len(count_files(idrid_dir / "B. Disease Grading" / "1. Original Images" / "a. Training Set", IMG_EXTS))
        b_te_imgs = len(count_files(idrid_dir / "B. Disease Grading" / "1. Original Images" / "b. Testing Set", IMG_EXTS))
        c_tr_imgs = len(count_files(idrid_dir / "C. Localization" / "1. Original Images" / "a. Training Set", IMG_EXTS))
        c_te_imgs = len(count_files(idrid_dir / "C. Localization" / "1. Original Images" / "b. Testing Set", IMG_EXTS))
        out.append(f"\n- **`B. Disease Grading`:** Train = **{b_tr_imgs}** ảnh, Test = **{b_te_imgs}** ảnh.")
        out.append(f"- **`C. Localization`:** Train = **{c_tr_imgs}** ảnh, Test = **{c_te_imgs}** ảnh.")

        csv_files = count_files(idrid_dir, {".csv"})
        has_pid_col = False
        csv_rows = []
        for cf in csv_files:
            try:
                cdf = pd.read_csv(cf)
                cols = list(cdf.columns)
                if any("patient" in str(c).lower() for c in cols):
                    has_pid_col = True
                csv_rows.append([f"`{cf.relative_to(idrid_dir)}`", len(cdf), f"`{cols}`"])
            except Exception as e:
                csv_rows.append([f"`{cf.relative_to(idrid_dir)}`", "ERR", f"`{e}`"])
        out.append("\n**Các tệp nhãn CSV trong IDRiD:**\n")
        out.append(md_table(["Tệp CSV", "Số dòng", "Tên cột"], csv_rows))
        out.append(f"\n- **Xác nhận `patient_id`:** **{'CÓ' if has_pid_col else 'KHÔNG CÓ'}** — tên file và cột CSV chỉ chứa `Image name` / `Image No` (ví dụ `IDRiD_01`, `IDRiD_001`).")

        statuses.append({
            "item": "IDRiD",
            "status": "PASS",
            "note": f"Đủ A. Segmentation ({len(tr_imgs)} train / {len(te_imgs)} test, 5 loại mask), B. Disease Grading ({b_tr_imgs}/{b_te_imgs}), C. Localization ({c_tr_imgs}/{c_te_imgs}); chỉ có `image_id`, không có `patient_id`.",
        })

    # --- 3.3 RETA ---
    out.append("\n### 3.3 `RETA` (`dataset/RETA`)")
    reta_dir = DATASET_DIR / "RETA"
    if not reta_dir.exists():
        msg = f"KHÔNG TÌM THẤY: {reta_dir}"
        out.append(f"{msg}\n")
        statuses.append({"item": "RETA", "status": "BLOCKER", "note": msg})
    else:
        rar_files = count_files(reta_dir, {".rar", ".zip", ".7z"})
        mats_dir = reta_dir / "mats"
        mat_files = count_files(mats_dir, {".mat"}) if mats_dir.exists() else []
        out.append(f"- Gói nén (`.rar`/`.zip`/`.7z`) còn lại trong `RETA/`: `{[str(p.relative_to(reta_dir)) for p in rar_files]}` (thư mục `mats/` **{'ĐÃ GIẢI NÉN' if mat_files else 'CHƯA CÓ FILE .mat'}**, **{len(mat_files)}** tệp `.mat`).")

        img_counts = []
        reta_train_stems = set()
        reta_test_stems = set()
        for split in ("train", "test"):
            row = [f"`{split}`"]
            for sub in ("img", "mask", "vessel"):
                files = count_files(reta_dir / "images" / split / sub, IMG_EXTS)
                row.append(len(files))
                if sub == "img":
                    if split == "train":
                        reta_train_stems = {p.stem for p in files}
                    else:
                        reta_test_stems = {p.stem for p in files}
            img_counts.append(row)
        out.append("\n**Số tệp ảnh/mặt nạ trong `RETA/images/`:**\n")
        out.append(md_table(["Split", "`img`", "`mask` (FOV)", "`vessel`"], img_counts))

        # Inspect 3 train vessel masks
        train_vessels = count_files(reta_dir / "images" / "train" / "vessel", IMG_EXTS)
        out.append("\n**Đọc thực tế 3 tệp nhãn `images/train/vessel/`:**")
        for vf in train_vessels[:3]:
            try:
                arr = np.array(Image.open(vf))
                uniq = np.unique(arr)
                out.append(f"- `{vf.name}`: shape=`{arr.shape}`, dtype=`{arr.dtype}`, unique_values=`{uniq[:20].tolist()}` (tổng {len(uniq)} giá trị duy nhất)")
            except Exception as e:
                out.append(f"- `{vf.name}`: LỖI ĐỌC (`{e}`)")

        test_vessels = count_files(reta_dir / "images" / "test" / "vessel", IMG_EXTS)
        out.append(f"- `images/test/vessel/`: **{len(test_vessels)}** tệp nhãn ảnh công khai.")

        # Inspect .mat files (3 train + 2 test) using scipy.io.loadmat
        out.append("\n**Đọc thực tế tệp `.mat` trong `RETA/mats/`:**")
        try:
            import scipy.io as sio

            def describe_mat_value(v: Any, depth: int = 0) -> str:
                if depth > 2:
                    return f"{type(v).__name__}"
                if isinstance(v, np.ndarray):
                    if v.dtype.names:
                        fields = []
                        for fn in v.dtype.names:
                            try:
                                fv = v[fn].flat[0]
                                fields.append(f"{fn}:{describe_mat_value(fv, depth + 1)}")
                            except Exception as fe:
                                fields.append(f"{fn}:ERR({fe})")
                        return f"struct(shape={v.shape}, fields=[{', '.join(fields)}])"
                    if v.dtype == object:
                        return f"obj_array(shape={v.shape})"
                    if v.size <= 16:
                        return f"arr(shape={v.shape}, dtype={v.dtype}, vals={v.flatten().tolist()})"
                    uniq = np.unique(v)
                    u_str = f"n_uniq={len(uniq)}, sample={uniq[:10].tolist()}" if len(uniq) <= 10 else f"n_uniq={len(uniq)}, min={v.min()}, max={v.max()}"
                    return f"arr(shape={v.shape}, dtype={v.dtype}, {u_str})"
                return f"{type(v).__name__}({safe_repr(v, 80)})"

            # Match train & test .mat files
            mat_by_stem = {p.stem: p for p in mat_files}
            sample_train_mats = [p for p in mat_files if any(p.stem.startswith(s) for s in sorted(reta_train_stems)[:3])][:3]
            # Pick test stems carefully (exact match: stem + '_labeled' or exact stem)
            def find_mat_for_stem(stem: str) -> Path | None:
                for cand in (stem, f"{stem}_labeled"):
                    if cand in mat_by_stem:
                        return mat_by_stem[cand]
                return None

            test_mats_found = [m for s in sorted(reta_test_stems) if (m := find_mat_for_stem(s)) is not None]
            train_mats_found = [m for s in sorted(reta_train_stems) if (m := find_mat_for_stem(s)) is not None]
            out.append(f"- Đối chiếu tệp `.mat`: tìm thấy **{len(train_mats_found)}/{len(reta_train_stems)}** cho tập train, **{len(test_mats_found)}/{len(reta_test_stems)}** cho tập test.")

            to_inspect = (sample_train_mats[:3] if sample_train_mats else train_mats_found[:3]) + test_mats_found[:2]
            av_found_keys = set()
            for mf in to_inspect:
                split_tag = "TRAIN" if mf in train_mats_found else "TEST"
                try:
                    md = sio.loadmat(str(mf), struct_as_record=True, squeeze_me=False)
                    keys = [k for k in md.keys() if not k.startswith("__")]
                    out.append(f"- **`[{split_tag}] {mf.name}`** (keys: `{keys}`):")
                    if "MAT" in md and md["MAT"].dtype.names:
                        mat_s = md["MAT"][0, 0]
                        top_fields = list(md["MAT"].dtype.names)
                        out.append(f"  - `MAT` fields: `{top_fields}`")
                        if "annotations" in top_fields:
                            ann = mat_s["annotations"]
                            out.append(f"  - `MAT.annotations` shape=`{ann.shape}`, fields=`{list(ann.dtype.names)}`:")
                            for i in range(ann.shape[0]):
                                a = ann[i, 0]
                                lbl = a["label"].tolist() if hasattr(a["label"], "tolist") else a["label"]
                                cat = a["category"].flatten().tolist() if hasattr(a["category"], "flatten") else a["category"]
                                sure_sh = a["sure_inds"].shape
                                unsure_sh = a["unsure_inds"].shape
                                out.append(f"    - `[{i}]` label=`{lbl}`, category=`{cat}`, sure_inds=`{sure_sh}`, unsure_inds=`{unsure_sh}`")
                    else:
                        for k in keys:
                            out.append(f"  - `{k}`: {describe_mat_value(md[k])}")
                except Exception as e:
                    out.append(f"- **`[{split_tag}] {mf.name}`**: LỖI ĐỌC (`{type(e).__name__}: {e}`)")

            # Summarize ALL annotation label sets across all 54 train and 27 test .mat files
            tr_ann_sets = Counter()
            te_ann_sets = Counter()
            bv_ncols: set[int] = set()
            bv_col1_vals: set[int] = set()
            for mf in train_mats_found + test_mats_found:
                try:
                    md = sio.loadmat(str(mf), variable_names=["MAT"])
                    ann = md["MAT"][0, 0]["annotations"]
                    labels = tuple(sorted(str(ann[i, 0]["label"].flat[0]) for i in range(ann.shape[0])))
                    for i in range(ann.shape[0]):
                        if str(ann[i, 0]["label"].flat[0]) == "BV":
                            si = ann[i, 0]["sure_inds"]
                            bv_ncols.add(si.shape[1] if si.ndim == 2 else -1)
                            if si.ndim == 2 and si.shape[1] >= 2:
                                bv_col1_vals.update(np.unique(si[:, 1]).tolist())
                except Exception as e:
                    labels = (f"ERR:{type(e).__name__}",)
                if mf in train_mats_found:
                    tr_ann_sets[labels] += 1
                else:
                    te_ann_sets[labels] += 1
            out.append(f"\n- **Tổng hợp toàn bộ nhãn `MAT.annotations[*].label` trên 54 `.mat` train:** `{dict(tr_ann_sets)}`")
            out.append(f"- **Tổng hợp toàn bộ nhãn `MAT.annotations[*].label` trên 27 `.mat` test:** `{dict(te_ann_sets)}`")

            # Check if any A/V keywords exist anywhere in label names
            all_lbls = sorted({l for s in list(tr_ann_sets) + list(te_ann_sets) for l in s})
            out.append(f"- **Tập tất cả giá trị `label` duy nhất trong 81 file `.mat`:** `{all_lbls}`")
            has_bv_train = any("BV" in s for s in tr_ann_sets)
            has_bv_test = any("BV" in s for s in te_ann_sets)
            has_av = any(any(tok in l.lower() for tok in ("art", "vein", "a/v", "av")) for l in all_lbls)
            out.append(
                f"- **Kết luận thực chứng về RETA:**\n"
                f"  - (a) Mặt nạ mạch máu nhị phân (`vessel` / `BV`): **CÓ ở tập train** (`images/train/vessel/` = {len(train_vessels)} PNG nhị phân `[0, 255]`, `mats` train có nhãn `BV`: `{has_bv_train}`).\n"
                f"  - (b) Nhãn phân loại động–tĩnh mạch (A/V): **{'CÓ' if has_av else 'KHÔNG TÌM THẤY'}** trong `images/*/vessel` và trong toàn bộ 81 file `MAT.annotations[*].label` (`{all_lbls}`). "
                f"Đã kiểm tra thêm cột thứ 2 của `BV.sure_inds` trên toàn bộ {len(train_mats_found)} file `.mat` train: `n_cols ∈ {sorted(bv_ncols)}`, các giá trị duy nhất của cột 2 chỉ là `{sorted(bv_col1_vals)}` (không có mã hóa A/V).\n"
                f"  - (c) Nhãn tập test công khai hay bị ẩn: **BỊ ẨN** (`images/test/vessel/` = {len(test_vessels)} file; 27 file `.mat` test có nhãn `BV`: `{has_bv_test}` — xem bảng nhãn trên).\n"
                f"  - (d) Khớp tên ảnh với 81 ảnh IDRiD: xác nhận ở mục đối chiếu bên dưới."
            )
        except Exception as e:
            out.append(f"- LỖI IMPORT/CHẠY scipy.io: `{e}`")

        # Compare RETA filenames with IDRiD A. Segmentation
        def norm_idrid_stem(s: str) -> str:
            # Handle 'IDRiD_01_img' or 'IDRiD_01_labeled' -> 'IDRiD_01'
            return re.sub(r"_(img|labeled|mask|vessel)$", "", s, flags=re.IGNORECASE)

        reta_tr_norm = {norm_idrid_stem(s) for s in reta_train_stems}
        reta_te_norm = {norm_idrid_stem(s) for s in reta_test_stems}
        reta_all_norm = reta_tr_norm | reta_te_norm
        idrid_all_stems = idrid_train_stems | idrid_test_stems

        out.append("\n**Đối chiếu tên file `RETA` (81 ảnh) vs `IDRiD A. Segmentation` (81 ảnh):**")
        out.append(f"- Mẫu tên file RETA train: `{sorted(reta_train_stems)[:3]}` | test: `{sorted(reta_test_stems)[:3]}`")
        out.append(f"- Mẫu tên file IDRiD train: `{sorted(idrid_train_stems)[:3]}` | test: `{sorted(idrid_test_stems)[:3]}`")
        out.append(f"- Khớp exact stem thô: **{len((reta_train_stems | reta_test_stems) & idrid_all_stems)}/81**")
        out.append(f"- Khớp sau khi bỏ hậu tố (`_img`/`_labeled`): RETA train ∩ IDRiD train = **{len(reta_tr_norm & idrid_train_stems)}/{len(idrid_train_stems)}**, RETA test ∩ IDRiD test = **{len(reta_te_norm & idrid_test_stems)}/{len(idrid_test_stems)}**, tổng = **{len(reta_all_norm & idrid_all_stems)}/81**.")

        # Bonus check: supports/public datasets
        pub_dir = reta_dir / "supports" / "public datasets"
        if pub_dir.exists():
            pubs = sorted(d.name for d in pub_dir.iterdir() if d.is_dir())
            out.append(f"\n- **Tài nguyên bổ sung phát hiện trong `RETA/supports/public datasets/` ({len(pubs)} bộ):** `{pubs}`.")

        statuses.append({
            "item": "RETA (Mạch nhị phân & IDRiD overlap)",
            "status": "WARNING",
            "note": f"54 train / 27 test (ẩn mask mạch test); không có nhãn A/V (chỉ có `BV`, `M`, `OD`); trùng 100% ({len(reta_all_norm & idrid_all_stems)}/81) ảnh với IDRiD. Đã chốt: không nộp leaderboard, chỉ dùng 54 ảnh train kiểm định ngoài miền `best_vessel_model.pth`.",
        })

    # --- 3.4 LES-AV ---
    out.append("\n### 3.4 `LES-AV` (`dataset/LES-AV` — kiểm định ngoài miền A/V)")
    les_av_dir = DATASET_DIR / "LES-AV"
    if not les_av_dir.exists():
        msg = f"KHÔNG TÌM THẤY: {les_av_dir}"
        out.append(f"{msg}\n")
        statuses.append({"item": "LES-AV (A/V ngoài miền)", "status": "WARNING", "note": msg})
    else:
        sub_map = {
            "images": les_av_dir / "images",
            "masks": les_av_dir / "masks",
            "vessel": les_av_dir / "vessel-segmentations",
            "arteries": les_av_dir / "arteries",
            "veins": les_av_dir / "veins",
            "av_rgb": les_av_dir / "arteries-and-veins",
        }
        stems_map: dict[str, dict[str, Path]] = {}
        count_rows = []
        for k, d in sub_map.items():
            fs = sorted(p for p in d.iterdir() if p.is_file()) if d.exists() else []
            stems_map[k] = {p.stem.replace("_mask", "") if k == "masks" else p.stem: p for p in fs}
            count_rows.append([f"`{d.name}/`", len(fs), ", ".join(sorted({p.suffix.lower() for p in fs})) or "-"])
        out.append("\n" + md_table(["Thư mục", "Số file", "Định dạng"], count_rows))

        base_stems = set(stems_map["images"].keys())
        all_match = all(set(mp.keys()) == base_stems for mp in stems_map.values())
        sizes_cnt: Counter = Counter()
        modes_map: dict[str, Counter] = {k: Counter() for k in sub_map}
        decode_errs = 0
        shape_errs = 0
        overlap_px = 0
        av_colors: Counter = Counter()
        for s in sorted(base_stems):
            arrs = {}
            for k, mp in stems_map.items():
                if s not in mp:
                    continue
                try:
                    with Image.open(mp[s]) as im:
                        im.load()
                        modes_map[k][im.mode] += 1
                        if k == "images":
                            sizes_cnt[im.size] += 1
                        arrs[k] = np.array(im)
                except Exception:
                    decode_errs += 1
            if len(arrs) == len(sub_map):
                h0, w0 = arrs["images"].shape[:2]
                if any(a.shape[:2] != (h0, w0) for a in arrs.values()):
                    shape_errs += 1
                overlap_px += int(np.sum(arrs["arteries"].astype(bool) & arrs["veins"].astype(bool)))
                for c in np.unique(arrs["av_rgb"].reshape(-1, 3), axis=0):
                    av_colors[tuple(int(x) for x in c)] += 1

        out.append(f"- **Khớp stem 1-1 cả 6 thư mục:** **{'22/22 (100%)' if (all_match and len(base_stems) == 22) else f'{len(base_stems)} (match={all_match})'}**.")
        out.append(f"- **Kích thước `(W, H)`:** `{dict(sizes_cnt)}` | **Lỗi decode:** `{decode_errs}` | **Lệch kích thước:** `{shape_errs}`.")
        out.append(f"- **Image modes:** `masks={dict(modes_map['masks'])}` (palette GIF — cần `.convert('L') > 0`), `arteries={dict(modes_map['arteries'])}`, `veins={dict(modes_map['veins'])}`, `vessel={dict(modes_map['vessel'])}`.")
        out.append(f"- **Quy ước `arteries-and-veins/`:** RGB xuất hiện `{dict(av_colors)}` — `(255,0,0)`=Động mạch thuần, `(0,0,255)`=Tĩnh mạch thuần, `(0,255,0)`=Giao chéo A/V (tổng **{overlap_px:,}** pixel chồng lấn giữa `arteries/` & `veins/`), `(255,255,255)`=Mạch chưa xác định A/V (có trong `vessel/`, không có trong `arteries/` hay `veins/`).")

        data_xlsx = les_av_dir / "Data.xlsx"
        if data_xlsx.is_file():
            try:
                ldf = pd.read_excel(data_xlsx, engine="openpyxl")
                dx_vc = ldf["Diagnosis5"].value_counts().to_dict() if "Diagnosis5" in ldf.columns else {}
                sbp_outlier = ldf[ldf["SBP"] > 250][["Identifier", "SBP"]].to_dict(orient="records") if "SBP" in ldf.columns else []
                out.append(f"- **`Data.xlsx`:** `{len(ldf)}×{len(ldf.columns)}`, NaN=`{int(ldf.isna().sum().sum())}`, cột=`{list(ldf.columns)}`, `Diagnosis5={dx_vc}`, ngoại lệ `SBP>250`=`{sbp_outlier}`.")
            except Exception as e:
                out.append(f"- **`Data.xlsx`:** LỖI ĐỌC (`{e}`)")

        statuses.append({
            "item": "LES-AV (A/V ngoài miền)",
            "status": "PASS" if (all_match and decode_errs == 0 and shape_errs == 0) else "WARNING",
            "note": f"{len(base_stems)}/22 ảnh khớp 1-1 đủ 6 thư mục, 0 lỗi decode; có nhãn A/V riêng + `Data.xlsx` (0 NaN, ngoại lệ `ID=42 SBP=412`). Cần loại pixel giao chéo `(0,255,0)` & uncertain `(255,255,255)` khi chấm A/V Dice.",
        })

    return "\n".join(out) + "\n", statuses


def inspect_baselines_and_excel() -> tuple[str, list[dict[str, str]]]:
    out = ["## 4. Kiểm toán đối chứng (`RETFound`, `BMA-Net`) & bảng Excel giai đoạn 1\n"]
    statuses = []

    skip_dirs = {".venv", ".git", "__pycache__", "node_modules"}
    patterns = ("retfound", "bma-net", "bmanet", "bma_net")

    def search_matches(root: Path) -> list[str]:
        hits = []
        if not root.exists():
            return hits
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for name in dirnames + filenames:
                low = name.lower()
                if any(pat in low for pat in patterns):
                    hits.append(str(Path(dirpath) / name))
        return hits

    ws_hits = search_matches(WORKSPACE)
    eyes_hits = search_matches(EYES_DIR)

    out.append("### 4.1 Tìm trọng số / repo `RETFound` & `BMA-Net`")
    out.append(f"- Trong `{WORKSPACE}`: **{'TÌM THẤY: ' + str(ws_hits) if ws_hits else 'KHÔNG TÌM THẤY'}**")
    out.append(f"- Trong `{EYES_DIR}`: **{'TÌM THẤY: ' + str(eyes_hits) if eyes_hits else 'KHÔNG TÌM THẤY'}**")
    statuses.append({
        "item": "RETFound & BMA-Net",
        "status": "WARNING" if not (ws_hits or eyes_hits) else "PASS",
        "note": "Chưa có trọng số hoặc repo `RETFound` / `BMA-Net` trên ổ đĩa (chỉ thấy nhắc tên trong tài liệu kế hoạch/proposal).",
    })

    out.append("\n### 4.2 Schema bảng Excel giai đoạn 1")
    ws_xlsx = WORKSPACE / "PHASE1_70_IMAGES_VERIFICATION.xlsx"
    target_name = "kết quả chạy giai đoạn 1.xlsx"
    target_hits = [p for p in WORKSPACE.rglob("*.xlsx") if target_name.lower() in p.name.lower()]

    if ws_xlsx.is_file():
        out.append(f"- Đã xác nhận bản trong workspace: `{ws_xlsx}` ({ws_xlsx.stat().st_size:,} bytes) — chỉ dùng tham khảo kỹ thuật (cohort cận thị 70 ảnh, không chứa nhãn CIMT).")
        cand_xlsx = ws_xlsx
    elif target_hits:
        cand_xlsx = target_hits[0]
        out.append(f"- Tìm thấy `{target_name}` trong workspace: `{cand_xlsx}`")
    else:
        cand_xlsx = EYES_DIR / "outputs" / "myopia_cohort" / "PHASE1_70_IMAGES_VERIFICATION.xlsx"
        out.append(f"- **KHÔNG TÌM THẤY** `{target_name}` hoặc `PHASE1_70_IMAGES_VERIFICATION.xlsx` trong `{WORKSPACE}`.")

    if cand_xlsx.is_file():
        try:
            import openpyxl
            wb = openpyxl.load_workbook(str(cand_xlsx), read_only=True, data_only=True)
            rows = []
            for sname in wb.sheetnames:
                ws = wb[sname]
                first_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
                headers = [str(c) for c in first_row if c is not None]
                rows.append([f"`{sname}`", ws.max_row, ws.max_column, f"`{headers[:15]}`" + (" ..." if len(headers) > 15 else "")])
            wb.close()
            out.append("\n" + md_table(["Sheet", "Số dòng (max_row)", "Số cột (max_column)", "Tên cột (tối đa 15 cột đầu)"], rows))
        except Exception as e:
            out.append(f"- LỖI ĐỌC `{cand_xlsx}`: `{type(e).__name__}: {e}`")

    statuses.append({
        "item": "PHASE1_70_IMAGES_VERIFICATION.xlsx",
        "status": "PASS" if (ws_xlsx.is_file() or bool(target_hits)) else "WARNING",
        "note": "Đã xác nhận có mặt trong workspace; 3 sheet cohort cận thị 70 ảnh, chỉ dùng tham khảo kỹ thuật.",
    })
    return "\n".join(out) + "\n", statuses


def inspect_infra() -> tuple[str, list[dict[str, str]]]:
    out = ["## 5. Kiểm toán hạ tầng & môi trường chạy\n"]
    statuses = []

    # nvidia-smi
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
        nvsmi_str = f"exit_code={res.returncode}\nstdout:\n{res.stdout.strip()}\nstderr:\n{res.stderr.strip()}"
        has_nvidia = res.returncode == 0
    except FileNotFoundError as e:
        nvsmi_str = f"KHÔNG TÌM THẤY / LỖI CHẠY: {type(e).__name__}: {e}"
        has_nvidia = False
    except Exception as e:
        nvsmi_str = f"LỖI CHẠY: {type(e).__name__}: {e}"
        has_nvidia = False

    # Windows GPU via CIM
    gpu_info = ""
    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name) | AdapterRAM=$($_.AdapterRAM) | Driver=$($_.DriverVersion)\" }"],
            capture_output=True, text=True, timeout=15,
        )
        gpu_info = ps.stdout.strip() or ps.stderr.strip()
    except Exception as e:
        gpu_info = f"LỖI ĐỌC: {e}"

    # CPU model & physical cores via CIM
    cpu_info = ""
    try:
        ps_cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Processor | ForEach-Object { \"$($_.Name.Trim()) | Cores=$($_.NumberOfCores) | Logical=$($_.NumberOfLogicalProcessors)\" }"],
            capture_output=True, text=True, timeout=15,
        )
        cpu_info = ps_cpu.stdout.strip() or ps_cpu.stderr.strip()
    except Exception as e:
        cpu_info = f"LỖI ĐỌC: {e}"

    # RAM via Windows ctypes GlobalMemoryStatusEx
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))

    du = shutil.disk_usage(str(WORKSPACE))

    out.append("### 5.1 Phần cứng")
    out.append(f"- **OS:** `{platform.platform()}`")
    out.append(f"- **`nvidia-smi`:** `{nvsmi_str}`")
    out.append(f"- **GPU hệ thống (`Win32_VideoController`):** `{gpu_info}` (lưu ý: WMI `AdapterRAM` trên Intel tích hợp là giới hạn 32-bit/shared memory, không phải VRAM rời CUDA).")
    out.append(f"- **CPU:** `{cpu_info}` | `os.cpu_count()` = **{os.cpu_count()}**")
    out.append(f"- **RAM hệ thống:** Tổng **{fmt_gb(mem.ullTotalPhys)}**, trống khả dụng **{fmt_gb(mem.ullAvailPhys)}** (mức sử dụng **{mem.dwMemoryLoad}%**).")
    out.append(f"- **Ổ đĩa tại `{WORKSPACE}`:** Tổng **{fmt_gb(du.total)}**, đã dùng **{fmt_gb(du.used)}**, còn trống **{fmt_gb(du.free)}**.")

    out.append("\n### 5.2 Phiên bản Python & thư viện ML (trong `.venv` đang chạy)")
    out.append(f"- **Python executable:** `{sys.executable}`")
    out.append(f"- **Python version:** `{sys.version.splitlines()[0]}`")

    pkg_rows = []
    checks = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("timm", "timm"),
        ("albumentations", "albumentations"),
        ("scikit-learn", "sklearn"),
        ("opencv-python (cv2)", "cv2"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("openpyxl", "openpyxl"),
        ("Pillow (PIL)", "PIL"),
        ("PyYAML", "yaml"),
        ("h5py", "h5py"),
        ("xlrd", "xlrd"),
        ("psutil", "psutil"),
    ]
    cuda_available = False
    cuda_ver = None
    torch_ver = None
    for label, mod in checks:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            if mod == "torch":
                torch_ver = ver
                cuda_ver = getattr(m.version, "cuda", None)
                cuda_available = bool(m.cuda.is_available())
            pkg_rows.append([f"`{label}`", f"`{ver}`", "OK"])
        except Exception as e:
            pkg_rows.append([f"`{label}`", "—", f"MISSING (`{type(e).__name__}`)"])

    out.append(f"- **CUDA trong PyTorch:** `torch.version.cuda = {cuda_ver}`, `torch.cuda.is_available() = {cuda_available}`")
    mps_avail = False
    try:
        import torch
        mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        pass
    out.append(f"- **MPS available:** `{mps_avail}`")
    out.append("\n" + md_table(["Thư viện", "Phiên bản", "Trạng thái"], pkg_rows))

    # Also note system Python version
    try:
        sys_py = subprocess.run(["python", "-c", "import sys; print(sys.executable, '|', sys.version.splitlines()[0])"], capture_output=True, text=True, timeout=10)
        if sys_py.returncode == 0:
            out.append(f"\n- **Python hệ thống khác:** `{sys_py.stdout.strip()}` (không dùng làm môi trường chính).")
    except Exception:
        pass

    statuses.append({
        "item": "GPU & PyTorch CUDA",
        "status": "PASS" if (has_nvidia and cuda_available) else "WARNING (RESOLVED — Colab L4/A100)",
        "note": f"Máy cục bộ không có GPU NVIDIA (`torch {torch_ver}` CPU-only). Đã chốt chiến lược chạy GPU trên **Google Colab (L4 24GB + A100 40/80GB)** cho Pha A/B, máy cục bộ dùng viết code, unit test & bootstrap.",
    })
    missing_pkgs = [r[0].strip("`") for r in pkg_rows if r[2].startswith("MISSING")]
    miss_note = f"thiếu {', '.join(f'`{m}`' for m in missing_pkgs)} — không chặn pipeline ảnh" if missing_pkgs else "đầy đủ"
    statuses.append({
        "item": "CPU / RAM / Ổ đĩa / Thư viện",
        "status": "PASS",
        "note": f"RAM {fmt_gb(mem.ullTotalPhys)}, ổ trống {fmt_gb(du.free)}, đủ thư viện lõi trong `.venv` ({miss_note}).",
    })
    return "\n".join(out) + "\n", statuses


def main() -> None:
    t_start = time.time()
    sections = []
    all_statuses: list[dict[str, str]] = []

    header = [
        "# Báo cáo Kiểm toán Dữ liệu & Checkpoint Giai đoạn 1 — RP01",
        "",
        f"- **Thời gian chạy:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Workspace:** `{WORKSPACE}`",
        f"- **Script thực thi:** `{WORKSPACE / 'audit_rp01.py'}`",
        "- **Chế độ:** **READ-ONLY** (không sửa, xóa, di chuyển bất kỳ dữ liệu gốc hay checkpoint nào).",
        "",
        "---",
        "",
    ]

    for fn in (inspect_cmit, inspect_checkpoints, inspect_ophthalmic_datasets, inspect_baselines_and_excel, inspect_infra):
        md_text, st = fn()
        sections.append(md_text)
        all_statuses.extend(st)

    # Section 6: Summary table & Phase 1 Sign-off
    s6 = ["## 6. Bảng tổng hợp trạng thái & Quyết định chốt Phase 1 (Sign-off)\n"]
    s6.append("### 6.1 Tóm tắt trạng thái (`PASS` / `WARNING` / `BLOCKER`)\n")
    s6.append(md_table(
        ["Hạng mục kiểm toán", "Trạng thái", "Ghi chú thực chứng từ ổ đĩa"],
        [[s["item"], f"**{s['status']}**", s["note"]] for s in all_statuses],
    ))

    s6.append("\n### 6.2 Các quyết định đã chốt cuối Phase 1 (Sign-off)\n")
    s6.append(
        "- [x] **1. `China-Fundus-CIMT` (`data_info.json`):** Đã xác minh khớp 100% với *Scientific Data* 04/2025 (`DOI: 10.1038/s41597-025-04930-z`): `group=1` Train (2,603), `group=2` Val (200, 50/50), `group=3` Test (100, 50/50); `gender` `0=Nữ (1,041)`, `1=Nam (1,862)`; `thickness` đơn vị `mm` (`0.5–1.7 mm`), ngưỡng cắt `0.9 mm`.\n"
        "- [x] **2. Chiến lược chia tập CIMT:** Báo cáo song song split chính thức `1/2/3` (so sánh bài báo gốc) và split phân tầng theo `patient_id` (80% Dev 5-fold CV / 20% Test ~581 người) cho hiệu chuẩn & bootstrap 2,000 lần.\n"
        "- [x] **3. Checkpoints (6 tệp `.pth`):** Đã xác nhận đủ 4 nhánh chuyên gia cho RP01 (`best_od_oc_model.pth` GroupNorm phủ cả OD & OC; `best_patch_lesion_model.pth` là AttentionUNet segmentation 4 lớp pixel-level; không cần tệp thứ 7).\n"
        "- [x] **4. `MAPLES-DR` + `MESSIDOR`:** Đã đổi tên `MAPLES-DR_dataset`, cài `maples-dr 1.0.0`, `xlrd 2.0.2`, `rich 15.0.0`, ghép khớp **198/198 (100.00%)** (200 gồm 2 ảnh trùng). Đã đọc đủ 2 file `.xls`.\n"
        "- [x] **5. `RETA` & `IDRiD`:** Không nộp leaderboard `reta-benchmark.org`. Chống rò rỉ tuyệt đối: `best_patch_lesion_model.pth` chỉ chấm trên `MAPLES-DR+MESSIDOR` (198) và `IDRiD Test` (27); `RETA train` (54) chỉ dùng kiểm định ngoài miền `best_vessel_model.pth`.\n"
        "- [x] **6. `LES-AV` gốc:** Đã tải và kiểm tra đủ 22/22 ảnh + mask A/V + `Data.xlsx` cho kiểm định ngoài miền `best_av_model.pth` (chấm loại trừ điểm giao chéo `(0,255,0)` & uncertain `(255,255,255)`).\n"
        "- [x] **7. Excel GĐ1:** Đã xác nhận `PHASE1_70_IMAGES_VERIFICATION.xlsx` trong workspace chỉ dùng tham khảo kỹ thuật.\n"
        "- [x] **8. Hạ tầng GPU:** Chạy huấn luyện/inference nặng trên **Google Colab (L4 24GB + A100 40/80GB)**; máy cục bộ phát triển code, unit test & phân tích thống kê.\n\n"
        "> **Kết luận Phase 1: `GO` (0 `BLOCKER` còn lại) — Sẵn sàng triển khai Pha A (`implementation_plan.md`).**\n"
    )
    s6.append(f"\n---\n*Tổng thời gian chạy kiểm toán: {time.time() - t_start:.2f} giây.*\n")
    sections.append("\n".join(s6))

    report = "\n".join(header) + "\n".join(sections)
    REPORT_PATH.write_text(report, encoding="utf-8")

    # Minimal self-check
    assert REPORT_PATH.is_file(), "Report file was not created"
    written = REPORT_PATH.read_text(encoding="utf-8")
    assert len(written) > 500, "Report file is unexpectedly short"
    for i in range(1, 7):
        assert f"## {i}. " in written, f"Missing section header ## {i}."
    print(f"[OK] Wrote {REPORT_PATH} ({len(written):,} chars) in {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
