"""Compute paired 52-slide H&E scalar controls for IHC4BC-HER2 cross-fitting.

Reproduces the exact 2-fold grouped cross-fit pairing used for the 52 IHC4BC-HER2
slides (main split: 生成器.pt evaluates eval half of metadata.csv; mirror split:
生成器_镜像.pt evaluates eval half of metadata_镜像.csv) and computes BOTH:
  - legacy heuristic OD DAB:  max(OD_B - 0.25*(OD_R + OD_G), 0)
  - Ruifrok-Johnston DAB:     skimage.color.rgb2hed(...)[..., 2]
plus H&E tissue brightness (mean grayscale intensity / 255) and H&E OD mean.

Outputs:
  - v2_新评价模型/outputs/her2_52_paired_patches.parquet
  - v2_新评价模型/outputs/her2_52_HE_control.csv
  - v2_新评价模型/outputs/her2_52_HE_control.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.color import rgb2hed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from 算法.evidence import tissue_mask_from_he  # noqa: E402
from 算法.models.resunet import ResUNet  # noqa: E402
from 算法.stats import _safe_auroc  # noqa: E402

DATA_ROOT = ROOT / "数据" / "ihc4bc_her2"
EXP_ROOT = ROOT / "输出" / "论文实验_IHC4BC"
OUT_DIR = ROOT / "v2_新评价模型" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 256
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_rgb(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if not buf.size:
            return None
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    except OSError:
        return None


def legacy_abs_dab(rgb: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    x = np.clip(rgb.astype(np.float32) / 255.0, 1e-3, 1.0)
    od = -np.log10(x)
    dab = np.clip(od[..., 2] - 0.25 * (od[..., 0] + od[..., 1]), 0.0, None)
    return float(dab[mask].mean())


def hed_dab_mean(rgb: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    x = rgb.astype(np.float32) / 255.0
    dab = rgb2hed(x)[..., 2]
    return float(dab[mask].mean())


def brightness_mean(rgb: np.ndarray, mask: np.ndarray) -> float:
    gray = rgb.astype(np.float32).mean(axis=2) / 255.0
    return float(gray[mask].mean()) if mask.any() else float(gray.mean())


def eval_fold(ckpt_path: Path, meta_csv: Path, fold_name: str) -> list[dict]:
    meta = pd.read_csv(meta_csv)
    ev = meta[meta["split"] == "eval"].reset_index(drop=True)
    print(f"[{fold_name}] ckpt={ckpt_path.name}  eval={len(ev)} patches / {ev['wsi_id'].nunique()} WSIs", flush=True)

    model = ResUNet(3, 3, 32, True).to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    rows: list[dict] = []
    with torch.no_grad():
        for i in range(0, len(ev), BATCH_SIZE):
            batch = ev.iloc[i : i + BATCH_SIZE]
            he_imgs, ihc_imgs, recs = [], [], []
            for r in batch.itertuples(index=False):
                he = read_rgb(DATA_ROOT / str(r.he_relpath).replace("\\", "/"))
                ihc = read_rgb(DATA_ROOT / str(r.ihc_relpath).replace("\\", "/"))
                if he is None or ihc is None:
                    continue
                he_imgs.append(cv2.resize(he, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
                ihc_imgs.append(cv2.resize(ihc, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
                recs.append((str(r.filename), str(r.wsi_id)))
            if not he_imgs:
                continue
            x = (
                torch.from_numpy(np.ascontiguousarray(np.stack(he_imgs)))
                .permute(0, 3, 1, 2)
                .float()
                .to(DEVICE, non_blocking=True)
                / 255.0
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                pred = model(x)
            pred_np = pred.float().permute(0, 2, 3, 1).clamp(0.0, 1.0).cpu().numpy()
            for k, (fname, wsi_id) in enumerate(recs):
                he_im = he_imgs[k]
                ihc_im = ihc_imgs[k]
                fake_im = (pred_np[k] * 255.0).astype(np.uint8)
                mask = tissue_mask_from_he(he_im)
                rows.append({
                    "filename": fname,
                    "wsi_id": wsi_id,
                    "patient_id": fname.split("_")[0],
                    "fold": fold_name,
                    "tissue_frac": float(mask.mean()),
                    "he_dab_legacy": legacy_abs_dab(he_im, mask),
                    "real_dab_legacy": legacy_abs_dab(ihc_im, mask),
                    "fake_dab_legacy": legacy_abs_dab(fake_im, mask),
                    "he_dab_hed": hed_dab_mean(he_im, mask),
                    "real_dab_hed": hed_dab_mean(ihc_im, mask),
                    "fake_dab_hed": hed_dab_mean(fake_im, mask),
                    "he_brightness": brightness_mean(he_im, mask),
                    "real_brightness": brightness_mean(ihc_im, mask),
                    "fake_brightness": brightness_mean(fake_im, mask),
                })
    return rows


def slide_bootstrap_auroc(y: np.ndarray, s: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    point = float(_safe_auroc(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(y[idx]).size < 2:
            continue
        vals.append(_safe_auroc(y[idx], s[idx]))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "auroc": point,
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "n_boot_valid": int(len(arr)),
    }


def paired_slide_delta(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    da = float(_safe_auroc(y, a))
    db = float(_safe_auroc(y, b))
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(y[idx]).size < 2:
            continue
        diffs.append(_safe_auroc(y[idx], a[idx]) - _safe_auroc(y[idx], b[idx]))
    arr = np.asarray(diffs, dtype=np.float64)
    p_two = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {
        "delta_auroc": da - db,
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "p_boot_two_sided": min(p_two, 1.0),
        "n_boot_valid": int(len(arr)),
    }


def main() -> None:
    meta_main = pd.read_csv(EXP_ROOT / "metadata.csv")
    meta_mirror = pd.read_csv(EXP_ROOT / "metadata_镜像.csv")
    eval_main_wsi = set(meta_main[meta_main["split"] == "eval"]["wsi_id"].astype(str))
    eval_mirror_wsi = set(meta_mirror[meta_mirror["split"] == "eval"]["wsi_id"].astype(str))
    overlap = sorted(eval_main_wsi & eval_mirror_wsi)
    if overlap:
        raise SystemExit(f"LEAKAGE DETECTED: overlapping eval WSIs between folds: {overlap}")
    print(f"Verified 2-fold disjoint eval WSIs: main={len(eval_main_wsi)}, mirror={len(eval_mirror_wsi)}, overlap=0", flush=True)

    rows = []
    rows.extend(eval_fold(EXP_ROOT / "生成器.pt", EXP_ROOT / "metadata.csv", "fold0_main"))
    rows.extend(eval_fold(EXP_ROOT / "生成器_镜像.pt", EXP_ROOT / "metadata_镜像.csv", "fold1_mirror"))

    df_patch = pd.DataFrame(rows)
    patch_out = OUT_DIR / "her2_52_paired_patches.parquet"
    df_patch.to_parquet(patch_out, index=False)
    print(f"Saved patch table: {patch_out} ({len(df_patch)} rows, {df_patch['patient_id'].nunique()} patients)")

    # Aggregate to slide/patient level matching legacy 交叉拟合HER2_全52.csv
    agg_cols = [
        "he_dab_legacy", "real_dab_legacy", "fake_dab_legacy",
        "he_dab_hed", "real_dab_hed", "fake_dab_hed",
        "he_brightness", "real_brightness", "fake_brightness",
        "tissue_frac",
    ]
    df_slide = df_patch.groupby("patient_id")[agg_cols].mean().reset_index()
    counts = df_patch.groupby("patient_id")["filename"].count().rename("n_patches").reset_index()
    folds = df_patch.groupby("patient_id")["fold"].first().reset_index()
    df_slide = df_slide.merge(counts, on="patient_id").merge(folds, on="patient_id")

    labels = pd.read_csv(DATA_ROOT / "切片级HER2标签.csv")
    label_map = dict(zip(labels["患者"].astype(str), labels["HER2状态_0.5"].astype(int)))
    df_slide["y"] = df_slide["patient_id"].astype(str).map(label_map)
    df_slide = df_slide.dropna(subset=["y"]).copy()
    df_slide["y"] = df_slide["y"].astype(int)

    # Cross-check against archived 交叉拟合HER2_全52.csv
    arch = pd.read_csv(EXP_ROOT / "交叉拟合HER2_全52.csv")
    arch["patient_id"] = arch["患者"].astype(str)
    merged = df_slide.merge(
        arch[["patient_id", "虚DAB", "真DAB", "y"]].rename(
            columns={"虚DAB": "arch_fake_dab_legacy", "真DAB": "arch_real_dab_legacy", "y": "arch_y"}
        ),
        on="patient_id",
        how="left",
    )
    assert len(merged) == 52, f"Expected 52 HER2 slides, got {len(merged)}"
    assert (merged["y"] == merged["arch_y"]).all(), "Label mismatch vs archived 52-slide table!"

    csv_out = OUT_DIR / "her2_52_HE_control.csv"
    merged.to_csv(csv_out, index=False, encoding="utf-8-sig")

    y = merged["y"].to_numpy()
    summary = {
        "n_slides": int(len(merged)),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "n_patches": int(df_patch["filename"].nunique()),
        "fold_overlap": 0,
        "legacy_od_formula": {
            "real_ihc": slide_bootstrap_auroc(y, merged["real_dab_legacy"].to_numpy()),
            "virtual_ihc_resunet": slide_bootstrap_auroc(y, merged["fake_dab_legacy"].to_numpy()),
            "he_control": slide_bootstrap_auroc(y, merged["he_dab_legacy"].to_numpy()),
            "he_brightness": slide_bootstrap_auroc(y, merged["he_brightness"].to_numpy()),
            "paired_virtual_minus_he": paired_slide_delta(
                y, merged["fake_dab_legacy"].to_numpy(), merged["he_dab_legacy"].to_numpy()
            ),
            "archived_virtual_ihc_resunet": slide_bootstrap_auroc(
                y, merged["arch_fake_dab_legacy"].to_numpy()
            ),
        },
        "ruifrok_johnston_hed": {
            "real_ihc": slide_bootstrap_auroc(y, merged["real_dab_hed"].to_numpy()),
            "virtual_ihc_resunet": slide_bootstrap_auroc(y, merged["fake_dab_hed"].to_numpy()),
            "he_control": slide_bootstrap_auroc(y, merged["he_dab_hed"].to_numpy()),
            "paired_virtual_minus_he": paired_slide_delta(
                y, merged["fake_dab_hed"].to_numpy(), merged["he_dab_hed"].to_numpy()
            ),
        },
        "mean_abs_diff_vs_archived_real_dab": float(
            (merged["real_dab_legacy"] - merged["arch_real_dab_legacy"]).abs().mean()
        ),
        "mean_abs_diff_vs_archived_fake_dab": float(
            (merged["fake_dab_legacy"] - merged["arch_fake_dab_legacy"]).abs().mean()
        ),
    }

    json_out = OUT_DIR / "her2_52_HE_control.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {csv_out}\nSaved: {json_out}")


if __name__ == "__main__":
    main()
