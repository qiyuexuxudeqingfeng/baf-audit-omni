"""Controlled Shortcut Stress-Test for the De-Confounded Dual-Head Auditor.

Directly tests whether our Dual-Head design eliminates brightness/shift shortcuts
compared to naive global-MSE QC (including raw brightness & DAB) and the trivial
brightness scalar:
  1. Injects slide-specific exposure/brightness bias + mild per-patch jitter
     (sigma = 0.0, 0.05, 0.15, 0.30) on the external cohort feature table.
  2. Consistently shifts brightness-dependent features (vihc_brightness,
     vihc_dab_hed, vihc_dab_p90, vihc_dab_std, vihc_od_r/g/b).
  3. Compares:
       - Dual-Head Head B (slide-centered + pairwise rank + within-WSI brightness ortho)
       - Global-MSE QC (same tri-evidence features, no centering/rank/ortho)
       - Naive Global-MSE QC (also fed raw brightness + DAB, mimics typical shortcut-prone QC)
       - Raw brightness scalar
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import (  # noqa: E402
    CYC_COLS,
    FM_COLS,
    PHYS_COLS,
    UNC_COLS,
    eval_feature_set,
)

OUT = ROOT / "v2_新评价模型" / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--test-parquet", required=True)
    ap.add_argument("--tag", default="stress_resunet")
    args = ap.parse_args()

    df_tr = pd.read_parquet(args.train_parquet)
    df_te_base = pd.read_parquet(args.test_parquet)
    avail = lambda cs: [c for c in cs if c in df_tr.columns and c in df_te_base.columns and not df_tr[c].isna().all()]
    cols = avail(FM_COLS) + avail(CYC_COLS) + avail(UNC_COLS) + avail(PHYS_COLS)
    naive_cols = cols + avail(["vihc_brightness", "vihc_dab_hed", "vihc_od_r", "vihc_od_g", "vihc_od_b"])

    rng = np.random.default_rng(42)
    report = {"tag": args.tag, "shifts": []}
    for sigma in (0.0, 0.05, 0.15, 0.30):
        df_te = df_te_base.copy()
        if sigma > 0:
            # Slide-level multiplicative brightness/exposure bias + mild per-patch jitter
            w_map = {w: float(rng.normal(0.0, sigma)) for w in df_te["wsi_id"].astype(str).unique()}
            slide_shift = df_te["wsi_id"].astype(str).map(w_map).to_numpy(dtype=np.float32)
            patch_jitter = rng.normal(0.0, sigma * 0.25, size=len(df_te)).astype(np.float32)
            total_shift = slide_shift + patch_jitter
            df_te["vihc_brightness"] = np.clip(df_te["vihc_brightness"] + total_shift, 0.0, 1.0)
            scale = np.exp(-total_shift)
            for c in ("vihc_dab_hed", "vihc_dab_p90", "vihc_dab_std"):
                if c in df_te.columns:
                    df_te[c] = df_te[c] * scale
            for c in ("vihc_od_r", "vihc_od_g", "vihc_od_b"):
                if c in df_te.columns:
                    df_te[c] = np.clip(df_te[c] - total_shift * 0.4343, 0.0, 3.0)

        _, m_dual = eval_feature_set(df_tr, df_te, cols, "abs_dab_error", mode="rank_ortho")
        _, m_mse = eval_feature_set(df_tr, df_te, cols, "abs_dab_error", mode="mse_global")
        _, m_naive = eval_feature_set(df_tr, df_te, naive_cols, "abs_dab_error", mode="mse_global")
        m_bright = eval_head_b_metrics(
            df_te["abs_dab_error"].to_numpy(),
            df_te["vihc_brightness"].to_numpy(),
            df_te["wsi_id"].astype(str).to_numpy(),
        )
        report["shifts"].append({
            "sigma": sigma,
            "dual_head_rank_ortho": m_dual,
            "mse_global": m_mse,
            "naive_mse_with_brightness_dab": m_naive,
            "brightness_scalar": m_bright,
        })

    out_p = OUT / f"shortcut_stress_{args.tag}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
