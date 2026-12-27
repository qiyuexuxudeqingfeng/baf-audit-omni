"""CPU diagnostic: why raw vDAB/-brightness dominate abs_dab_error, and how
tri-evidence Dual-Head behaves on non-DAB perceptual / relative / under-stain targets.
"""
from __future__ import annotations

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
    eval_feature_set,
)

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fm_err"] = 1.0 - df["fm_cos_vihc_real"]
    df["rel_dab_err"] = df["abs_dab_error"] / (df["vihc_dab_hed"].abs() + df["real_dab_hed"].abs() + 0.02)
    df["dab_over"] = np.maximum(0.0, df["vihc_dab_hed"] - df["real_dab_hed"])
    df["dab_under"] = np.maximum(0.0, df["real_dab_hed"] - df["vihc_dab_hed"])
    return df


def main() -> None:
    for gen in ("resunet", "asp"):
        tr = add_targets(pd.read_parquet(CACHE / f"features_IHC4BC-HER2_{gen}_phikonv2.parquet"))
        # Check target-shortcut correlation in SOURCE cohort too!
        print(f"\n================ {gen.upper()} ================")
        for coh in ("IHC4BC-HER2", "MIST-HER2", "HER2match"):
            if coh == "IHC4BC-HER2":
                te = tr
            else:
                te = add_targets(pd.read_parquet(CACHE / f"features_{coh}_{gen}_phikonv2.parquet"))
            print(f"\n--- {gen} | target={coh} (n={len(te)}, wsis={te.wsi_id.nunique()}) ---")
            w = te["wsi_id"].astype(str).to_numpy()
            for tgt in ("abs_dab_error", "rel_dab_err", "dab_over", "dab_under", "fm_err"):
                e = te[tgt].to_numpy()
                rb = eval_head_b_metrics(e, -te["vihc_brightness"].to_numpy(), w)["within_wsi_spearman_mean"]
                rd = eval_head_b_metrics(e, te["vihc_dab_hed"].to_numpy(), w)["within_wsi_spearman_mean"]
                rc = eval_head_b_metrics(e, -te["fm_cos_he_vihc"].to_numpy(), w)["within_wsi_spearman_mean"]
                rg = eval_head_b_metrics(e, te["cyc_l1_mean"].to_numpy(), w)["within_wsi_spearman_mean"]
                if coh == "IHC4BC-HER2":
                    print(f"  {tgt:13s} | -bright={rb:+.3f} | vDAB={rd:+.3f} | 1-cos={rc:+.3f} | cycL1={rg:+.3f}")
                else:
                    cols = FM_COLS + CYC_COLS + PHYS_COLS
                    _, m_rnk = eval_feature_set(tr, te, cols, tgt, mode="rank_only", seeds=(42, 43))
                    _, m_ort = eval_feature_set(tr, te, cols, tgt, mode="rank_ortho", seeds=(42, 43))
                    _, m_fm = eval_feature_set(tr, te, FM_COLS, tgt, mode="rank_only", seeds=(42, 43))
                    _, m_mse = eval_feature_set(tr, te, cols, tgt, mode="mse_global", seeds=(42, 43))
                    print(
                        f"  {tgt:13s} | -br={rb:+.3f} | vDAB={rd:+.3f} | 1-cos={rc:+.3f} | cyc={rg:+.3f}"
                        f" || mse={m_mse['within_wsi_spearman_mean']:+.3f} | rnk={m_rnk['within_wsi_spearman_mean']:+.3f}"
                        f" | ort={m_ort['within_wsi_spearman_mean']:+.3f} | fm={m_fm['within_wsi_spearman_mean']:+.3f}"
                    )
        # Also test non-DAB independent Phikon-v1 patch score disagreement on IHC4BC-HER2 (2-fold OOF!)
        p_fm = OUT / f"independent_fm_patch_scores_IHC4BC-HER2_{gen}.parquet"
        idx = pd.read_parquet(OUT / "index_v2.parquet")
        if p_fm.exists():
            fm_df = pd.read_parquet(p_fm)[["filename", "oof_fold", "abs_fm_score_error"]]
            m = tr.merge(fm_df, on="filename", how="inner")
            w = m["wsi_id"].astype(str).to_numpy()
            e = m["abs_fm_score_error"].to_numpy()
            rb = eval_head_b_metrics(e, -m["vihc_brightness"].to_numpy(), w)["within_wsi_spearman_mean"]
            rd = eval_head_b_metrics(e, m["vihc_dab_hed"].to_numpy(), w)["within_wsi_spearman_mean"]
            rc = eval_head_b_metrics(e, -m["fm_cos_he_vihc"].to_numpy(), w)["within_wsi_spearman_mean"]
            rg = eval_head_b_metrics(e, m["cyc_l1_mean"].to_numpy(), w)["within_wsi_spearman_mean"]
            # OOF Dual-Head on abs_fm_score_error
            cols = FM_COLS + CYC_COLS + PHYS_COLS
            preds_rnk = np.zeros(len(m))
            preds_ort = np.zeros(len(m))
            for f in (0, 1):
                trf, tef = m[m["oof_fold"] != f], m[m["oof_fold"] == f]
                pr, _ = eval_feature_set(trf, tef, cols, "abs_fm_score_error", mode="rank_only", seeds=(42, 43))
                po, _ = eval_feature_set(trf, tef, cols, "abs_fm_score_error", mode="rank_ortho", seeds=(42, 43))
                preds_rnk[m["oof_fold"].to_numpy() == f] = pr
                preds_ort[m["oof_fold"].to_numpy() == f] = po
            rr = eval_head_b_metrics(e, preds_rnk, w)["within_wsi_spearman_mean"]
            ro = eval_head_b_metrics(e, preds_ort, w)["within_wsi_spearman_mean"]
            print(f"  [IND_FM_ERR]  | -br={rb:+.3f} | vDAB={rd:+.3f} | 1-cos={rc:+.3f} | cyc={rg:+.3f} || rnk_oof={rr:+.3f} | ort_oof={ro:+.3f}")


if __name__ == "__main__":
    main()
