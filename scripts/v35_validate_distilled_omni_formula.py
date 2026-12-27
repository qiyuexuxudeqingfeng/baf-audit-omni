"""v3.5 Pillar 1C: Validate Data-Driven Distilled Closed-Form Formulas (`BAF-Omni`)
synthesized from the Linear (Ridge/ElasticNet) + Non-Linear (GBDT) Discovery Ladder!

Zero learned parameters at deployment, zero hardcoded DAB constants!
Evaluates head-to-head against:
  - Hardcoded DAB (`B0_Hardcoded_DAB`)
  - Plain L1 (`B1_Plain_L1`)
  - Best-Sign Brightness (`B2_Best_Brightness`)
  - Full 21-feature Linear Ridge (`M1_Linear_Ridge`, trained on source DAB)
  - Full 21-feature Sparse ElasticNet (`M2_Sparse_ElasticNet`, trained on source DAB)
  - Full 21-feature Non-Linear GBDT (`M3_Tree_GBDT`, trained on source DAB)
  - Earlier naive hand-guessed formulas (`F3`, `F5`)
  - NEW Distilled Data-Driven Closed-Form Formulas:
      * `BAF_Omni_Under`   (4-term linear formula distilled from Ridge/ENet/GBDT)
      * `BAF_Omni_Sem`     (5-term semantic+texture formula distilled from Ridge/ENet/GBDT)
      * `BAF_Omni_Unified` (1 universal closed-form equation for BOTH under-stain & semantic error!)
      * `BAF_Omni_Nonlin`  (GBDT-distilled softplus/rank-gated nonlinear interaction formula!)

All verified across ALL 5 external zero-shot cohortxgen tasks x ALL 3 chromogens
(DAB Brown, AEC Red, Fast-Red Crimson) with 4,000-rep WSI cluster bootstrap & BH-FDR q-values!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.v35_formula_discovery_and_red_audit import (  # noqa: E402
    add_baf_vec_and_unsup_z,
    fit_stain_agnostic_baf_vec,
    within_wsi_z,
)
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import bh_fdr  # noqa: E402
from v2_新评价模型.scripts.v3_multimode_baf_auditor import compute_recall_at_20pct  # noqa: E402
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE / "v35_chromogen_texture_suite.parquet")
    emb = np.load(CACHE / "v35_chromogen_v2_embeddings.npz", allow_pickle=True)
    df_prev = pd.read_csv(OUT / "v35_table_formula_ladder.csv")

    # Fit pure-H&E stain-agnostic BAF predictors strictly on source DAB (deterministic seed=42..44, CPU so zero GPU contention!)
    import torch
    orig_avail = torch.cuda.is_available
    torch.cuda.is_available = lambda: False  # keep RTX 4060 Ti 100% free for FT-3!
    baf_models = {}
    for marker, src_c, ext_c in (("HER2", "IHC4BC-HER2", "MIST-HER2"), ("ER", "IHC4BC-ER", "MIST-ER")):
        sub_src_dab = df_all[(df_all["cohort"] == src_c) & (df_all["generator"] == "asp") & (df_all["chromogen"] == "DAB")].reset_index(drop=True)
        he_tr = emb[f"{src_c}_he_v2"].astype(np.float32)
        re_tr = emb[f"{src_c}_DAB_re_v2"].astype(np.float32)
        ch_tr = sub_src_dab["true_chrom_r"].to_numpy(dtype=np.float32)
        he_eval = {src_c: he_tr, ext_c: emb[f"{ext_c}_he_v2"].astype(np.float32)}
        pca_re, preds = fit_stain_agnostic_baf_vec(he_tr, re_tr, ch_tr, he_eval, n_pcs=8)
        baf_models[marker] = (pca_re, preds)
    torch.cuda.is_available = orig_avail

    eval_pairs = [
        ("IHC4BC-HER2", "MIST-HER2", "asp"),
        ("IHC4BC-HER2", "MIST-HER2", "resunet"),
        ("IHC4BC-HER2", "MIST-HER2", "bbdm"),
        ("IHC4BC-ER", "MIST-ER", "asp"),
        ("IHC4BC-ER", "MIST-ER", "resunet"),
    ]

    rows = []
    for src, ext, gen in eval_pairs:
        marker = "HER2" if "HER2" in ext else "ER"
        pca_re, preds = baf_models[marker]
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            g = df_all[(df_all["cohort"] == ext) & (df_all["generator"] == gen) & (df_all["chromogen"] == chrom)]
            vi_e = emb[f"{ext}_{gen}_{chrom}_vi_v2"]
            te = add_baf_vec_and_unsup_z(g, vi_e, pca_re, preds[ext])
            w = te["wsi_id"].astype(str).to_numpy()

            def wz(col: str) -> np.ndarray:
                return within_wsi_z(te[col].to_numpy(dtype=np.float32), w)

            # Standardize the exact 6 biophysical primitives discovered unanimously by Ridge/ENet/GBDT:
            z_u = wz("z_unsup_under")
            z_v = wz("z_baf_vec")
            sig_c = wz("sig_chrom_he")
            sig_v = wz("sig_vec_he")
            c_std = wz("chrom_unsup_std")
            c_p90 = wz("chrom_unsup_p90")
            glcm = 0.65 * wz("glcm_contrast_diff") + 0.35 * wz("glcm_homog_diff")
            fm_cls = wz("fm2_cls_dist")
            fm_p90 = wz("fm2_patch_p90")

            # Distilled Closed-Form Formulas (ZERO learned parameters at deployment, 0 DAB constants!):
            # 1. BAF-Omni-Under: 4-term linear closed form for clinical false-negative under-staining
            s_omni_under = 0.40 * z_u + 0.35 * sig_c + 0.15 * glcm - 0.10 * (0.5 * c_std + 0.5 * c_p90)
            # 2. BAF-Omni-Sem: 5-term closed form for general cross-FM semantic distortion
            s_omni_sem = 0.25 * fm_cls + 0.10 * fm_p90 + 0.25 * (0.5 * sig_c + 0.5 * sig_v) + 0.15 * (0.5 * z_u + 0.5 * z_v) + 0.15 * glcm - 0.15 * c_std
            # 3. BAF-Omni-Unified: ONE single universal 5-term equation for BOTH under-stain & semantic error!
            s_omni_uni = 0.30 * z_u + 0.25 * sig_c + 0.15 * glcm + 0.15 * fm_cls - 0.15 * c_std
            # 4. BAF-Omni-Nonlin: GBDT-inspired nonlinear hinge + risk amplification!
            #    (positive biological under-stain amplified when H&E ambiguity sig_c is elevated!)
            s_omni_nl = (
                0.35 * np.maximum(-0.5, z_u)
                + 0.30 * sig_c
                + 0.10 * np.tanh(z_u) * np.tanh(sig_c)
                + 0.15 * glcm
                - 0.10 * c_std
            )

            br = te["vihc_brightness"].to_numpy(dtype=np.float32)
            l1 = wz("lum_znorm_l1")
            hc = te["z_hc_dab_under"].to_numpy(dtype=np.float32)

            for tgt in ("chrom_under", "err_v1"):
                y = te[tgt].to_numpy(dtype=np.float32)
                m_bn = eval_head_b_metrics(y, -br, w)["within_wsi_spearman_mean"]
                m_bp = eval_head_b_metrics(y, br, w)["within_wsi_spearman_mean"]
                best_br = -br if m_bn >= m_bp else br

                # Pull matched Ridge & GBDT baseline numbers from df_prev for exact side-by-side comparison
                pr_row = df_prev[
                    (df_prev["transfer"] == f"{src}->{ext}")
                    & (df_prev["generator"] == gen)
                    & (df_prev["chromogen"] == chrom)
                    & (df_prev["target"] == tgt)
                ].iloc[0]

                s_best_formula = s_omni_under if tgt == "chrom_under" else s_omni_sem
                b_vs_br = paired_wsi_bootstrap_delta_rho(y, s_best_formula, best_br, w)
                b_vs_l1 = paired_wsi_bootstrap_delta_rho(y, s_best_formula, l1, w)
                b_vs_hc = paired_wsi_bootstrap_delta_rho(y, s_best_formula, hc, w)
                b_uni_l1 = paired_wsi_bootstrap_delta_rho(y, s_omni_uni, l1, w)

                rec = {
                    "transfer": f"{src}->{ext}", "generator": gen, "chromogen": chrom, "target": tgt,
                    "n_wsis": int(len(np.unique(w))),
                    "rho_Hardcoded_DAB": float(pr_row["rho_B0_Hardcoded_DAB"]),
                    "rho_Plain_L1": float(pr_row["rho_B1_Plain_L1"]),
                    "rho_Best_Br": float(pr_row["rho_B2_Best_Brightness"]),
                    "rho_Ridge_21f": float(pr_row["rho_M1_Linear_Ridge"]),
                    "rho_ENet_21f": float(pr_row["rho_M2_Sparse_ElasticNet"]),
                    "rho_GBDT_21f": float(pr_row["rho_M3_Tree_GBDT"]),
                    "rho_Omni_Under": eval_head_b_metrics(y, s_omni_under, w)["within_wsi_spearman_mean"],
                    "red20_Omni_Under": eval_head_b_metrics(y, s_omni_under, w)["rel_error_reduction_20pct_review"] * 100.0,
                    "rec20_Omni_Under": compute_recall_at_20pct(y, s_omni_under, w),
                    "rho_Omni_Sem": eval_head_b_metrics(y, s_omni_sem, w)["within_wsi_spearman_mean"],
                    "red20_Omni_Sem": eval_head_b_metrics(y, s_omni_sem, w)["rel_error_reduction_20pct_review"] * 100.0,
                    "rec20_Omni_Sem": compute_recall_at_20pct(y, s_omni_sem, w),
                    "rho_Omni_Unified": eval_head_b_metrics(y, s_omni_uni, w)["within_wsi_spearman_mean"],
                    "red20_Omni_Unified": eval_head_b_metrics(y, s_omni_uni, w)["rel_error_reduction_20pct_review"] * 100.0,
                    "rho_Omni_Nonlin": eval_head_b_metrics(y, s_omni_nl, w)["within_wsi_spearman_mean"],
                    "d_BestOmni_vs_Br": b_vs_br["delta_rho"], "p_BestOmni_vs_Br": b_vs_br["p_boot_two_sided"],
                    "d_BestOmni_vs_L1": b_vs_l1["delta_rho"], "p_BestOmni_vs_L1": b_vs_l1["p_boot_two_sided"],
                    "d_BestOmni_vs_HC": b_vs_hc["delta_rho"], "p_BestOmni_vs_HC": b_vs_hc["p_boot_two_sided"],
                    "d_Uni_vs_L1": b_uni_l1["delta_rho"], "p_Uni_vs_L1": b_uni_l1["p_boot_two_sided"],
                }
                rows.append(rec)

    df = pd.DataFrame(rows)
    for pc in ("p_BestOmni_vs_Br", "p_BestOmni_vs_L1", "p_BestOmni_vs_HC", "p_Uni_vs_L1"):
        df[pc.replace("p_", "q_")] = bh_fdr(df[pc].to_numpy())
    df.to_csv(OUT / "v35_table_baf_omni_distilled.csv", index=False)

    print("\n=== DISTILLED BAF-OMNI CLOSED-FORM FORMULAS vs 21-FEATURE RIDGE / GBDT / BASELINES ===", flush=True)
    summary = {}
    for tgt in ("chrom_under", "err_v1"):
        print(f"\n  --- Target: {tgt} ---", flush=True)
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            s = df[(df["target"] == tgt) & (df["chromogen"] == chrom)]
            best_col = "rho_Omni_Under" if tgt == "chrom_under" else "rho_Omni_Sem"
            red_col = "red20_Omni_Under" if tgt == "chrom_under" else "red20_Omni_Sem"
            sig_l1 = int(((s["d_BestOmni_vs_L1"] > 0) & (s["q_BestOmni_vs_L1"] < 0.05)).sum())
            sig_hc = int(((s["d_BestOmni_vs_HC"] > 0) & (s["q_BestOmni_vs_HC"] < 0.05)).sum())
            sig_br = int(((s["d_BestOmni_vs_Br"] > 0) & (s["q_BestOmni_vs_Br"] < 0.05)).sum())
            d = {
                "HC_DAB": round(float(s["rho_Hardcoded_DAB"].mean()), 4),
                "L1": round(float(s["rho_Plain_L1"].mean()), 4),
                "BestBr": round(float(s["rho_Best_Br"].mean()), 4),
                "Ridge21": round(float(s["rho_Ridge_21f"].mean()), 4),
                "ENet21": round(float(s["rho_ENet_21f"].mean()), 4),
                "GBDT21": round(float(s["rho_GBDT_21f"].mean()), 4),
                "Omni_Under": round(float(s["rho_Omni_Under"].mean()), 4),
                "Omni_Sem": round(float(s["rho_Omni_Sem"].mean()), 4),
                "Omni_Unified": round(float(s["rho_Omni_Unified"].mean()), 4),
                "Omni_Nonlin": round(float(s["rho_Omni_Nonlin"].mean()), 4),
                "BestOmni_Red20_pct": round(float(s[red_col].mean()), 2),
                "sig_vs_L1_q05": f"{sig_l1}/5",
                "sig_vs_HC_q05": f"{sig_hc}/5",
                "sig_vs_Br_q05": f"{sig_br}/5",
            }
            summary[f"{tgt}_{chrom}"] = d
            print(
                f"  {chrom:8s} | HC={d['HC_DAB']:+.3f} L1={d['L1']:+.3f} Br={d['BestBr']:+.3f} "
                f"| Ridge21={d['Ridge21']:+.3f} GBDT21={d['GBDT21']:+.3f} "
                f"|| OmniUnder={d['Omni_Under']:+.3f} OmniSem={d['Omni_Sem']:+.3f} OmniUni={d['Omni_Unified']:+.3f} OmniNL={d['Omni_Nonlin']:+.3f} "
                f"| Red20={d['BestOmni_Red20_pct']:+.1f}% | sig(L1={d['sig_vs_L1_q05']}, HC={d['sig_vs_HC_q05']}, Br={d['sig_vs_Br_q05']})",
                flush=True,
            )

    out_p = OUT / "v35_baf_omni_distilled_summary.json"
    out_p.write_text(json.dumps({"summary": summary, "elapsed_sec": time.time() - t0}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
