"""Phase 3A-1: Unified Multi-Mode BAF-Auditor (Over / Under / Non-Circular Semantic) + 3-Way Fusion.

Integrates ALL four orthogonal evidence streams into ONE unified reference-free auditor:
  1. Frozen Pathology FM residuals (Phikon-v2 cosine/L2 + top-16 source-fit PCA residuals)
  2. Decoupled Reverse-Cycle Reconstructor G_rev (real IHC -> H&E, zero forward-gen exposure)
  3. Cross-Generator BBDM Epistemic Uncertainty (K=4 pix_std, dab_std, dab_cv)
  4. Pure-H&E BAF Biological Expectation & Aleatoric Floor (mu_HE, sigma_HE, z_BAF_under, z_BAF_abs)

Evaluates across ALL 3 error modes strictly zero-shot on external centers:
  - abs_dab_error : |vDAB - rDAB|
  - dab_under     : max(0, rDAB - vDAB)  [clinically hazardous false-negative under-staining]
  - err_v1        : 1 - cos_PhikonV1(vIHC, real)  [STRICTLY non-circular: Phikon-v1 never in inputs!]

Reports within-WSI de-meaned Spearman rho, Recall@20% (catching top-20% worst patches),
20% selective-review error reduction (Red@20%), AURC, 4,000-rep WSI cluster bootstrap,
and Benjamini-Hochberg FDR q-values!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import (  # noqa: E402
    eval_feature_set,
    paired_wsi_bootstrap_delta_rho,
)
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import bh_fdr  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"
UNPACK = ROOT / "v2_新评价模型" / "exports" / "bbdm_unpacked"
ER_UNC = ROOT / "v2_新评价模型" / "checkpoints" / "bbdm_IHC4BC-ER_sampling"


def load_bbdm_uncertainty(cohort: str) -> pd.DataFrame:
    if cohort in ("IHC4BC-ER", "MIST-ER"):
        df = pd.read_parquet(ER_UNC / f"uncertainty_{cohort}.parquet")
    elif cohort == "IHC4BC-HER2":
        p0 = list((UNPACK / "bbdm_oof_IHC4BC-HER2_fold0").rglob("uncertainty_IHC4BC-HER2.parquet"))[0]
        p1 = list((UNPACK / "bbdm_oof_IHC4BC-HER2_fold1").rglob("uncertainty_IHC4BC-HER2.parquet"))[0]
        df = pd.concat([pd.read_parquet(p0), pd.read_parquet(p1)], ignore_index=True).drop_duplicates("filename")
    elif cohort == "MIST-HER2":
        p = list((UNPACK / "bbdm_zs_MIST-HER2").rglob("uncertainty_MIST-HER2.parquet"))[0]
        df = pd.read_parquet(p)
    elif cohort == "HER2match":
        p = list((UNPACK / "bbdm_zs_HER2match").rglob("uncertainty_HER2match.parquet"))[0]
        df = pd.read_parquet(p)
    else:
        raise ValueError(cohort)
    df = df.copy()
    df["filename"] = df["filename"].astype(str)
    return df[["filename", "pix_std_mean", "pix_std_p90", "dab_std_mean", "dab_std_p90", "dab_cv"]]


def load_unified_cohort(cohort: str, gen: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Load and join Phikon-v2 features/embeddings + Phikon-v1 target + BBDM unc + BAF σ_HE."""
    df = pd.read_parquet(CACHE / f"features_{cohort}_{gen}_phikonv2.parquet").copy()
    df["filename"] = df["filename"].astype(str)

    # Non-circular Phikon-v1 semantic error target (LABEL ONLY!)
    z1 = np.load(CACHE / f"embeddings_{cohort}_{gen}_phikonv1.npz", allow_pickle=True)
    fn1 = z1["filename"].astype(str)
    c1 = (z1["vihc_emb"].astype(np.float32) * z1["real_emb"].astype(np.float32)).sum(axis=1)
    df1 = pd.DataFrame({"filename": fn1, "err_v1": 1.0 - c1})

    # BBDM uncertainty
    unc = load_bbdm_uncertainty(cohort)

    # BAF pure-H&E expectation & aleatoric floor
    baf = pd.read_parquet(CACHE / f"baf_aleatoric_{cohort}.parquet")[
        ["filename", "mu_he", "sigma_aleatoric", "sigma_epistemic", "sigma_total"]
    ].copy()
    baf["filename"] = baf["filename"].astype(str)

    m = df.merge(df1, on="filename", how="inner").merge(unc, on="filename", how="inner").merge(baf, on="filename", how="inner")

    # Align Phikon-v2 embedding residual (e_vIHC - e_HE) to exact merged row order
    z2 = np.load(CACHE / f"embeddings_{cohort}_{gen}_phikonv2.npz", allow_pickle=True)
    fmap = {str(f): i for i, f in enumerate(z2["filename"].astype(str))}
    idx2 = np.array([fmap[f] for f in m["filename"]])
    res_emb = z2["vihc_emb"][idx2].astype(np.float32) - z2["he_emb"][idx2].astype(np.float32)

    # Error targets (LABELS ONLY — never fed to inputs!)
    m["dab_under"] = np.maximum(0.0, m["real_dab_hed"] - m["vihc_dab_hed"])
    m["dab_over"] = np.maximum(0.0, m["vihc_dab_hed"] - m["real_dab_hed"])

    # Reference-free within-WSI de-meaned BAF biological residual z-scores (uses ONLY mu_he, sigma_total, vihc_dab_hed!)
    z_und = np.zeros(len(m), dtype=np.float32)
    z_abs = np.zeros(len(m), dtype=np.float32)
    for _, idx_g in m.groupby("wsi_id").groups.items():
        ii = np.asarray(idx_g)
        mu = m["mu_he"].to_numpy()[ii]
        vd = m["vihc_dab_hed"].to_numpy()[ii]
        sg = m["sigma_total"].to_numpy()[ii] + 0.01
        zu = ((mu - mu.mean()) - (vd - vd.mean())) / sg
        z_und[ii] = zu
        z_abs[ii] = np.abs(zu)
    m["z_baf_under"] = z_und
    m["z_baf_abs"] = z_abs
    m["neg_lap"] = -m["vihc_lap_var"].to_numpy()
    return m, res_emb


def compute_recall_at_20pct(err: np.ndarray, score: np.ndarray, wsi_ids: np.ndarray) -> float:
    """Mean within-WSI Recall@20% for flagging the top-20% highest-error patches."""
    recs = []
    for w in np.unique(wsi_ids):
        m = wsi_ids == w
        if m.sum() < 10:
            continue
        e, s = err[m], score[m]
        k = max(1, int(round(0.20 * len(e))))
        bad_thr = np.sort(e)[-k]
        is_bad = e >= bad_thr
        if is_bad.sum() == 0:
            continue
        top = np.argsort(-s)[:k]
        recs.append(float(is_bad[top].sum() / is_bad.sum()))
    return float(np.mean(recs))


def run_single_task(
    src_cohort: str,
    ext_cohort: str,
    gen: str,
    target_col: str,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    device: str = "cpu",
) -> dict:
    tr_df, tr_res = load_unified_cohort(src_cohort, gen)
    te_df, te_res = load_unified_cohort(ext_cohort, gen)

    # Fit 16-dim PCA strictly on source embeddings
    pca = PCA(n_components=16, random_state=42).fit(tr_res)
    tr_p = pca.transform(tr_res)
    te_p = pca.transform(te_res)
    pca_cols = [f"fm_pca_{i}" for i in range(16)]
    for i, c in enumerate(pca_cols):
        tr_df[c] = tr_p[:, i]
        te_df[c] = te_p[:, i]

    fm_cols = ["fm_cos_he_vihc", "fm_l2_he_vihc"] + pca_cols
    cyc_cols = ["cyc_l1_mean", "cyc_l1_p90", "cyc_grad_l1", "cyc_ssim_loss"]
    unc_cols = ["pix_std_mean", "dab_std_mean", "dab_cv"]
    baf_cols = ["mu_he", "sigma_aleatoric", "sigma_total", "z_baf_under", "z_baf_abs"]
    phys_cols = ["vihc_lap_var", "vihc_dab_p90", "vihc_dab_std", "tissue_frac"]

    configs = {
        "baf_full_4way": fm_cols + cyc_cols + unc_cols + baf_cols + phys_cols,
        "no_baf": fm_cols + cyc_cols + unc_cols + phys_cols,
        "no_unc": fm_cols + cyc_cols + baf_cols + phys_cols,
        "no_cyc": fm_cols + unc_cols + baf_cols + phys_cols,
        "no_fm": cyc_cols + unc_cols + baf_cols + phys_cols,
        "mse_global_4way": fm_cols + cyc_cols + unc_cols + baf_cols + phys_cols,
    }

    y_te = te_df[target_col].to_numpy().astype(np.float32)
    w_te = te_df["wsi_id"].astype(str).to_numpy()
    br_te = te_df["vihc_brightness"].to_numpy().astype(np.float32)

    preds: dict[str, np.ndarray] = {}
    for name, cols in configs.items():
        mode = "mse_global" if name == "mse_global_4way" else "rank_ortho"
        p_arr, _ = eval_feature_set(tr_df, te_df, cols, target_col=target_col, mode=mode, seeds=seeds, epochs=80)
        preds[name] = p_arr

    # Scalar & classical IQA baselines
    br_neg = -br_te
    br_pos = br_te
    vdab = te_df["vihc_dab_hed"].to_numpy().astype(np.float32)
    neg_lap = te_df["neg_lap"].to_numpy().astype(np.float32)
    z_raw = te_df["z_baf_under"].to_numpy() if target_col == "dab_under" else te_df["z_baf_abs"].to_numpy()

    # Best-sign brightness (fair strong baseline!)
    m_bn = eval_head_b_metrics(y_te, br_neg, w_te)
    m_bp = eval_head_b_metrics(y_te, br_pos, w_te)
    best_br = br_neg if m_bn["within_wsi_spearman_mean"] >= m_bp["within_wsi_spearman_mean"] else br_pos

    all_scores = {
        **preds,
        "best_brightness": best_br,
        "raw_vdab": vdab,
        "neg_laplacian": neg_lap,
        "pure_z_baf": z_raw,
    }

    metrics = {}
    for k, s in all_scores.items():
        mt = eval_head_b_metrics(y_te, s, w_te)
        mt["recall_at_20pct_worst"] = compute_recall_at_20pct(y_te, s, w_te)
        metrics[k] = mt

    p_vs_br = paired_wsi_bootstrap_delta_rho(y_te, preds["baf_full_4way"], best_br, w_te)
    p_vs_vd = paired_wsi_bootstrap_delta_rho(y_te, preds["baf_full_4way"], vdab, w_te)
    p_vs_mse = paired_wsi_bootstrap_delta_rho(y_te, preds["baf_full_4way"], preds["mse_global_4way"], w_te)
    p_vs_nobaf = paired_wsi_bootstrap_delta_rho(y_te, preds["baf_full_4way"], preds["no_baf"], w_te)

    rec = {
        "transfer": f"{src_cohort}->{ext_cohort}",
        "generator": gen,
        "target_mode": target_col,
        "n_patches": int(len(te_df)),
        "n_wsis": int(p_vs_br["n_wsi"]),
        "metrics": metrics,
        "vs_best_brightness": p_vs_br,
        "vs_raw_vdab": p_vs_vd,
        "vs_mse_global": p_vs_mse,
        "vs_no_baf": p_vs_nobaf,
    }
    f_r = metrics["baf_full_4way"]["within_wsi_spearman_mean"]
    f_rec = metrics["baf_full_4way"]["recall_at_20pct_worst"]
    f_red = metrics["baf_full_4way"]["rel_error_reduction_20pct_review"] * 100
    print(
        f"[BAF-MM] {rec['transfer']:21s} | {gen:7s} | {target_col:13s} | "
        f"Full={f_r:+.3f} (Rec20={f_rec:.3f}, Red20={f_red:+.1f}%) | "
        f"noBAF={metrics['no_baf']['within_wsi_spearman_mean']:+.3f} (dBAF={p_vs_nobaf['delta_rho']:+.3f}, p={p_vs_nobaf['p_boot_two_sided']:.3f}) | "
        f"vsBr={p_vs_br['rho_b']:+.3f} (d={p_vs_br['delta_rho']:+.3f}, p={p_vs_br['p_boot_two_sided']:.3f}) | "
        f"vsMSE={p_vs_mse['rho_b']:+.3f} (d={p_vs_mse['delta_rho']:+.3f}, p={p_vs_mse['p_boot_two_sided']:.3f})",
        flush=True,
    )
    return rec


def main() -> None:
    tasks = [
        # Flagship ER -> MIST-ER across ResUNet & ASP
        ("IHC4BC-ER", "MIST-ER", "asp"),
        ("IHC4BC-ER", "MIST-ER", "resunet"),
        # External HER2 -> MIST-HER2 across ResUNet, ASP, ASP-BCI, BBDM
        ("IHC4BC-HER2", "MIST-HER2", "resunet"),
        ("IHC4BC-HER2", "MIST-HER2", "asp"),
        ("IHC4BC-HER2", "MIST-HER2", "asp_bci"),
        ("IHC4BC-HER2", "MIST-HER2", "bbdm"),
        # External HER2 -> HER2match across ResUNet, ASP, BBDM
        ("IHC4BC-HER2", "HER2match", "resunet"),
        ("IHC4BC-HER2", "HER2match", "asp"),
        ("IHC4BC-HER2", "HER2match", "bbdm"),
    ]
    rows = []
    for src, ext, gen in tasks:
        for tgt in ("dab_under", "err_v1", "abs_dab_error"):
            rows.append(run_single_task(src, ext, gen, tgt, device="cpu"))

    # Add BH-FDR q-values across all evaluated tasks
    p_br = np.array([r["vs_best_brightness"]["p_boot_two_sided"] for r in rows])
    p_vd = np.array([r["vs_raw_vdab"]["p_boot_two_sided"] for r in rows])
    p_ms = np.array([r["vs_mse_global"]["p_boot_two_sided"] for r in rows])
    p_nb = np.array([r["vs_no_baf"]["p_boot_two_sided"] for r in rows])
    q_br, q_vd, q_ms, q_nb = bh_fdr(p_br), bh_fdr(p_vd), bh_fdr(p_ms), bh_fdr(p_nb)

    flat_csv = []
    for i, r in enumerate(rows):
        r["q_fdr_vs_br"] = float(q_br[i])
        r["q_fdr_vs_vdab"] = float(q_vd[i])
        r["q_fdr_vs_mse"] = float(q_ms[i])
        r["q_fdr_vs_no_baf"] = float(q_nb[i])
        m = r["metrics"]
        flat_csv.append({
            "transfer": r["transfer"], "generator": r["generator"], "target_mode": r["target_mode"],
            "n_wsis": r["n_wsis"],
            "baf_full_rho": round(m["baf_full_4way"]["within_wsi_spearman_mean"], 4),
            "baf_full_rec20": round(m["baf_full_4way"]["recall_at_20pct_worst"], 4),
            "baf_full_red20_pct": round(m["baf_full_4way"]["rel_error_reduction_20pct_review"] * 100, 2),
            "no_baf_rho": round(m["no_baf"]["within_wsi_spearman_mean"], 4),
            "no_unc_rho": round(m["no_unc"]["within_wsi_spearman_mean"], 4),
            "no_cyc_rho": round(m["no_cyc"]["within_wsi_spearman_mean"], 4),
            "no_fm_rho": round(m["no_fm"]["within_wsi_spearman_mean"], 4),
            "mse_global_rho": round(m["mse_global_4way"]["within_wsi_spearman_mean"], 4),
            "best_br_rho": round(m["best_brightness"]["within_wsi_spearman_mean"], 4),
            "raw_vdab_rho": round(m["raw_vdab"]["within_wsi_spearman_mean"], 4),
            "neg_lap_rho": round(m["neg_laplacian"]["within_wsi_spearman_mean"], 4),
            "pure_zbaf_rho": round(m["pure_z_baf"]["within_wsi_spearman_mean"], 4),
            "delta_vs_br": round(r["vs_best_brightness"]["delta_rho"], 4),
            "q_fdr_vs_br": round(float(q_br[i]), 5),
            "delta_vs_vdab": round(r["vs_raw_vdab"]["delta_rho"], 4),
            "q_fdr_vs_vdab": round(float(q_vd[i]), 5),
            "delta_vs_mse": round(r["vs_mse_global"]["delta_rho"], 4),
            "q_fdr_vs_mse": round(float(q_ms[i]), 5),
            "delta_vs_no_baf": round(r["vs_no_baf"]["delta_rho"], 4),
            "q_fdr_vs_no_baf": round(float(q_nb[i]), 5),
        })

    df_out = pd.DataFrame(flat_csv)
    df_out.to_csv(OUT / "v3_table_multimode_baf_auditor.csv", index=False)
    (OUT / "v3_multimode_baf_auditor.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    for mode in ("dab_under", "err_v1", "abs_dab_error"):
        sub = df_out[df_out["target_mode"] == mode]
        n_br = int(((sub["delta_vs_br"] > 0) & (sub["q_fdr_vs_br"] < 0.05)).sum())
        n_vd = int(((sub["delta_vs_vdab"] > 0) & (sub["q_fdr_vs_vdab"] < 0.05)).sum())
        n_ms = int(((sub["delta_vs_mse"] > 0) & (sub["q_fdr_vs_mse"] < 0.05)).sum())
        n_nb = int(((sub["delta_vs_no_baf"] > 0) & (sub["q_fdr_vs_no_baf"] < 0.05)).sum())
        print(f"SUMMARY [{mode:13s}] ({len(sub)} tasks): sig q<0.05 vsBr={n_br}, vsVDAB={n_vd}, vsMSE={n_ms}, vsNoBAF={n_nb} | mean rho={sub['baf_full_rho'].mean():+.3f}")


if __name__ == "__main__":
    main()
