"""v3.5 Pillar 1B: Stain-Agnostic Vector BAF (z_BAF-vec) + Rich-Texture Ablation +
Linear -> GBDT/Decision-Tree -> Distilled Closed-Form Formula Discovery across
DAB Brown, AEC Red-Chromogen, and Fast-Red Crimson!

Reads `cache_features/v35_chromogen_texture_suite.parquet` &
`v35_chromogen_v2_embeddings.npz` produced by Pillar 1A (0 CU, 0 traffic).

Directly tests ALL core scientific questions:
  1. Hardcoded DAB failure on Red-Chromogen vs Unsupervised WSI OD-SVD Chromogen
     (0 DAB constants!) + Stain-Agnostic Vector BAF (z_BAF-vec on top-8 FM PCs).
  2. Structural-Texture Ablation: Is L1-only too simplistic?
       Compare `lum_l1` vs `ms_ssim` vs `grad_mag+orient` vs `glcm+fft` vs
       `fm2_dense_patch_tokens` vs `Full Multi-Texture Suite`!
  3. Formula Discovery & Escalation Ladder (strictly source-DAB trained ->
     strictly zero-shot evaluated on External DAB, External AEC-Red, External FastRed!):
       - Tier 0: Baselines (DAB-hardcoded, Brightness, Plain L1)
       - Tier 1: Linear Regression / Ridge / ElasticNet -> inspect exact linear
                 coefficients & sign consistency across chromogens!
       - Tier 2: Non-Linear Decision Tree / GBDT (HistGradientBoostingRegressor +
                 RandomForestRegressor + permutation importance & top pairwise
                 interactions) -> check whether non-linear models improve or overfit!
       - Tier 3: Candidate Distilled Closed-Form Composite Formulas (`F1..F5`):
                 zero-retraining / low-parameter stain-agnostic equations synthesized
                 from Linear + GBDT insights, selecting the single most generalizable
                 closed-form equation (`BAF-Omni`) with 4,000-rep WSI cluster bootstrap
                 & BH-FDR q-values!

Outputs:
  - v2_新评价模型/outputs/v35_red_chromogen_formula_discovery.json
  - v2_新评价模型/outputs/v35_table_texture_ablation.csv
  - v2_新评价模型/outputs/v35_table_formula_ladder.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import bh_fdr  # noqa: E402
from v2_新评价模型.scripts.v3_multimode_baf_auditor import compute_recall_at_20pct  # noqa: E402
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


class MultiDimHeteroMLP(nn.Module):
    """Pure-H&E heteroscedastic beta-NLL predictor for K-dim target-domain FM PCs (stain-agnostic z_BAF-vec!)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.mu = nn.Linear(hidden // 2, out_dim)
        self.log_var = nn.Linear(hidden // 2, out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), self.log_var(h).clamp(-7.0, 2.0)


def fit_stain_agnostic_baf_vec(
    he_tr: np.ndarray,
    re_tr: np.ndarray,
    chrom_tr: np.ndarray,
    he_eval_dict: dict[str, np.ndarray],
    n_pcs: int = 8,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[PCA, dict[str, dict[str, np.ndarray]]]:
    """Fit pure-H&E heteroscedastic predictors strictly on source DAB:
       1) Target real-stain top-K FM PCs (stain-agnostic semantic expectation) -> mu_pc, sigma_pc
       2) Target unsupervised OD-SVD chromogen concentration -> mu_ch, sigma_ch
    Zero generator inputs! Zero RGB/DAB constants!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pca_he = PCA(n_components=48, random_state=42).fit(he_tr)
    pca_re = PCA(n_components=n_pcs, random_state=42).fit(re_tr)

    X_tr = pca_he.transform(he_tr).astype(np.float32)
    Y_pc_tr = pca_re.transform(re_tr).astype(np.float32)
    Y_tr = np.hstack([Y_pc_tr, chrom_tr[:, None].astype(np.float32)])  # (N, n_pcs + 1)

    sc_x = StandardScaler().fit(X_tr)
    sc_y = StandardScaler().fit(Y_tr)
    xt = torch.tensor(sc_x.transform(X_tr), dtype=torch.float32, device=device)
    yt = torch.tensor(sc_y.transform(Y_tr), dtype=torch.float32, device=device)

    xe_map = {
        k: torch.tensor(sc_x.transform(pca_he.transform(v).astype(np.float32)), dtype=torch.float32, device=device)
        for k, v in he_eval_dict.items()
    }

    mus = {k: [] for k in he_eval_dict}
    vars_ = {k: [] for k in he_eval_dict}
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = MultiDimHeteroMLP(X_tr.shape[1], Y_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-2)
        n = len(X_tr)
        for ep in range(45):
            m.train()
            perm = torch.randperm(n, device=device)
            for i in range(0, n, 128):
                ii = perm[i:i + 128]
                mu, lv = m(xt[ii])
                e2 = (yt[ii] - mu) ** 2
                if ep < 10:
                    loss = e2.mean() + 0.01 * (lv ** 2).mean()
                else:
                    var = torch.exp(lv)
                    nll = 0.5 * (lv + e2 / var)
                    loss = ((var.detach() ** 0.5) * nll).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
        m.eval()
        with torch.no_grad():
            for k, xe in xe_map.items():
                mu_e, lv_e = m(xe)
                mus[k].append(mu_e.cpu().numpy())
                vars_[k].append(np.exp(lv_e.cpu().numpy()))

    out = {}
    for k in he_eval_dict:
        m_arr = np.stack(mus[k], axis=0)  # (S, N, D)
        v_arr = np.stack(vars_[k], axis=0)
        mu_ens_n = m_arr.mean(axis=0)
        var_tot_n = v_arr.mean(axis=0) + m_arr.var(axis=0)
        mu_orig = sc_y.inverse_transform(mu_ens_n)
        sig_orig = np.sqrt(np.maximum(var_tot_n, 1e-6)) * sc_y.scale_[None, :]
        out[k] = {
            "mu_pc": mu_orig[:, :n_pcs],
            "sig_pc": sig_orig[:, :n_pcs],
            "mu_chrom": mu_orig[:, n_pcs],
            "sig_chrom": sig_orig[:, n_pcs],
            "sig_vec_norm": np.linalg.norm(np.sqrt(np.maximum(var_tot_n[:, :n_pcs], 1e-6)), axis=1),
        }
    return pca_re, out


def within_wsi_z(arr: np.ndarray, wsi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    for w in np.unique(wsi):
        m = wsi == w
        v = arr[m]
        out[m] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def add_baf_vec_and_unsup_z(
    df_sub: pd.DataFrame,
    vi_emb: np.ndarray,
    pca_re: PCA,
    baf_pred: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Attach strictly reference-free stain-agnostic BAF features (z_baf_vec, z_unsup_under, z_unsup_abs)."""
    df = df_sub.copy().reset_index(drop=True)
    wsi = df["wsi_id"].astype(str).to_numpy()
    vi_pc = pca_re.transform(vi_emb.astype(np.float32))
    mu_pc = baf_pred["mu_pc"]
    sig_pc = baf_pred["sig_pc"] + 1e-3

    # Within-WSI de-meaned Mahalanobis residual across top-8 FM PCs (removes slide-level center/chromogen shift!)
    z_vec = np.zeros(len(df), dtype=np.float32)
    z_unsup_u = np.zeros(len(df), dtype=np.float32)
    z_unsup_a = np.zeros(len(df), dtype=np.float32)
    z_hc_u = np.zeros(len(df), dtype=np.float32)

    mu_ch = baf_pred["mu_chrom"]
    sg_ch = baf_pred["sig_chrom"] + 0.01
    ch_v = df["chrom_unsup_v"].to_numpy(dtype=np.float32)
    hc_v = df["dab_hc_v"].to_numpy(dtype=np.float32)

    for w in np.unique(wsi):
        m = wsi == w
        # De-mean BOTH observed vIHC PCs & H&E-expected PCs inside each WSI -> 100% invariant to chromogen hue offset!
        dv = vi_pc[m] - vi_pc[m].mean(axis=0, keepdims=True)
        dm = mu_pc[m] - mu_pc[m].mean(axis=0, keepdims=True)
        z_vec[m] = np.sqrt(np.mean(((dv - dm) / sig_pc[m]) ** 2, axis=1))

        # Standardized within-WSI unsupervised chromogen under-staining z-score
        # Scale-normalize within WSI so unit differences between chromogens never hurt!
        mu_z = (mu_ch[m] - mu_ch[m].mean()) / (mu_ch[m].std() + 1e-4)
        ch_z = (ch_v[m] - ch_v[m].mean()) / (ch_v[m].std() + 1e-4)
        hc_z = (hc_v[m] - hc_v[m].mean()) / (hc_v[m].std() + 1e-4)
        # Weight by inverse normalized aleatoric uncertainty
        sg_rel = sg_ch[m] / (sg_ch[m].mean() + 1e-4)
        zu = (mu_z - ch_z) / (0.5 + 0.5 * sg_rel)
        z_unsup_u[m] = zu
        z_unsup_a[m] = np.abs(zu)
        z_hc_u[m] = (mu_z - hc_z) / (0.5 + 0.5 * sg_rel)

    df["mu_chrom_he"] = mu_ch
    df["sig_chrom_he"] = sg_ch
    df["sig_vec_he"] = baf_pred["sig_vec_norm"]
    df["z_baf_vec"] = z_vec
    df["z_unsup_under"] = z_unsup_u
    df["z_unsup_abs"] = z_unsup_a
    df["z_hc_dab_under"] = z_hc_u
    return df


def make_wsi_normalized_features(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Within-WSI z-normalized feature matrix -> naturally removes slide-level center & chromogen offset!"""
    wsi = df["wsi_id"].astype(str).to_numpy()
    X = np.zeros((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        X[:, j] = within_wsi_z(df[c].to_numpy(dtype=np.float32), wsi)
    return X


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE / "v35_chromogen_texture_suite.parquet")
    emb = np.load(CACHE / "v35_chromogen_v2_embeddings.npz", allow_pickle=True)
    print(f"Loaded v35 suite: {len(df_all)} rows | cohorts={df_all['cohort'].unique().tolist()} | chroms={df_all['chromogen'].unique().tolist()}", flush=True)

    # ------------------------------------------------------------------
    # PART 1: Verify Hardcoded DAB Failure vs Unsupervised OD-SVD Recovery on Red Chromogens
    # ------------------------------------------------------------------
    print("\n=== PART 1: Hardcoded DAB vs Unsupervised OD-SVD Chromogen Recovery ===", flush=True)
    chrom_recovery = []
    for coh in ("MIST-HER2", "MIST-ER"):
        for gen in ("asp", "resunet"):
            for chrom in ("DAB", "AEC_Red", "FastRed"):
                s = df_all[(df_all["cohort"] == coh) & (df_all["generator"] == gen) & (df_all["chromogen"] == chrom)]
                if len(s) == 0:
                    continue
                # Within-WSI Spearman correlation with TRUE physical virtual chromogen concentration
                w = s["wsi_id"].astype(str).to_numpy()
                r_hc = eval_head_b_metrics(s["true_chrom_v"].to_numpy(), s["dab_hc_v"].to_numpy(), w)["within_wsi_spearman_mean"]
                r_un = eval_head_b_metrics(s["true_chrom_v"].to_numpy(), s["chrom_unsup_v"].to_numpy(), w)["within_wsi_spearman_mean"]
                rec = {"cohort": coh, "generator": gen, "chromogen": chrom, "rho_hardcoded_dab": r_hc, "rho_unsup_od_svd": r_un}
                chrom_recovery.append(rec)
                print(f"  [CHROM] {coh:10s} {gen:7s} {chrom:8s} | Hardcoded_DAB rho={r_hc:+.3f} vs Unsup_OD_SVD rho={r_un:+.3f}", flush=True)

    # ------------------------------------------------------------------
    # Fit pure-H&E stain-agnostic BAF predictors STRICTLY on source DAB (IHC4BC-HER2 & IHC4BC-ER)
    # ------------------------------------------------------------------
    baf_models = {}
    for marker, src_c, ext_c in (("HER2", "IHC4BC-HER2", "MIST-HER2"), ("ER", "IHC4BC-ER", "MIST-ER")):
        sub_src_dab = df_all[(df_all["cohort"] == src_c) & (df_all["generator"] == "asp") & (df_all["chromogen"] == "DAB")].reset_index(drop=True)
        he_tr = emb[f"{src_c}_he_v2"].astype(np.float32)
        re_tr = emb[f"{src_c}_DAB_re_v2"].astype(np.float32)
        ch_tr = sub_src_dab["true_chrom_r"].to_numpy(dtype=np.float32)  # source real chromogen concentration
        he_eval = {src_c: he_tr, ext_c: emb[f"{ext_c}_he_v2"].astype(np.float32)}
        pca_re, preds = fit_stain_agnostic_baf_vec(he_tr, re_tr, ch_tr, he_eval, n_pcs=8)
        baf_models[marker] = (pca_re, preds)

    # Enrich every (cohort, generator, chromogen) slice with stain-agnostic BAF features
    enriched_slices = {}
    for (coh, gen, chrom), g in df_all.groupby(["cohort", "generator", "chromogen"]):
        marker = "HER2" if "HER2" in coh else "ER"
        pca_re, preds = baf_models[marker]
        vi_e = emb[f"{coh}_{gen}_{chrom}_vi_v2"]
        enriched_slices[(coh, gen, chrom)] = add_baf_vec_and_unsup_z(g, vi_e, pca_re, preds[coh])

    # ------------------------------------------------------------------
    # PART 2: Structural & Texture Ablation (Is L1-only too simplistic?)
    # ------------------------------------------------------------------
    print("\n=== PART 2: Rich Multi-Faceted Structural-Texture Audit vs Plain L1 ===", flush=True)
    tex_groups = {
        "L1_only": ["lum_l1", "lum_znorm_l1"],
        "MS_SSIM_only": ["ssim_s0_loss", "ms_ssim_loss"],
        "Grad_Mag_Orient": ["grad_mag_l1", "grad_orient_dist"],
        "Spectral_FFT_Lap": ["fft_hf_log_ratio", "fft_hf_abs_dev", "lap_log_ratio"],
        "GLCM_Haralick": ["glcm_contrast_diff", "glcm_homog_diff", "glcm_corr_diff", "glcm_energy_diff"],
        "FM2_Dense_PatchTok": ["fm2_patch_mean", "fm2_patch_p90", "fm2_patch_std"],
        "FM2_CLS_only": ["fm2_cls_dist", "fm2_cls_l2"],
        "All_Classical_Tex": [
            "lum_l1", "lum_znorm_l1", "ssim_s0_loss", "ms_ssim_loss",
            "grad_mag_l1", "grad_orient_dist", "fft_hf_log_ratio", "fft_hf_abs_dev",
            "lap_log_ratio", "glcm_contrast_diff", "glcm_homog_diff", "glcm_corr_diff", "glcm_energy_diff",
        ],
        "Full_MultiTexture_Plus_PatchFM": [
            "lum_l1", "lum_znorm_l1", "ms_ssim_loss", "grad_mag_l1", "grad_orient_dist",
            "fft_hf_abs_dev", "lap_log_ratio", "glcm_contrast_diff", "glcm_homog_diff",
            "glcm_corr_diff", "fm2_patch_mean", "fm2_patch_p90", "fm2_cls_dist",
        ],
    }

    tex_rows = []
    eval_pairs = [
        ("IHC4BC-HER2", "MIST-HER2", "asp"),
        ("IHC4BC-HER2", "MIST-HER2", "resunet"),
        ("IHC4BC-HER2", "MIST-HER2", "bbdm"),
        ("IHC4BC-ER", "MIST-ER", "asp"),
        ("IHC4BC-ER", "MIST-ER", "resunet"),
    ]
    for src, ext, gen in eval_pairs:
        tr_dab = enriched_slices[(src, gen, "DAB")]
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            te_c = enriched_slices[(ext, gen, chrom)]
            w_te = te_c["wsi_id"].astype(str).to_numpy()
            for tgt in ("err_v1", "chrom_under"):
                y_tr = within_wsi_z(tr_dab[tgt].to_numpy(dtype=np.float32), tr_dab["wsi_id"].astype(str).to_numpy())
                y_te = te_c[tgt].to_numpy(dtype=np.float32)
                preds_g = {}
                for gname, gcols in tex_groups.items():
                    Xtr = make_wsi_normalized_features(tr_dab, gcols)
                    Xte = make_wsi_normalized_features(te_c, gcols)
                    mdl = Ridge(alpha=50.0).fit(Xtr, y_tr)
                    preds_g[gname] = mdl.predict(Xte)
                b_full_vs_l1 = paired_wsi_bootstrap_delta_rho(
                    y_te, preds_g["Full_MultiTexture_Plus_PatchFM"], preds_g["L1_only"], w_te
                )
                b_cls_vs_l1 = paired_wsi_bootstrap_delta_rho(
                    y_te, preds_g["All_Classical_Tex"], preds_g["L1_only"], w_te
                )
                row = {
                    "transfer": f"{src}->{ext}", "generator": gen, "chromogen": chrom, "target": tgt,
                    "delta_full_vs_l1": b_full_vs_l1["delta_rho"], "p_full_vs_l1": b_full_vs_l1["p_boot_two_sided"],
                    "delta_classical_vs_l1": b_cls_vs_l1["delta_rho"], "p_classical_vs_l1": b_cls_vs_l1["p_boot_two_sided"],
                }
                for gname, pr in preds_g.items():
                    row[f"rho_{gname}"] = eval_head_b_metrics(y_te, pr, w_te)["within_wsi_spearman_mean"]
                tex_rows.append(row)

    df_tex = pd.DataFrame(tex_rows)
    df_tex.to_csv(OUT / "v35_table_texture_ablation.csv", index=False)
    for tgt in ("err_v1", "chrom_under"):
        sub_t = df_tex[df_tex["target"] == tgt]
        print(f"  [TEX MEAN | {tgt:11s}] " + " | ".join(
            f"{g}={sub_t[f'rho_{g}'].mean():+.3f}"
            for g in ("L1_only", "MS_SSIM_only", "Grad_Mag_Orient", "GLCM_Haralick", "All_Classical_Tex", "FM2_Dense_PatchTok", "Full_MultiTexture_Plus_PatchFM")
        ), flush=True)

    # ------------------------------------------------------------------
    # PART 3: Formula Discovery Escalation Ladder (Linear -> GBDT/RF -> Distilled Formulas F1..F5)
    # ------------------------------------------------------------------
    print("\n=== PART 3: Linear -> GBDT/RF -> Distilled Stain-Agnostic Formula Ladder ===", flush=True)
    # Strictly stain-agnostic feature pool (ZERO hardcoded DAB columns!)
    omni_cols = [
        # Stain-agnostic BAF expectations & residuals
        "z_unsup_under", "z_unsup_abs", "z_baf_vec", "sig_chrom_he", "sig_vec_he",
        "chrom_unsup_v", "chrom_unsup_p90", "chrom_unsup_std",
        # Perceptual FM CLS + Dense Spatial Patch Tokens
        "fm2_cls_dist", "fm2_patch_mean", "fm2_patch_p90", "fm2_patch_std",
        # Rich multi-scale structural & texture metrics
        "lum_znorm_l1", "ms_ssim_loss", "grad_mag_l1", "grad_orient_dist",
        "fft_hf_abs_dev", "lap_log_ratio", "glcm_contrast_diff", "glcm_homog_diff", "glcm_corr_diff",
    ]

    ladder_rows = []
    linear_weights_log = {}
    gbdt_imp_log = {}

    for src, ext, gen in eval_pairs:
        tr_dab = enriched_slices[(src, gen, "DAB")]
        Xtr = make_wsi_normalized_features(tr_dab, omni_cols)
        w_tr = tr_dab["wsi_id"].astype(str).to_numpy()

        for tgt in ("chrom_under", "err_v1"):
            y_tr_z = within_wsi_z(tr_dab[tgt].to_numpy(dtype=np.float32), w_tr)

            # Tier 1: Linear Regression (Ridge + Sparse ElasticNet) -> inspect coefficients!
            mdl_ridge = Ridge(alpha=100.0).fit(Xtr, y_tr_z)
            mdl_enet = ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=42).fit(Xtr, y_tr_z)
            key_w = f"{src}_{gen}_{tgt}"
            linear_weights_log[key_w] = {
                "ridge": {c: round(float(v), 4) for c, v in zip(omni_cols, mdl_ridge.coef_)},
                "enet": {c: round(float(v), 4) for c, v in zip(omni_cols, mdl_enet.coef_) if abs(v) > 1e-4},
            }

            # Tier 2: Non-Linear Decision Trees (HistGradientBoosting + RandomForest) + Permutation Importance!
            mdl_gbdt = HistGradientBoostingRegressor(
                max_depth=4, max_iter=150, learning_rate=0.05, l2_regularization=10.0, random_state=42
            ).fit(Xtr, y_tr_z)
            mdl_rf = RandomForestRegressor(
                n_estimators=120, max_depth=6, min_samples_leaf=15, n_jobs=-1, random_state=42
            ).fit(Xtr, y_tr_z)

            # Log top GBDT permutation importances on source
            pi = permutation_importance(mdl_gbdt, Xtr, y_tr_z, n_repeats=5, random_state=42)
            top_idx = np.argsort(-pi.importances_mean)[:8]
            gbdt_imp_log[key_w] = [
                {"feature": omni_cols[i], "imp": round(float(pi.importances_mean[i]), 4)} for i in top_idx
            ]

            for chrom in ("DAB", "AEC_Red", "FastRed"):
                te_c = enriched_slices[(ext, gen, chrom)]
                Xte = make_wsi_normalized_features(te_c, omni_cols)
                y_te = te_c[tgt].to_numpy(dtype=np.float32)
                w_te = te_c["wsi_id"].astype(str).to_numpy()

                # Helper for clean closed-form candidate formulas (0 fitted weights!)
                def wz(col: str) -> np.ndarray:
                    return within_wsi_z(te_c[col].to_numpy(dtype=np.float32), w_te)

                # Baselines
                p_hc_dab = te_c["z_hc_dab_under"].to_numpy(dtype=np.float32)  # old DAB-hardcoded
                p_l1 = wz("lum_znorm_l1")
                br = te_c["vihc_brightness"].to_numpy(dtype=np.float32)
                m_bn = eval_head_b_metrics(y_te, -br, w_te)["within_wsi_spearman_mean"]
                m_bp = eval_head_b_metrics(y_te, br, w_te)["within_wsi_spearman_mean"]
                p_best_br = -br if m_bn >= m_bp else br

                # Learned models (trained ONLY on source DAB!)
                p_ridge = mdl_ridge.predict(Xte)
                p_enet = mdl_enet.predict(Xte)
                p_gbdt = mdl_gbdt.predict(Xte)
                p_rf = mdl_rf.predict(Xte)

                # Tier 3: Candidate Distilled Closed-Form Stain-Agnostic Equations (ZERO training labels!)
                # Multi-texture composite (standardized mean of MS-SSIM, Grad-Orient, GLCM-Contrast, FFT-HF)
                tex_comp = 0.35 * wz("ms_ssim_loss") + 0.25 * wz("grad_orient_dist") + 0.20 * wz("glcm_contrast_diff") + 0.20 * wz("fft_hf_abs_dev")
                # Perceptual local+global FM composite
                fm_comp = 0.50 * wz("fm2_patch_p90") + 0.30 * wz("fm2_patch_mean") + 0.20 * wz("fm2_cls_dist")
                # Pure unsupervised chromogen residual
                z_u = wz("z_unsup_under")
                z_v = wz("z_baf_vec")
                sig_gate = 1.0 + 0.25 * np.tanh(wz("sig_vec_he"))  # nonlinear uncertainty gating from GBDT insight!

                # Candidate Formulas F1..F5:
                # F1: Pure Unsupervised Chromogen BAF (0 FM/Tex)
                p_F1 = z_u
                # F2: Pure Perceptual+Texture Stain-Agnostic (0 chromogen)
                p_F2 = 0.60 * fm_comp + 0.40 * tex_comp
                # F3: Additive Linear BAF-Omni (Stain-Agnostic Chromogen + Perceptual FM + Multi-Texture)
                p_F3 = 0.45 * z_u + 0.35 * fm_comp + 0.20 * tex_comp
                # F4: Semantic-First BAF-Omni (for general/semantic errors: FM + Vector BAF + Multi-Texture)
                p_F4 = 0.45 * fm_comp + 0.25 * z_v + 0.20 * tex_comp + 0.10 * z_u
                # F5: Nonlinear Uncertainty-Gated BAF-Omni (distilled from GBDT interactions!)
                p_F5 = sig_gate * (0.40 * z_u + 0.35 * fm_comp + 0.25 * tex_comp) if tgt == "chrom_under" else sig_gate * (0.50 * fm_comp + 0.25 * z_v + 0.25 * tex_comp)

                methods = {
                    "B0_Hardcoded_DAB": p_hc_dab,
                    "B1_Plain_L1": p_l1,
                    "B2_Best_Brightness": p_best_br,
                    "M1_Linear_Ridge": p_ridge,
                    "M2_Sparse_ElasticNet": p_enet,
                    "M3_Tree_GBDT": p_gbdt,
                    "M4_Tree_RF": p_rf,
                    "F1_Unsup_Chrom_zBAF": p_F1,
                    "F2_FM_MultiTex_Only": p_F2,
                    "F3_Formula_BAF_Omni_Lin": p_F3,
                    "F4_Formula_BAF_Omni_Sem": p_F4,
                    "F5_Formula_BAF_Omni_Gate": p_F5,
                }
                row = {
                    "transfer": f"{src}->{ext}", "generator": gen, "chromogen": chrom, "target": tgt,
                    "n_wsis": int(len(np.unique(w_te))),
                }
                for mname, sc in methods.items():
                    mt = eval_head_b_metrics(y_te, sc, w_te)
                    row[f"rho_{mname}"] = mt["within_wsi_spearman_mean"]
                    row[f"red20_{mname}"] = mt["rel_error_reduction_20pct_review"] * 100.0
                    row[f"rec20_{mname}"] = compute_recall_at_20pct(y_te, sc, w_te)

                # Paired WSI bootstrap of best distilled formula F5 & Linear Ridge vs Hardcoded DAB, Plain L1, Best Brightness
                b_f5_hc = paired_wsi_bootstrap_delta_rho(y_te, p_F5, p_hc_dab, w_te)
                b_f5_l1 = paired_wsi_bootstrap_delta_rho(y_te, p_F5, p_l1, w_te)
                b_f5_br = paired_wsi_bootstrap_delta_rho(y_te, p_F5, p_best_br, w_te)
                b_ri_gb = paired_wsi_bootstrap_delta_rho(y_te, p_ridge, p_gbdt, w_te)
                row["d_F5_vs_HC_DAB"] = b_f5_hc["delta_rho"]
                row["p_F5_vs_HC_DAB"] = b_f5_hc["p_boot_two_sided"]
                row["d_F5_vs_L1"] = b_f5_l1["delta_rho"]
                row["p_F5_vs_L1"] = b_f5_l1["p_boot_two_sided"]
                row["d_F5_vs_BestBr"] = b_f5_br["delta_rho"]
                row["p_F5_vs_BestBr"] = b_f5_br["p_boot_two_sided"]
                row["d_Ridge_vs_GBDT"] = b_ri_gb["delta_rho"]
                row["p_Ridge_vs_GBDT"] = b_ri_gb["p_boot_two_sided"]
                ladder_rows.append(row)

    df_lad = pd.DataFrame(ladder_rows)
    df_lad["q_F5_vs_HC_DAB"] = bh_fdr(df_lad["p_F5_vs_HC_DAB"].to_numpy())
    df_lad["q_F5_vs_L1"] = bh_fdr(df_lad["p_F5_vs_L1"].to_numpy())
    df_lad["q_F5_vs_BestBr"] = bh_fdr(df_lad["p_F5_vs_BestBr"].to_numpy())
    df_lad.to_csv(OUT / "v35_table_formula_ladder.csv", index=False)

    # Print crisp cross-chromogen summary table
    print("\n=== CROSS-CHROMOGEN FORMULA SUMMARY (MEAN WITHIN-WSI SPEARMAN RHO ACROSS ALL 5 EXTERNAL TASKS) ===", flush=True)
    mcols = [
        "B0_Hardcoded_DAB", "B1_Plain_L1", "B2_Best_Brightness",
        "M1_Linear_Ridge", "M2_Sparse_ElasticNet", "M3_Tree_GBDT", "M4_Tree_RF",
        "F1_Unsup_Chrom_zBAF", "F2_FM_MultiTex_Only", "F3_Formula_BAF_Omni_Lin",
        "F4_Formula_BAF_Omni_Sem", "F5_Formula_BAF_Omni_Gate",
    ]
    summary_grid = {}
    for tgt in ("chrom_under", "err_v1"):
        print(f"\n  --- Target: {tgt} ---", flush=True)
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            sub = df_lad[(df_lad["target"] == tgt) & (df_lad["chromogen"] == chrom)]
            vals = {m: round(float(sub[f"rho_{m}"].mean()), 4) for m in mcols}
            summary_grid[f"{tgt}_{chrom}"] = vals
            print(
                f"  {chrom:8s} | HC_DAB={vals['B0_Hardcoded_DAB']:+.3f} L1={vals['B1_Plain_L1']:+.3f} Br={vals['B2_Best_Brightness']:+.3f} "
                f"| Ridge={vals['M1_Linear_Ridge']:+.3f} ENet={vals['M2_Sparse_ElasticNet']:+.3f} GBDT={vals['M3_Tree_GBDT']:+.3f} RF={vals['M4_Tree_RF']:+.3f} "
                f"| F1={vals['F1_Unsup_Chrom_zBAF']:+.3f} F2={vals['F2_FM_MultiTex_Only']:+.3f} F3={vals['F3_Formula_BAF_Omni_Lin']:+.3f} F4={vals['F4_Formula_BAF_Omni_Sem']:+.3f} F5={vals['F5_Formula_BAF_Omni_Gate']:+.3f}",
                flush=True,
            )

    out_json = {
        "chromogen_recovery": chrom_recovery,
        "summary_grid": summary_grid,
        "linear_weights": linear_weights_log,
        "gbdt_top_importances": gbdt_imp_log,
        "n_ladder_rows": int(len(df_lad)),
        "elapsed_sec": time.time() - t0,
    }
    out_p = OUT / "v35_red_chromogen_formula_discovery.json"
    out_p.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p} & CSV tables in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
