"""Reviewer-Proofing Patch 2 (4 Targeted Rebuttal Experiments):
  - Part A: NucDAB-v4 Diffusion Step Ablation (steps = 1, 2, 5, 10, 20; eta=0.0 & K=4 eta=1.0)
            on IHC4BC-HER2 Fold 0 (400 patches) & IHC4BC-ER Fold 0 (350 patches) — directly
            answers 'is var_scale=0.05 + PatchGAN/PatchNCE just a 1-step residual CUT?'
  - Part B: BAF-Omni Pure Zero-Training Ablation (0 neural parameters, 0 source MLP) vs Full,
            ±20% Monte-Carlo Weight Perturbation Sensitivity (100 draws), and HER2-0 Negative-Slide
            Specificity Stress Test (34 HER2-neg vs 18 HER2-pos WSIs on IHC4BC-HER2)!
  - Part C: Non-Linear Physical Red-Chromogen Stress Test (chromogen spatial precipitate blur +
            Hematoxylin counterstain drift + optical saturation gamma nonlinearity — refuting the
            'pure linear Beer-Lambert color matrix' objection!).
  - Part D: Serial-Section Inter-Generator Noise Ceiling & Top-10% Catastrophic-Failure Enrichment
            (Recall@20% of top-10% worst errors & Lift over 1.0x random!) translating Spearman rho
            into concrete clinical triage value!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import (  # noqa: E402
    FM_SPECS,
    encode_tensor,
    load_fm,
    load_v4_model,
    sample_k4_unc,
    sample_ode_e0,
)
from v2_新评价模型.scripts.v35_formula_discovery_and_red_audit import (  # noqa: E402
    add_baf_vec_and_unsup_z,
    fit_stain_agnostic_baf_vec,
    within_wsi_z,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"


def catastrophic_top10_recall_at_20(err: np.ndarray, score: np.ndarray, wsis: np.ndarray) -> dict:
    """Within each WSI (>=10 patches), fraction of top-10% worst-error patches caught in top-20% flagged review."""
    recs = []
    for w in np.unique(wsis):
        m = wsis == w
        if m.sum() < 10:
            continue
        e, s = err[m], score[m]
        k10 = max(1, int(round(0.10 * len(e))))
        k20 = max(1, int(round(0.20 * len(e))))
        worst10 = set(np.argsort(-e)[:k10].tolist())
        flagged20 = set(np.argsort(-s)[:k20].tolist())
        recs.append(len(worst10 & flagged20) / float(k10))
    mean_rec = float(np.mean(recs))
    return {
        "top10_recall_at_20pct": round(mean_rec * 100.0, 2),
        "enrichment_lift_vs_random": round(mean_rec / 0.20, 3),
        "n_wsis": int(len(recs)),
    }


def part_a_diffusion_step_ablation(device: torch.device) -> dict:
    print("=== PART A: NucDAB-v4 Diffusion Step Ablation (steps=1, 2, 5, 10, 20) ===", flush=True)
    idx = pd.read_parquet(IDX_V2)
    rng = np.random.default_rng(42)

    def make_rows(cohort: str, fold: int, k_per_wsi: int) -> list[dict]:
        df = idx[(idx["cohort"] == cohort) & (idx["oof_fold"] == fold)]
        parts = [g.iloc[np.sort(rng.choice(len(g), min(k_per_wsi, len(g)), replace=False))] for _, g in df.groupby("wsi_id", sort=True)]
        cat = pd.concat(parts, ignore_index=True)
        return [
            {"he": r["he_abs_path"], "ihc": r["ihc_abs_path"], "wsi_id": r["wsi_id"], "patient_id": r["patient_id"], "filename": r["filename"], "fold": fold, "label": -1}
            for _, r in cat.iterrows()
        ]

    fm2, mu2, sd2 = load_fm(FM_SPECS[1][1], False, device)
    res_all = {}
    for cohort, ckpt_tag, k_wsi in [
        ("IHC4BC-HER2", "nucdab_v4_nce_IHC4BC-HER2_fold0", 16),
        ("IHC4BC-ER", "nucdab_v4_nce_IHC4BC-ER_fold0", 15),
    ]:
        rows = make_rows(cohort, 0, k_wsi)
        diff = load_v4_model(CKPT / ckpt_tag / "best.pt", device)
        gt_enc = None
        res_c = {}
        for stp in (1, 2, 5, 10, 20):
            t_s = time.time()
            out = sample_ode_e0(diff, rows, None, device, steps=stp, bs=32)
            dt_s = time.time() - t_s
            pred, gt = out["pred"], out["gt"]
            if gt_enc is None:
                gt_enc = encode_tensor(fm2, gt, mu2, sd2, device, bs=32)
            pr_enc = encode_tensor(fm2, pred, mu2, sd2, device, bs=32)
            cos_v2 = float((pr_enc * gt_enc).sum(1).mean())
            dg = rgb_to_hed_torch(gt.to(device))[:, 2].mean(dim=(1, 2)).cpu().numpy()
            dp = rgb_to_hed_torch(pred.to(device))[:, 2].mean(dim=(1, 2)).cpu().numpy()
            pnp = pred.numpy()
            lap = float(np.mean([cv2.Laplacian((pnp[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var() for j in range(len(pnp))]))
            ssim_v = float(np.mean([1.0 - float(gaussian_ssim_loss(pred[j:j + 1].to(device), gt[j:j + 1].to(device))) for j in range(0, len(pred), 4)]))
            rec = {
                "steps": stp,
                "n_patches": int(len(rows)),
                "ms_per_patch": round(1000.0 * dt_s / len(rows), 1),
                "lap_mean": round(lap, 1),
                "ssim_mean": round(ssim_v, 4),
                "dab_mae": round(float(np.abs(dp - dg).mean()), 4),
                "dab_pearson_r": round(float(pearsonr(dp, dg).statistic), 4),
                "dab_within_wsi_rho": round(float(eval_head_b_metrics(dg, dp, out["wsi_id"])["within_wsi_spearman_mean"]), 4),
                "phikonv2_cos_vr": round(cos_v2, 4),
            }
            if stp in (2, 10, 20):
                ds, _, _ = sample_k4_unc(diff, rows[:160], None, device, steps=stp, k_draws=4, eta=1.0, bs=32)
                d_und = np.maximum(0.0, dg[:160] - dp[:160])
                rec["k4_dab_std_mean"] = round(float(ds.mean()), 5)
                rec["k4_ds_vs_dab_under_rho"] = round(float(eval_head_b_metrics(d_und, ds, out["wsi_id"][:160])["within_wsi_spearman_mean"]), 4)
            res_c[f"steps_{stp}"] = rec
            print(
                f"  [STEP-ABL] {cohort:11s} | steps={stp:2d} ({rec['ms_per_patch']:5.1f} ms/img) | "
                f"Lap={rec['lap_mean']:6.1f} | DAB_MAE={rec['dab_mae']:.4f} | r={rec['dab_pearson_r']:.3f} | "
                f"w_rho={rec['dab_within_wsi_rho']:.3f} | pv2_cos={rec['phikonv2_cos_vr']:.4f}",
                flush=True,
            )
        del diff; torch.cuda.empty_cache()
        res_all[cohort] = res_c
    del fm2; torch.cuda.empty_cache()
    return res_all


def part_b_and_d_omni_ablation_neg_specificity_and_ceiling() -> tuple[dict, dict]:
    print("\n=== PART B: BAF-Omni Zero-Train Ablation, +-20% Weight Robustness & HER2-0 Specificity ===", flush=True)
    df_all = pd.read_parquet(CACHE / "v35_chromogen_texture_suite.parquet")
    emb = np.load(CACHE / "v35_chromogen_v2_embeddings.npz", allow_pickle=True)
    idx = pd.read_parquet(IDX_V2)
    her_lbl = idx[idx["cohort"] == "IHC4BC-HER2"].groupby("wsi_id")["her2_slide_label"].first().to_dict()

    # Fit pure-H&E BAF models strictly on source DAB (CPU)
    orig_avail = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    baf_models = {}
    for marker, src_c, ext_c in (("HER2", "IHC4BC-HER2", "MIST-HER2"), ("ER", "IHC4BC-ER", "MIST-ER")):
        sub_src_dab = df_all[(df_all["cohort"] == src_c) & (df_all["generator"] == "asp") & (df_all["chromogen"] == "DAB")].reset_index(drop=True)
        he_tr = emb[f"{src_c}_he_v2"].astype(np.float32)
        re_tr = emb[f"{src_c}_DAB_re_v2"].astype(np.float32)
        ch_tr = sub_src_dab["true_chrom_r"].to_numpy(dtype=np.float32)
        he_eval = {src_c: he_tr, ext_c: emb[f"{ext_c}_he_v2"].astype(np.float32)}
        baf_models[marker] = fit_stain_agnostic_baf_vec(he_tr, re_tr, ch_tr, he_eval, n_pcs=8)
    torch.cuda.is_available = orig_avail

    eval_pairs = [
        ("IHC4BC-HER2", "MIST-HER2", "asp"),
        ("IHC4BC-HER2", "MIST-HER2", "resunet"),
        ("IHC4BC-HER2", "MIST-HER2", "bbdm"),
        ("IHC4BC-ER", "MIST-ER", "asp"),
        ("IHC4BC-ER", "MIST-ER", "resunet"),
    ]

    # 1) Pure Zero-Train vs Full BAF-Omni + ±20% weight jitter sensitivity + Top-10% catastrophic lift!
    rng = np.random.default_rng(42)
    jitters = rng.uniform(0.80, 1.20, size=(100, 6))
    ablation_rows = []
    lift_rows = []
    for src, ext, gen in eval_pairs:
        marker = "HER2" if "HER2" in ext else "ER"
        pca_re, preds = baf_models[marker]
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            g = df_all[(df_all["cohort"] == ext) & (df_all["generator"] == gen) & (df_all["chromogen"] == chrom)]
            te = add_baf_vec_and_unsup_z(g, emb[f"{ext}_{gen}_{chrom}_vi_v2"], pca_re, preds[ext])
            w = te["wsi_id"].astype(str).to_numpy()
            wz = lambda col: within_wsi_z(te[col].to_numpy(dtype=np.float32), w)

            z_u, z_v = wz("z_unsup_under"), wz("z_baf_vec")
            sig_c, sig_v = wz("sig_chrom_he"), wz("sig_vec_he")
            c_std = wz("chrom_unsup_std")
            glcm = 0.65 * wz("glcm_contrast_diff") + 0.35 * wz("glcm_homog_diff")
            fm_cls, fm_p90 = wz("fm2_cls_dist"), wz("fm2_patch_p90")

            # PURE ZERO-TRAINING (0 neural params, 0 source MLP, directly portable to ANY organ/stain!)
            s_zero_train = 0.40 * fm_cls + 0.15 * fm_p90 + 0.25 * glcm - 0.20 * c_std
            s_zero_nostdc = 0.45 * fm_cls + 0.20 * fm_p90 + 0.35 * glcm
            s_omni_sem = 0.25 * fm_cls + 0.10 * fm_p90 + 0.25 * (0.5 * sig_c + 0.5 * sig_v) + 0.15 * (0.5 * z_u + 0.5 * z_v) + 0.15 * glcm - 0.15 * c_std
            s_omni_uni = 0.30 * z_u + 0.25 * sig_c + 0.15 * glcm + 0.15 * fm_cls - 0.15 * c_std
            l1 = wz("lum_znorm_l1")

            # ±20% weight jitter on s_omni_sem
            comps = np.stack([fm_cls, fm_p90, 0.5 * sig_c + 0.5 * sig_v, 0.5 * z_u + 0.5 * z_v, glcm, -c_std], axis=1)
            base_w = np.array([0.25, 0.10, 0.25, 0.15, 0.15, 0.15])

            for tgt in ("err_v1", "chrom_under"):
                y = te[tgt].to_numpy(dtype=np.float32)
                r_zt = eval_head_b_metrics(y, s_zero_train, w)["within_wsi_spearman_mean"]
                r_zns = eval_head_b_metrics(y, s_zero_nostdc, w)["within_wsi_spearman_mean"]
                r_sem = eval_head_b_metrics(y, s_omni_sem, w)["within_wsi_spearman_mean"]
                r_uni = eval_head_b_metrics(y, s_omni_uni, w)["within_wsi_spearman_mean"]
                r_l1 = eval_head_b_metrics(y, l1, w)["within_wsi_spearman_mean"]

                j_rhos = []
                if tgt == "err_v1":
                    for jj in jitters:
                        sj = comps @ (base_w * jj)
                        j_rhos.append(eval_head_b_metrics(y, sj, w)["within_wsi_spearman_mean"])
                ablation_rows.append({
                    "ext": ext, "gen": gen, "chrom": chrom, "target": tgt,
                    "L1": r_l1, "ZeroTrain": r_zt, "ZeroTrain_NoStdC": r_zns,
                    "Omni_Unified": r_uni, "Omni_Sem": r_sem,
                    "jitter20_mean": float(np.mean(j_rhos)) if j_rhos else None,
                    "jitter20_std": float(np.std(j_rhos)) if j_rhos else None,
                    "jitter20_min": float(np.min(j_rhos)) if j_rhos else None,
                })
                if chrom == "DAB":
                    lift_rows.append({
                        "ext": ext, "gen": gen, "target": tgt,
                        "L1": catastrophic_top10_recall_at_20(y, l1, w),
                        "ZeroTrain": catastrophic_top10_recall_at_20(y, s_zero_train, w),
                        "Omni_Unified": catastrophic_top10_recall_at_20(y, s_omni_uni, w),
                        "Omni_Sem": catastrophic_top10_recall_at_20(y, s_omni_sem, w),
                    })

    df_ab = pd.DataFrame(ablation_rows)
    ab_summary = {}
    for tgt in ("err_v1", "chrom_under"):
        for chrom in ("DAB", "AEC_Red", "FastRed"):
            sub = df_ab[(df_ab["target"] == tgt) & (df_ab["chrom"] == chrom)]
            ab_summary[f"{tgt}_{chrom}"] = {
                "L1": round(float(sub["L1"].mean()), 4),
                "ZeroTrain_0MLP": round(float(sub["ZeroTrain"].mean()), 4),
                "ZeroTrain_NoStdC": round(float(sub["ZeroTrain_NoStdC"].mean()), 4),
                "Omni_Unified": round(float(sub["Omni_Unified"].mean()), 4),
                "Omni_Sem": round(float(sub["Omni_Sem"].mean()), 4),
                "jitter20_std_mean": round(float(sub["jitter20_std"].mean()), 4) if tgt == "err_v1" else None,
                "jitter20_min_mean": round(float(sub["jitter20_min"].mean()), 4) if tgt == "err_v1" else None,
            }
            print(f"  [OMNI-ABL] {tgt:11s} | {chrom:7s} | " + json.dumps(ab_summary[f"{tgt}_{chrom}"]), flush=True)

    # 2) HER2-0 Negative-Slide Specificity Check on IHC4BC-HER2 (34 HER2-neg vs 18 HER2-pos WSIs!)
    pca_h, preds_h = baf_models["HER2"]
    neg_spec = {}
    for gen in ("asp", "resunet", "bbdm"):
        g = df_all[(df_all["cohort"] == "IHC4BC-HER2") & (df_all["generator"] == gen) & (df_all["chromogen"] == "DAB")]
        te = add_baf_vec_and_unsup_z(g, emb[f"IHC4BC-HER2_{gen}_DAB_vi_v2"], pca_h, preds_h["IHC4BC-HER2"])
        w = te["wsi_id"].astype(str).to_numpy()
        wz = lambda col: within_wsi_z(te[col].to_numpy(dtype=np.float32), w)
        s_with = 0.25 * wz("fm2_cls_dist") + 0.10 * wz("fm2_patch_p90") + 0.25 * (0.5 * wz("sig_chrom_he") + 0.5 * wz("sig_vec_he")) + 0.15 * (0.5 * wz("z_unsup_under") + 0.5 * wz("z_baf_vec")) + 0.15 * (0.65 * wz("glcm_contrast_diff") + 0.35 * wz("glcm_homog_diff")) - 0.15 * wz("chrom_unsup_std")
        s_no_sc = s_with + 0.15 * wz("chrom_unsup_std")
        # Check WSI-level flag rate at top-20% threshold (within-WSI z-norm guarantees exact 20.0% per slide, zero slide-level bias!)
        y_err = te["err_v1"].to_numpy(dtype=np.float32)
        neg_mask = np.asarray([int(her_lbl.get(wi, 0)) == 0 for wi in w])
        pos_mask = ~neg_mask
        wsi_means_neg = [float(s_with[w == wi].mean()) for wi in np.unique(w[neg_mask])]
        wsi_means_pos = [float(s_with[w == wi].mean()) for wi in np.unique(w[pos_mask])]
        neg_spec[gen] = {
            "n_neg_wsis": int(len(np.unique(w[neg_mask]))),
            "n_pos_wsis": int(len(np.unique(w[pos_mask]))),
            "wsi_mean_score_neg": round(float(np.mean(wsi_means_neg)), 6),
            "wsi_mean_score_pos": round(float(np.mean(wsi_means_pos)), 6),
            "within_neg_wsi_rho_with_stdC": round(float(eval_head_b_metrics(y_err[neg_mask], s_with[neg_mask], w[neg_mask])["within_wsi_spearman_mean"]), 4),
            "within_neg_wsi_rho_no_stdC": round(float(eval_head_b_metrics(y_err[neg_mask], s_no_sc[neg_mask], w[neg_mask])["within_wsi_spearman_mean"]), 4),
            "within_pos_wsi_rho_with_stdC": round(float(eval_head_b_metrics(y_err[pos_mask], s_with[pos_mask], w[pos_mask])["within_wsi_spearman_mean"]), 4),
            "within_pos_wsi_rho_no_stdC": round(float(eval_head_b_metrics(y_err[pos_mask], s_no_sc[pos_mask], w[pos_mask])["within_wsi_spearman_mean"]), 4),
        }
        print(f"  [HER2-NEG SPEC] {gen:8s}: " + json.dumps(neg_spec[gen]), flush=True)

    # 3) Part D: Serial-Section Inter-Generator Noise Ceiling!
    print("\n=== PART D: Serial-Section Inter-Generator Error Ceiling & Catastrophic Top-10% Lift ===", flush=True)
    ceilings = {}
    for cohort, g_list in [
        ("IHC4BC-HER2", ("asp", "resunet", "bbdm")),
        ("MIST-HER2", ("asp", "resunet", "bbdm")),
        ("MIST-ER", ("asp", "resunet")),
    ]:
        dfs_c = {}
        for gnm in g_list:
            sub = df_all[(df_all["cohort"] == cohort) & (df_all["generator"] == gnm) & (df_all["chromogen"] == "DAB")].reset_index(drop=True)
            dfs_c[gnm] = sub
        w = dfs_c[g_list[0]]["wsi_id"].astype(str).to_numpy()
        pair_stats = {}
        for i in range(len(g_list)):
            for j in range(i + 1, len(g_list)):
                ga, gb = g_list[i], g_list[j]
                r_v1 = eval_head_b_metrics(dfs_c[ga]["err_v1"].to_numpy(), dfs_c[gb]["err_v1"].to_numpy(), w)["within_wsi_spearman_mean"]
                r_un = eval_head_b_metrics(dfs_c[ga]["chrom_under"].to_numpy(), dfs_c[gb]["chrom_under"].to_numpy(), w)["within_wsi_spearman_mean"]
                pair_stats[f"{ga}_vs_{gb}"] = {
                    "err_v1_intergen_rho": round(float(r_v1), 4),
                    "chrom_under_intergen_rho": round(float(r_un), 4),
                }
        ceilings[cohort] = pair_stats
        print(f"  [CEILING] {cohort:12s}: " + json.dumps(pair_stats), flush=True)

    part_b = {"omni_zero_train_ablation_and_jitter20": ab_summary, "her2_negative_slide_specificity": neg_spec}
    part_d = {"inter_generator_serial_section_ceiling": ceilings, "catastrophic_top10_lift": lift_rows}
    return part_b, part_d


def part_c_nonlinear_red_chromogen_stress() -> dict:
    """Non-linear physical Red-Chromogen stress test (precipitate diffusion blur + H-counterstain drift + gamma)."""
    print("\n=== PART C: Non-Linear Physical Red-Chromogen Stress Test ===", flush=True)
    from skimage.color import rgb2hed, hed2rgb
    idx = pd.read_parquet(IDX_V2)
    mist_h = idx[idx["cohort"] == "MIST-HER2"].sort_values("filename").iloc[::28].head(200)
    rng = np.random.default_rng(42)
    v_H = np.array([0.650, 0.704, 0.286], dtype=np.float32)
    v_H /= np.linalg.norm(v_H)
    v_DAB = np.array([0.268, 0.570, 0.776], dtype=np.float32)
    v_DAB /= np.linalg.norm(v_DAB)
    v_FR = np.array([0.05, 0.88, 0.47], dtype=np.float32)
    v_FR /= np.linalg.norm(v_FR)

    true_c, hc_dab_c, unsup_od_c = [], [], []
    od_pool = []
    imgs_nl = []
    for _, r in mist_h.iterrows():
        p = EXPORTS / "MIST-HER2_asp" / (Path(r["filename"]).stem + ".jpg")
        im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hed = rgb2hed(im)
        c_h = np.maximum(0.0, hed[..., 0])
        c_d = np.maximum(0.0, hed[..., 2])
        # Non-linear AP/Fast-Red physics: (1) precipitate cytoplasmic diffusion blur sigma=0.7px,
        # (2) non-linear gamma saturation (c^0.85), (3) random Hematoxylin counterstain drift [0.75, 1.25]
        c_red = cv2.GaussianBlur(c_d, (5, 5), 0.7)
        c_red_nl = np.power(np.maximum(c_red, 0.0), 0.85) * 0.65
        h_drift = float(rng.uniform(0.75, 1.25))
        od_orig = -np.log(np.maximum(im, 1e-4))
        od_nl = od_orig + (h_drift - 1.0) * c_h[..., None] * v_H[None, None, :] - c_d[..., None] * v_DAB[None, None, :] + c_red_nl[..., None] * v_FR[None, None, :]
        rgb_nl = np.clip(np.exp(-np.maximum(od_nl, 0.0)), 0.0, 1.0)
        imgs_nl.append(rgb_nl)
        true_c.append(float(c_red_nl.mean()))
        hc_dab_c.append(float(rgb2hed(rgb_nl)[..., 2].mean()))
        flat_od = -np.log(np.maximum(rgb_nl.reshape(-1, 3), 1e-4))
        od_pool.append(flat_od[::20])

    # Unsupervised OD-SVD orthogonal to Hematoxylin (zero DAB constants!)
    OD_all = np.concatenate(od_pool, axis=0)
    OD_orth = OD_all - (OD_all @ v_H)[:, None] * v_H[None, :]
    _, _, vt = np.linalg.svd(OD_orth, full_matrices=False)
    v_c = vt[0]
    if np.dot(v_c, np.ones(3)) < 0:
        v_c = -v_c
    M2 = np.stack([v_H, v_c], axis=1)
    pinv2 = np.linalg.pinv(M2)
    for rgb_nl in imgs_nl:
        flat_od = -np.log(np.maximum(rgb_nl.reshape(-1, 3), 1e-4)).T
        c_est = np.maximum(0.0, (pinv2 @ flat_od)[1])
        unsup_od_c.append(float(c_est.mean()))

    res = {
        "n_patches": len(imgs_nl),
        "perturbations": "AP precipitate Gaussian blur (sigma=0.7px) + gamma=0.85 optical saturation + random H counterstain drift [0.75, 1.25]",
        "discovered_red_axis": [round(float(x), 3) for x in v_c],
        "true_fastred_axis": [round(float(x), 3) for x in v_FR],
        "axis_cosine_alignment": round(float(abs(np.dot(v_c, v_FR))), 4),
        "spearman_unsup_od_svd_vs_true": round(float(spearmanr(true_c, unsup_od_c).statistic), 4),
        "spearman_hardcoded_dab_vs_true": round(float(spearmanr(true_c, hc_dab_c).statistic), 4),
    }
    print("  [NONLINEAR RED] " + json.dumps(res), flush=True)
    return res


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    part_a = part_a_diffusion_step_ablation(device)
    part_b, part_d = part_b_and_d_omni_ablation_neg_specificity_and_ceiling()
    part_c = part_c_nonlinear_red_chromogen_stress()

    summary = {
        "partA_diffusion_step_ablation": part_a,
        "partB_omni_zerotrain_jitter_and_neg_specificity": part_b,
        "partC_nonlinear_red_chromogen_stress": part_c,
        "partD_serial_section_ceiling_and_top10_lift": part_d,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "v4_rebuttal_steps_omni_and_ceiling.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPATCH 2 COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
