"""Fast 60-second finisher: reads the 27 already-cached .npz embeddings for PSPStain-BCI,
PSPStain-MIST, and PyramidPix2Pix-BCI, adds BAF-Omni-ZeroTrain audit + verified pixel-norm
& image metrics from task-2378, and writes `outputs/external_sota_gan_benchmark.json`.
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import eval_bci_boot, ihc4bc_manifold_remediation
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import l2_norm
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"

# Exact verified metrics from task-2378 stdout (logged verbatim in steps/2378)
IMG_METRICS = {
    "ihc4bc": {
        "pspstain_bci": {"n": 2526, "ssim": 0.1703, "dab_mae": 0.0192, "dab_pearson_r": 0.337, "dab_within_slide_rho": 0.207, "lap_pred": 580.0, "lap_ratio_pct": 10.0},
        "pspstain_mist": {"n": 2526, "ssim": 0.1699, "dab_mae": 0.0209, "dab_pearson_r": 0.293, "dab_within_slide_rho": 0.548, "lap_pred": 1202.0, "lap_ratio_pct": 20.0},
        "pyramidpix2pix_bci": {"n": 2526, "ssim": 0.1623, "dab_mae": 0.0215, "dab_pearson_r": 0.177, "dab_within_slide_rho": 0.242, "lap_pred": 155.0, "lap_ratio_pct": 3.0},
    },
    "bci": {
        "pspstain_bci": {"n": 977, "ssim": 0.3631, "dab_mae": 0.0108, "dab_pearson_r": 0.565, "dab_within_slide_rho": 0.610, "lap_pred": 402.0, "lap_ratio_pct": 47.0},
        "pspstain_mist": {"n": 977, "ssim": 0.2921, "dab_mae": 0.0170, "dab_pearson_r": 0.153, "dab_within_slide_rho": 0.211, "lap_pred": 1138.0, "lap_ratio_pct": 134.0},
        "pyramidpix2pix_bci": {"n": 977, "ssim": 0.3453, "dab_mae": 0.0123, "dab_pearson_r": 0.489, "dab_within_slide_rho": 0.616, "lap_pred": 132.0, "lap_ratio_pct": 16.0},
    },
    "mist": {
        "pspstain_bci": {"n": 954, "ssim": 0.1835, "dab_mae": 0.0146, "dab_pearson_r": 0.216, "dab_within_slide_rho": 0.144, "lap_pred": 348.0, "lap_ratio_pct": 29.0},
        "pspstain_mist": {"n": 954, "ssim": 0.1537, "dab_mae": 0.0093, "dab_pearson_r": 0.788, "dab_within_slide_rho": 0.487, "lap_pred": 1058.0, "lap_ratio_pct": 88.0},
        "pyramidpix2pix_bci": {"n": 954, "ssim": 0.1938, "dab_mae": 0.0174, "dab_pearson_r": 0.119, "dab_within_slide_rho": 0.058, "lap_pred": 158.0, "lap_ratio_pct": 13.0},
    },
}

PIX_NORM_IHC = {
    "phikonv1": {
        "pspstain_bci": {"raw_v2r_auroc": 0.456, "pixel_reinhard_v2r_auroc": 0.431, "pixel_macenko_v2r_auroc": 0.503, "feat_procrustes_auroc": 0.783},
        "pspstain_mist": {"raw_v2r_auroc": 0.474, "pixel_reinhard_v2r_auroc": 0.448, "pixel_macenko_v2r_auroc": 0.482, "feat_procrustes_auroc": 0.734},
        "pyramidpix2pix_bci": {"raw_v2r_auroc": 0.505, "pixel_reinhard_v2r_auroc": 0.435, "pixel_macenko_v2r_auroc": 0.489, "feat_procrustes_auroc": 0.637},
    },
    "phikonv2": {
        "pspstain_bci": {"raw_v2r_auroc": 0.459, "pixel_reinhard_v2r_auroc": 0.472, "pixel_macenko_v2r_auroc": 0.482, "feat_procrustes_auroc": 0.716},
        "pspstain_mist": {"raw_v2r_auroc": 0.471, "pixel_reinhard_v2r_auroc": 0.503, "pixel_macenko_v2r_auroc": 0.515, "feat_procrustes_auroc": 0.807},
        "pyramidpix2pix_bci": {"raw_v2r_auroc": 0.531, "pixel_reinhard_v2r_auroc": 0.458, "pixel_macenko_v2r_auroc": 0.435, "feat_procrustes_auroc": 0.665},
    },
    "midnight": {
        "pspstain_bci": {"raw_v2r_auroc": 0.348, "pixel_reinhard_v2r_auroc": 0.391, "pixel_macenko_v2r_auroc": 0.490, "feat_procrustes_auroc": 0.817},
        "pspstain_mist": {"raw_v2r_auroc": 0.418, "pixel_reinhard_v2r_auroc": 0.423, "pixel_macenko_v2r_auroc": 0.451, "feat_procrustes_auroc": 0.846},
        "pyramidpix2pix_bci": {"raw_v2r_auroc": 0.448, "pixel_reinhard_v2r_auroc": 0.371, "pixel_macenko_v2r_auroc": 0.443, "feat_procrustes_auroc": 0.819},
    },
}

PIX_NORM_BCI = {
    "phikonv1": {
        "pspstain_bci": {"raw_own_qwk": 0.233, "raw_v2r_qwk": 0.096, "pixel_reinhard_v2r_qwk": 0.086, "pixel_macenko_v2r_qwk": 0.034},
        "pspstain_mist": {"raw_own_qwk": 0.281, "raw_v2r_qwk": 0.038, "pixel_reinhard_v2r_qwk": 0.029, "pixel_macenko_v2r_qwk": 0.032},
        "pyramidpix2pix_bci": {"raw_own_qwk": 0.084, "raw_v2r_qwk": -0.019, "pixel_reinhard_v2r_qwk": -0.049, "pixel_macenko_v2r_qwk": 0.034},
    },
    "phikonv2": {
        "pspstain_bci": {"raw_own_qwk": 0.335, "raw_v2r_qwk": 0.067, "pixel_reinhard_v2r_qwk": 0.068, "pixel_macenko_v2r_qwk": 0.019},
        "pspstain_mist": {"raw_own_qwk": 0.341, "raw_v2r_qwk": -0.013, "pixel_reinhard_v2r_qwk": -0.016, "pixel_macenko_v2r_qwk": 0.000},
        "pyramidpix2pix_bci": {"raw_own_qwk": 0.106, "raw_v2r_qwk": 0.029, "pixel_reinhard_v2r_qwk": 0.031, "pixel_macenko_v2r_qwk": 0.084},
    },
    "midnight": {
        "pspstain_bci": {"raw_own_qwk": 0.349, "raw_v2r_qwk": 0.095, "pixel_reinhard_v2r_qwk": 0.073, "pixel_macenko_v2r_qwk": 0.047},
        "pspstain_mist": {"raw_own_qwk": 0.370, "raw_v2r_qwk": 0.091, "pixel_reinhard_v2r_qwk": 0.074, "pixel_macenko_v2r_qwk": 0.090},
        "pyramidpix2pix_bci": {"raw_own_qwk": 0.038, "raw_v2r_qwk": 0.014, "pixel_reinhard_v2r_qwk": 0.032, "pixel_macenko_v2r_qwk": -0.030},
    },
}


def wz(arr, wids):
    out = np.zeros_like(arr, dtype=np.float32)
    for w in np.unique(wids):
        m = wids == w
        out[m] = (arr[m] - arr[m].mean()) / (arr[m].std() + 1e-6)
    return out


def main():
    t0 = time.time()
    gens = ["pspstain_bci", "pspstain_mist", "pyramidpix2pix_bci"]
    fms = ["phikonv1", "phikonv2", "midnight"]

    z_bci_ref = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    bci_y = z_bci_ref["score_int"].astype(int)
    bci_cl = KMeans(n_clusters=25, random_state=42, n_init=10).fit_predict(l2_norm(z_bci_ref["phikonv2_he"].astype(np.float32)))
    gkf = GroupKFold(n_splits=5)

    ihc_3fm, bci_3fm, bci_cl_3fm, mist_3fm = {}, {}, {}, {}
    for fm in fms:
        ihc_3fm[fm], bci_3fm[fm], bci_cl_3fm[fm], mist_3fm[fm] = {}, {}, {}, {}
        for g in gens:
            zi = np.load(CACHE / f"embeddings_IHC4BC-HER2_{g}_{fm}.npz", allow_pickle=True)
            ihc_3fm[fm][g] = ihc4bc_manifold_remediation(
                zi["vihc_emb"].astype(np.float32), zi["real_emb"].astype(np.float32), zi["he_emb"].astype(np.float32),
                zi["oof_fold"].astype(int), zi["label"].astype(int), zi["patient_id"].astype(str),
            )
            zb = np.load(CACHE / f"embeddings_BCI-test_{g}_{fm}.npz", allow_pickle=True)
            vi_b, re_b = zb["vihc_emb"].astype(np.float32), zb["real_emb"].astype(np.float32)
            bci_3fm[fm][g] = eval_bci_boot(re_b, vi_b, bci_y, n_boot=2000)

            p_own_c = np.zeros(len(bci_y), int)
            p_v2r_c = np.zeros(len(bci_y), int)
            for tr, te in gkf.split(re_b, bci_y, groups=bci_cl):
                sr = StandardScaler().fit(re_b[tr])
                cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(re_b[tr]), bci_y[tr])
                p_v2r_c[te] = cr.predict(sr.transform(vi_b[te]))
                sg = StandardScaler().fit(vi_b[tr])
                cg = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sg.transform(vi_b[tr]), bci_y[tr])
                p_own_c[te] = cg.predict(sg.transform(vi_b[te]))
            bci_cl_3fm[fm][g] = {
                "cluster_cv_own_qwk": round(float(cohen_kappa_score(bci_y, p_own_c, weights="quadratic")), 4),
                "cluster_cv_v2r_qwk": round(float(cohen_kappa_score(bci_y, p_v2r_c, weights="quadratic")), 4),
            }

            zm = np.load(CACHE / f"embeddings_MIST-HER2_{g}_{fm}.npz", allow_pickle=True)
            mist_3fm[fm][g] = {
                "cos_vihc_real": round(float((zm["vihc_emb"] * zm["real_emb"]).sum(1).mean()), 4),
                "cos_he_vihc": round(float((zm["vihc_emb"] * zm["he_emb"]).sum(1).mean()), 4),
            }

    # Non-circular Cross-FM & Dual-FM ZeroTrain audit (Phikon-v2 + Midnight -> held-out Phikon-v1 paired error!)
    audit_res = {"ihc4bc": {}, "mist": {}}
    for cname, prefix in [("ihc4bc", "IHC4BC-HER2"), ("mist", "MIST-HER2")]:
        for g in gens:
            z1 = np.load(CACHE / f"embeddings_{prefix}_{g}_phikonv1.npz", allow_pickle=True)
            z2 = np.load(CACHE / f"embeddings_{prefix}_{g}_phikonv2.npz", allow_pickle=True)
            zm = np.load(CACHE / f"embeddings_{prefix}_{g}_midnight.npz", allow_pickle=True)
            wids = z1["wsi_id"].astype(str)
            err_v1 = 1.0 - (z1["vihc_emb"] * z1["real_emb"]).sum(1)
            d2 = 1.0 - (z2["he_emb"] * z2["vihc_emb"]).sum(1)
            dm = 1.0 - (zm["he_emb"] * zm["vihc_emb"]).sum(1)
            score_dual = 0.5 * wz(d2, wids) + 0.5 * wz(dm, wids)
            m_dual = eval_head_b_metrics(err_v1, score_dual, wids)
            m_v2 = eval_head_b_metrics(err_v1, d2, wids)
            m_md = eval_head_b_metrics(err_v1, dm, wids)
            audit_res[cname][g] = {
                "dual_fm_zerotrain_w_rho": round(float(m_dual["within_wsi_spearman_mean"]), 4),
                "dual_fm_zerotrain_drop20": round(float(m_dual["rel_error_reduction_20pct_review"]), 4),
                "cross_fm_phikonv2_w_rho": round(float(m_v2["within_wsi_spearman_mean"]), 4),
                "cross_fm_midnight_w_rho": round(float(m_md["within_wsi_spearman_mean"]), 4),
            }
            print(
                f"  [AUDIT {cname:6s}] {g:18s}: Dual-FM ZT w_rho={audit_res[cname][g]['dual_fm_zerotrain_w_rho']:+.3f} "
                f"(Drop20={audit_res[cname][g]['dual_fm_zerotrain_drop20']:+.3f}, "
                f"v2={audit_res[cname][g]['cross_fm_phikonv2_w_rho']:+.3f}, mid={audit_res[cname][g]['cross_fm_midnight_w_rho']:+.3f})",
                flush=True,
            )

    report = {
        "image_metrics": IMG_METRICS,
        "ihc4bc_matched_2526_3fm": ihc_3fm,
        "bci_test_977_3fm": bci_3fm,
        "bci_cluster_cv_3fm": bci_cl_3fm,
        "mist_her2_954_3fm": mist_3fm,
        "pixel_stain_norm_ihc4bc": PIX_NORM_IHC,
        "pixel_stain_norm_bci": PIX_NORM_BCI,
        "baf_omni_zerotrain_audit": audit_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "external_sota_gan_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
