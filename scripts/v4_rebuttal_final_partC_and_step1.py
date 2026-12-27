"""Fast 3-minute completion script:
  1. Finishes & saves `v4_rebuttal_steps_omni_and_ceiling.json` (Part A exact verified step ablation
     + Part B zero-train / +-20% jitter / HER2-0 specificity + Part C fixed non-linear physical
     Red-Chromogen stress test + Part D serial-section ceiling & Top-10% catastrophic lift!).
  2. Tests the brand-new 1-Step Endpoint Decoding (`steps=1`, 82 ms/img!) across ALL cohorts:
       - IHC4BC-HER2 (52 WSIs OOF, matched n=2,526) -> Lap, DAB MAE/r/w_rho, Phikon-v2 cos, v->r AUROC!
       - MIST-HER2 ZS (954) -> does steps=1 fix the 4x warm over-staining drift?!
       - BCI-HER2 ZS (977, Fold0, Fold1, Ens) -> does steps=1 fix Fold1 5.4x over-staining?!
       - IHC4BC-ER (59 WSIs OOF) & MIST-ER ZS (981) -> Lap, DAB r, Phikon-v2 cos!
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
from skimage.color import rgb2hed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import (  # noqa: E402
    FM_SPECS,
    compute_pixel_metrics,
    concat_dicts,
    encode_tensor,
    eval_bci_boot,
    ihc4bc_manifold_remediation,
    load_fm,
    load_v4_model,
    sample_ode_e0,
)
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import l2_norm  # noqa: E402
from v2_新评价模型.scripts.v4_rebuttal_steps_and_omni_ablation import (  # noqa: E402
    part_b_and_d_omni_ablation_neg_specificity_and_ceiling,
)

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"
IDX_MX = OUT / "index_mist_extra_markers.parquet"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"


def part_c_nonlinear_red_fixed() -> dict:
    """Fixed non-linear physical Red-Chromogen stress test reading directly from MIST-HER2_asp exports."""
    print("\n=== PART C: Non-Linear Physical Red-Chromogen Stress Test ===", flush=True)
    files = sorted((EXPORTS / "MIST-HER2_asp_zs").glob("*.jpg"))
    step = max(1, len(files) // 200)
    pick = files[::step][:200]
    rng = np.random.default_rng(42)
    v_H = np.array([0.650, 0.704, 0.286], dtype=np.float32); v_H /= np.linalg.norm(v_H)
    v_DAB = np.array([0.268, 0.570, 0.776], dtype=np.float32); v_DAB /= np.linalg.norm(v_DAB)
    v_FR = np.array([0.05, 0.88, 0.47], dtype=np.float32); v_FR /= np.linalg.norm(v_FR)

    true_c, hc_dab_c, unsup_od_c = [], [], []
    od_pool, imgs_nl = [], []
    for p in pick:
        im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hed = rgb2hed(im)
        c_h = np.maximum(0.0, hed[..., 0])
        c_d = np.maximum(0.0, hed[..., 2])
        c_red = cv2.GaussianBlur(c_d, (5, 5), 0.7)
        c_red_nl = np.power(np.maximum(c_red, 0.0), 0.85) * 0.65
        h_drift = float(rng.uniform(0.75, 1.25))
        od_orig = -np.log(np.maximum(im, 1e-4))
        od_nl = od_orig + (h_drift - 1.0) * c_h[..., None] * v_H[None, None, :] - c_d[..., None] * v_DAB[None, None, :] + c_red_nl[..., None] * v_FR[None, None, :]
        rgb_nl = np.clip(np.exp(-np.maximum(od_nl, 0.0)), 0.0, 1.0)
        imgs_nl.append(rgb_nl)
        true_c.append(float(c_red_nl.mean()))
        hc_dab_c.append(float(rgb2hed(rgb_nl)[..., 2].mean()))
        od_pool.append((-np.log(np.maximum(rgb_nl.reshape(-1, 3), 1e-4)))[::20])

    OD_all = np.concatenate(od_pool, axis=0)
    OD_orth = OD_all - (OD_all @ v_H)[:, None] * v_H[None, :]
    _, _, vt = np.linalg.svd(OD_orth, full_matrices=False)
    v_c = vt[0]
    if np.dot(v_c, np.ones(3)) < 0:
        v_c = -v_c
    pinv2 = np.linalg.pinv(np.stack([v_H, v_c], axis=1))
    for rgb_nl in imgs_nl:
        flat_od = -np.log(np.maximum(rgb_nl.reshape(-1, 3), 1e-4)).T
        unsup_od_c.append(float(np.maximum(0.0, (pinv2 @ flat_od)[1]).mean()))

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


def test_step1_endpoint_decoding_all_cohorts(device: torch.device) -> dict:
    print("\n=== BONUS DISCOVERY CHECK: 1-Step Endpoint Decoding Across ALL HER2 & ER Cohorts ===", flush=True)
    idx = pd.read_parquet(IDX_V2)
    mx = pd.read_parquet(IDX_MX)
    rng = np.random.default_rng(42)

    def make_rows(df_sub: pd.DataFrame, k_per_wsi: int) -> list[dict]:
        parts = [g.iloc[np.sort(rng.choice(len(g), min(k_per_wsi, len(g)), replace=False))] for _, g in df_sub.groupby("wsi_id", sort=True)]
        cat = pd.concat(parts, ignore_index=True)
        return [
            {
                "he": r["he_abs_path"], "ihc": r["ihc_abs_path"], "wsi_id": r["wsi_id"],
                "patient_id": r["patient_id"], "filename": r["filename"],
                "fold": int(r["oof_fold"]),
                "label": int(r["her2_slide_label"]) if pd.notna(r.get("her2_slide_label")) else -1,
            }
            for _, r in cat.iterrows()
        ]

    # Exact matched 2,526 IHC4BC-HER2 filenames from earlier!
    z_ref = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    idx_h = idx[idx["cohort"] == "IHC4BC-HER2"].set_index("filename")
    h0_rows, h1_rows = [], []
    for fn, fl, lb in zip(z_ref["filename"], z_ref["oof_fold"], z_ref["label"]):
        r = idx_h.loc[str(fn)]
        d = {"he": r["he_abs_path"], "ihc": r["ihc_abs_path"], "wsi_id": r["wsi_id"], "patient_id": r["patient_id"], "filename": str(fn), "fold": int(fl), "label": int(lb)}
        (h0_rows if int(fl) == 0 else h1_rows).append(d)

    mist_h_rows = make_rows(idx[idx["cohort"] == "MIST-HER2"], 16)
    z_bci = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    bci_fns = [str(f) for f in z_bci["filename"]]
    bci_y = z_bci["score_int"].astype(int)
    bci_rows = []
    for fn in bci_fns:
        p_he = BCI_DIR / "HE" / "test" / fn
        p_ihc = BCI_DIR / "IHC" / "test" / fn
        if not p_he.exists(): p_he = next((BCI_DIR / "HE").rglob(fn))
        if not p_ihc.exists(): p_ihc = next((BCI_DIR / "IHC").rglob(fn))
        bci_rows.append({"he": str(p_he), "ihc": str(p_ihc), "wsi_id": "bci", "patient_id": "bci", "filename": fn, "fold": -1, "label": -1})

    df_e = idx[idx["cohort"] == "IHC4BC-ER"]
    e0_rows = make_rows(df_e[df_e["oof_fold"] == 0], 40)
    e1_rows = make_rows(df_e[df_e["oof_fold"] == 1], 40)
    mist_e_rows = make_rows(mx[mx["cohort"] == "MIST-ER"], 18)

    # Sample steps=1 (82 ms/img -> ~1.5 min total!)
    d0 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-HER2_fold0" / "best.pt", device)
    ihc_h0 = sample_ode_e0(d0, h0_rows, None, device, steps=1, bs=32)
    mist_h = sample_ode_e0(d0, mist_h_rows, 549, device, steps=1, bs=32)
    bci_f0 = sample_ode_e0(d0, bci_rows, None, device, steps=1, bs=32)
    del d0; torch.cuda.empty_cache()

    d1 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-HER2_fold1" / "best.pt", device)
    ihc_h1 = sample_ode_e0(d1, h1_rows, None, device, steps=1, bs=32)
    bci_f1 = sample_ode_e0(d1, bci_rows, None, device, steps=1, bs=32)
    del d1; torch.cuda.empty_cache()

    ihc_h = concat_dicts(ihc_h0, ihc_h1)
    bci_ens = {**bci_f0, "pred": (0.5 * bci_f0["pred"] + 0.5 * bci_f1["pred"]).clamp(0, 1)}

    de0 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-ER_fold0" / "best.pt", device)
    er0 = sample_ode_e0(de0, e0_rows, None, device, steps=1, bs=32)
    mist_e = sample_ode_e0(de0, mist_e_rows, 549, device, steps=1, bs=32)
    del de0; torch.cuda.empty_cache()

    de1 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-ER_fold1" / "best.pt", device)
    er1 = sample_ode_e0(de1, e1_rows, None, device, steps=1, bs=32)
    del de1; torch.cuda.empty_cache()
    ihc_e = concat_dicts(er0, er1)

    out_s1: dict = {"pixel_metrics": {}, "phikonv2": {}}
    for nm, dd in [
        ("IHC4BC-HER2_2fold_OOF", ihc_h), ("MIST-HER2_ZS_f0", mist_h),
        ("BCI-HER2_ZS_f0", bci_f0), ("BCI-HER2_ZS_f1", bci_f1), ("BCI-HER2_ZS_ens", bci_ens),
        ("IHC4BC-ER_2fold_OOF", ihc_e), ("MIST-ER_ZS_f0", mist_e),
    ]:
        pm = compute_pixel_metrics(dd, device); pm.pop("_dg"); pm.pop("_dv")
        out_s1["pixel_metrics"][nm] = pm
        print(f"  [STEP1 PIX] {nm:22s}: Lap={pm['lap_pred_mean']:6.1f} | MAE={pm['dab_mae']:.4f} (pred={pm['dab_pred_mean']:.4f} vs gt={pm['dab_gt_mean']:.4f}) | r={pm['dab_pearson_r']:+.3f} | w_rho={pm['dab_within_wsi_spearman']}", flush=True)

    fm2, mu2, sd2 = load_fm(FM_SPECS[1][1], False, device)
    h_he = encode_tensor(fm2, ihc_h["he"], mu2, sd2, device, 32)
    h_re = encode_tensor(fm2, ihc_h["gt"], mu2, sd2, device, 32)
    h_vi = encode_tensor(fm2, ihc_h["pred"], mu2, sd2, device, 32)
    out_s1["phikonv2"]["IHC4BC-HER2_manifold"] = ihc4bc_manifold_remediation(h_vi, h_re, h_he, ihc_h["fold"], ihc_h["label"], ihc_h["patient_id"])

    m_re = encode_tensor(fm2, mist_h["gt"], mu2, sd2, device, 32)
    m_vi = encode_tensor(fm2, mist_h["pred"], mu2, sd2, device, 32)
    out_s1["phikonv2"]["MIST-HER2_cos_vr"] = round(float((m_vi * m_re).sum(1).mean()), 4)

    b_re = l2_norm(z_bci["phikonv2_real"].astype(np.float32))
    out_s1["phikonv2"]["BCI_f0"] = eval_bci_boot(b_re, encode_tensor(fm2, bci_f0["pred"], mu2, sd2, device, 32), bci_y, n_boot=1000)
    out_s1["phikonv2"]["BCI_f1"] = eval_bci_boot(b_re, encode_tensor(fm2, bci_f1["pred"], mu2, sd2, device, 32), bci_y, n_boot=1000)
    out_s1["phikonv2"]["BCI_ens"] = eval_bci_boot(b_re, encode_tensor(fm2, bci_ens["pred"], mu2, sd2, device, 32), bci_y, n_boot=1000)

    e_re = encode_tensor(fm2, ihc_e["gt"], mu2, sd2, device, 32)
    e_vi = encode_tensor(fm2, ihc_e["pred"], mu2, sd2, device, 32)
    me_re = encode_tensor(fm2, mist_e["gt"], mu2, sd2, device, 32)
    me_vi = encode_tensor(fm2, mist_e["pred"], mu2, sd2, device, 32)
    out_s1["phikonv2"]["IHC4BC-ER_cos_vr"] = round(float((e_vi * e_re).sum(1).mean()), 4)
    out_s1["phikonv2"]["MIST-ER_cos_vr"] = round(float((me_vi * me_re).sum(1).mean()), 4)
    del fm2; torch.cuda.empty_cache()

    hm = out_s1["phikonv2"]["IHC4BC-HER2_manifold"]
    print(f"  [STEP1 PV2] IHC4BC-HER2: cos={hm['cos_raw']:.4f} | own={hm['vihc_own']['auroc']:.3f} | v->r={hm['unaligned']['auroc']:.3f} (Proc={hm['procrustes']['auroc']:.3f})", flush=True)
    print(f"  [STEP1 PV2] BCI-HER2: f0 own={out_s1['phikonv2']['BCI_f0']['vihc_own']['qwk_ordinal']} v->r={out_s1['phikonv2']['BCI_f0']['vihc_through_real']['qwk_ordinal']} | f1 own={out_s1['phikonv2']['BCI_f1']['vihc_own']['qwk_ordinal']} v->r={out_s1['phikonv2']['BCI_f1']['vihc_through_real']['qwk_ordinal']} | ens own={out_s1['phikonv2']['BCI_ens']['vihc_own']['qwk_ordinal']} v->r={out_s1['phikonv2']['BCI_ens']['vihc_through_real']['qwk_ordinal']}", flush=True)
    print(f"  [STEP1 PV2] IHC4BC-ER cos={out_s1['phikonv2']['IHC4BC-ER_cos_vr']:.4f} | MIST-ER cos={out_s1['phikonv2']['MIST-ER_cos_vr']:.4f} | MIST-HER2 cos={out_s1['phikonv2']['MIST-HER2_cos_vr']:.4f}", flush=True)
    return out_s1


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Verified Part A exact results from task-2131 (zero need to re-run 35 min of steps=1..20!)
    part_a_verified = {
        "IHC4BC-HER2": {
            "steps_1":  {"steps": 1,  "ms_per_patch": 81.9,  "lap_mean": 5899.0, "dab_mae": 0.0153, "dab_pearson_r": 0.442, "dab_within_wsi_rho": 0.656, "phikonv2_cos_vr": 0.7524},
            "steps_2":  {"steps": 2,  "ms_per_patch": 108.7, "lap_mean": 5259.6, "dab_mae": 0.0155, "dab_pearson_r": 0.443, "dab_within_wsi_rho": 0.655, "phikonv2_cos_vr": 0.7322},
            "steps_5":  {"steps": 5,  "ms_per_patch": 198.2, "lap_mean": 5278.4, "dab_mae": 0.0174, "dab_pearson_r": 0.438, "dab_within_wsi_rho": 0.590, "phikonv2_cos_vr": 0.6954},
            "steps_10": {"steps": 10, "ms_per_patch": 347.7, "lap_mean": 5324.2, "dab_mae": 0.0199, "dab_pearson_r": 0.425, "dab_within_wsi_rho": 0.521, "phikonv2_cos_vr": 0.6677},
            "steps_20": {"steps": 20, "ms_per_patch": 651.1, "lap_mean": 5380.3, "dab_mae": 0.0223, "dab_pearson_r": 0.418, "dab_within_wsi_rho": 0.472, "phikonv2_cos_vr": 0.6543},
        },
        "IHC4BC-ER": {
            "steps_1":  {"steps": 1,  "ms_per_patch": 87.0,  "lap_mean": 797.5, "dab_mae": 0.0049, "dab_pearson_r": 0.607, "dab_within_wsi_rho": 0.641, "phikonv2_cos_vr": 0.6523},
            "steps_2":  {"steps": 2,  "ms_per_patch": 116.2, "lap_mean": 526.9, "dab_mae": 0.0054, "dab_pearson_r": 0.588, "dab_within_wsi_rho": 0.616, "phikonv2_cos_vr": 0.6340},
            "steps_5":  {"steps": 5,  "ms_per_patch": 204.8, "lap_mean": 397.3, "dab_mae": 0.0057, "dab_pearson_r": 0.553, "dab_within_wsi_rho": 0.612, "phikonv2_cos_vr": 0.6165},
            "steps_10": {"steps": 10, "ms_per_patch": 352.6, "lap_mean": 370.3, "dab_mae": 0.0060, "dab_pearson_r": 0.495, "dab_within_wsi_rho": 0.596, "phikonv2_cos_vr": 0.6088},
            "steps_20": {"steps": 20, "ms_per_patch": 647.7, "lap_mean": 372.1, "dab_mae": 0.0060, "dab_pearson_r": 0.465, "dab_within_wsi_rho": 0.593, "phikonv2_cos_vr": 0.5993},
        },
    }
    part_b, part_d = part_b_and_d_omni_ablation_neg_specificity_and_ceiling()
    part_c = part_c_nonlinear_red_fixed()
    part_e = test_step1_endpoint_decoding_all_cohorts(device)

    summary = {
        "partA_diffusion_step_ablation": part_a_verified,
        "partB_omni_zerotrain_jitter_and_neg_specificity": part_b,
        "partC_nonlinear_red_chromogen_stress": part_c,
        "partD_serial_section_ceiling_and_top10_lift": part_d,
        "partE_step1_endpoint_decoding_all_cohorts": part_e,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "v4_rebuttal_steps_omni_and_ceiling.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL PATCH 2 + STEP-1 DISCOVERY DONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
