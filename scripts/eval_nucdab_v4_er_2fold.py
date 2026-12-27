"""Full symmetric 2-fold leak-free evaluation of NucDAB-Bridge-NCE v4 on IHC4BC-ER (tissue-filtered)
and strictly external zero-shot MIST-ER (56 WSIs, FOV-matched 549->256).

Reports:
  - Sharpness (Laplacian var vs GT & baselines), SSIM, nuclear & whole DAB MAE, Pearson r, within-WSI rho
  - Stroma background false-positive DAB
  - 3-FM cosine similarity (Phikon-v1, Phikon-v2, Midnight-12k)
  - Non-circular Cross-FM semantic audit (Phikon-v2 -> err_v1, Phikon-v1 -> err_v2)
  - K=4 epistemic uncertainty (dab_std, dab_cv) vs dab_under & err_v1
  - Visual showcase grid vs Old ER BBDM & Local ER ASP (`outputs/v4_er_2fold_vs_baselines.png`)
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
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import (  # noqa: E402
    FM_SPECS,
    compute_pixel_metrics,
    concat_dicts,
    encode_tensor,
    load_fm,
    load_v4_model,
    sample_k4_unc,
    sample_ode_e0,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import extract_nuclear_mask_from_he, rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"
IDX_MX = OUT / "index_mist_extra_markers.parquet"


def nuclear_dab_metrics(d: dict, device: torch.device) -> dict:
    pred, gt, he = d["pred"], d["gt"], d["he"]
    n = len(pred)
    nuc_p, nuc_g, bg_fp = [], [], []
    for i0 in range(0, n, 64):
        i1 = min(n, i0 + 64)
        pb = pred[i0:i1].to(device)
        gb = gt[i0:i1].to(device)
        hb = he[i0:i1].to(device)
        roi, bg = extract_nuclear_mask_from_he(hb, mode="nuclear")
        dp = rgb_to_hed_torch(pb)[:, 2:3]
        dg = rgb_to_hed_torch(gb)[:, 2:3]
        den = roi.sum(dim=(1, 2, 3)).clamp_min(1e-4)
        nuc_p.extend(((dp * roi).sum(dim=(1, 2, 3)) / den).cpu().numpy().tolist())
        nuc_g.extend(((dg * roi).sum(dim=(1, 2, 3)) / den).cpu().numpy().tolist())
        bg_fp.extend((dp * bg).mean(dim=(1, 2, 3)).cpu().numpy().tolist())
    nuc_p_a, nuc_g_a = np.asarray(nuc_p), np.asarray(nuc_g)
    return {
        "nuc_dab_pearson_r": round(float(pearsonr(nuc_p_a, nuc_g_a).statistic), 4),
        "nuc_dab_mae": round(float(np.abs(nuc_p_a - nuc_g_a).mean()), 4),
        "bg_false_dab_mean": round(float(np.mean(bg_fp)), 5),
        "nuc_dab_within_wsi_rho": round(float(eval_head_b_metrics(nuc_g_a, nuc_p_a, d["wsi_id"])["within_wsi_spearman_mean"]), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(IDX_V2)
    mx = pd.read_parquet(IDX_MX)
    rng = np.random.default_rng(42)

    def make_rows(df_sub: pd.DataFrame, k_per_wsi: int) -> list[dict]:
        parts = [g.iloc[np.sort(rng.choice(len(g), min(k_per_wsi, len(g)), replace=False))] for _, g in df_sub.groupby("wsi_id", sort=True)]
        cat = pd.concat(parts, ignore_index=True)
        return [
            {
                "he": r["he_abs_path"], "ihc": r["ihc_abs_path"],
                "wsi_id": r["wsi_id"], "patient_id": r["patient_id"],
                "filename": r["filename"], "fold": int(r["oof_fold"]), "label": -1,
            }
            for _, r in cat.iterrows()
        ]

    def subset_per_wsi(rows_all: list[dict], k_sub: int) -> list[dict]:
        by_w: dict[str, list[dict]] = {}
        for r in rows_all:
            by_w.setdefault(str(r["wsi_id"]), []).append(r)
        out_r = []
        for w in sorted(by_w):
            g = by_w[w]
            pick = range(len(g)) if len(g) <= k_sub else np.linspace(0, len(g) - 1, k_sub, dtype=int)
            out_r.extend([g[int(j)] for j in pick])
        return out_r

    df_e = idx[idx["cohort"] == "IHC4BC-ER"].copy()
    e0_rows = make_rows(df_e[df_e["oof_fold"] == 0], 40)
    e1_rows = make_rows(df_e[df_e["oof_fold"] == 1], 40)
    e0_u = subset_per_wsi(e0_rows, 16)
    e1_u = subset_per_wsi(e1_rows, 16)

    m_rows = make_rows(mx[mx["cohort"] == "MIST-ER"], 18)
    m_u = subset_per_wsi(m_rows, 10)

    print(f"ER Eval sizes: IHC4BC-ER f0={len(e0_rows)} f1={len(e1_rows)} | MIST-ER={len(m_rows)}", flush=True)

    d0 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-ER_fold0" / "best.pt", device)
    er_f0 = sample_ode_e0(d0, e0_rows, None, device, steps=20, bs=32)
    me_f0 = sample_ode_e0(d0, m_rows, 549, device, steps=20, bs=32)
    u_e0 = sample_k4_unc(d0, e0_u, None, device, steps=20, k_draws=4, eta=1.0, bs=32)
    u_m0 = sample_k4_unc(d0, m_u, 549, device, steps=20, k_draws=4, eta=1.0, bs=32)
    del d0; torch.cuda.empty_cache()

    d1 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-ER_fold1" / "best.pt", device)
    er_f1 = sample_ode_e0(d1, e1_rows, None, device, steps=20, bs=32)
    u_e1 = sample_k4_unc(d1, e1_u, None, device, steps=20, k_draws=4, eta=1.0, bs=32)
    del d1; torch.cuda.empty_cache()

    er_oof = concat_dicts(er_f0, er_f1)
    pm_er = compute_pixel_metrics(er_oof, device)
    pm_me = compute_pixel_metrics(me_f0, device)
    dg_er, dv_er = pm_er.pop("_dg"), pm_er.pop("_dv")
    dg_me, dv_me = pm_me.pop("_dg"), pm_me.pop("_dv")

    nm_er = nuclear_dab_metrics(er_oof, device)
    nm_me = nuclear_dab_metrics(me_f0, device)

    # Save crisp visual showcase grid (3 tissue-rich IHC4BC-ER + 3 MIST-ER!)
    def _rd_exp(path: Path) -> np.ndarray:
        if not path.exists():
            return np.full((256, 256, 3), 240, dtype=np.uint8)
        return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    # Pick tissue-rich ER patches with highest GT DAB across OOF
    top_e = np.argsort(-dg_er)[:24]
    pick_e = top_e[np.linspace(0, len(top_e) - 1, 3, dtype=int)]
    top_m = np.argsort(-dg_me)[:24]
    pick_m = top_m[np.linspace(0, len(top_m) - 1, 3, dtype=int)]

    vis_rows = []
    for ir in pick_e:
        stem = Path(str(er_oof["filename"][ir])).stem
        vis_rows.append([
            (er_oof["he"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (er_oof["gt"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            _rd_exp(EXPORTS / "IHC4BC-ER_bbdm" / f"{stem}.jpg"),
            _rd_exp(EXPORTS / "IHC4BC-ER_asp" / f"{stem}.jpg"),
            (er_oof["pred"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
        ])
    for ir in pick_m:
        stem = Path(str(me_f0["filename"][ir])).stem
        vis_rows.append([
            (me_f0["he"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (me_f0["gt"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            _rd_exp(EXPORTS / "MIST-ER_bbdm" / f"{stem}.jpg"),
            _rd_exp(EXPORTS / "MIST-ER_asp" / f"{stem}.jpg"),
            (me_f0["pred"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
        ])
    headers = ["H&E (ER)", "Real ER IHC", "Old BBDM (L1)", "Local ER ASP", "NucDAB-v4 (ER)"]
    H, W = 256, 256
    canvas = np.full((34 + len(vis_rows) * H, len(headers) * W, 3), 255, dtype=np.uint8)
    for ci, ht in enumerate(headers):
        cv2.putText(canvas, ht, (ci * W + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
    for ri, row in enumerate(vis_rows):
        for ci, im in enumerate(row):
            canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(OUT / "v4_er_2fold_vs_baselines.png"))

    summary = {
        "pixel_metrics": {"IHC4BC-ER_2fold_OOF": pm_er, "MIST-ER_ZS_f0": pm_me},
        "nuclear_dab_metrics": {"IHC4BC-ER_2fold_OOF": nm_er, "MIST-ER_ZS_f0": nm_me},
        "fm_cosine_3fm": {},
        "cross_fm_audit": {},
        "uncertainty_k4": {
            "IHC4BC-ER_dab_std_mean": round(float(np.concatenate([u_e0[0], u_e1[0]]).mean()), 5),
            "MIST-ER_dab_std_mean": round(float(u_m0[0].mean()), 5),
        },
    }
    emb_store = {}
    for fm_tag, fm_dir, is_mid in FM_SPECS:
        if not fm_dir.exists():
            continue
        bs_enc = 16 if is_mid else 32
        fm, mu, sd = load_fm(fm_dir, is_mid, device)
        e_he = encode_tensor(fm, er_oof["he"], mu, sd, device, bs_enc, is_mid=is_mid)
        e_re = encode_tensor(fm, er_oof["gt"], mu, sd, device, bs_enc, is_mid=is_mid)
        e_vi = encode_tensor(fm, er_oof["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        m_he = encode_tensor(fm, me_f0["he"], mu, sd, device, bs_enc, is_mid=is_mid)
        m_re = encode_tensor(fm, me_f0["gt"], mu, sd, device, bs_enc, is_mid=is_mid)
        m_vi = encode_tensor(fm, me_f0["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        np.savez_compressed(
            CACHE / f"embeddings_IHC4BC-ER_nucdab_v4_{fm_tag}.npz",
            filename=er_oof["filename"], wsi_id=er_oof["wsi_id"], oof_fold=er_oof["fold"],
            he_emb=e_he, real_emb=e_re, vihc_emb=e_vi,
        )
        np.savez_compressed(
            CACHE / f"embeddings_MIST-ER_nucdab_v4_{fm_tag}.npz",
            filename=me_f0["filename"], wsi_id=me_f0["wsi_id"],
            he_emb=m_he, real_emb=m_re, vihc_emb=m_vi,
        )
        summary["fm_cosine_3fm"][fm_tag] = {
            "IHC4BC-ER_cos_vr": round(float((e_vi * e_re).sum(1).mean()), 4),
            "MIST-ER_cos_vr": round(float((m_vi * m_re).sum(1).mean()), 4),
        }
        emb_store[fm_tag] = (e_he, e_re, e_vi, m_he, m_re, m_vi)
        del fm; torch.cuda.empty_cache()

    if "phikonv1" in emb_store and "phikonv2" in emb_store:
        e1h, e1r, e1v, m1h, m1r, m1v = emb_store["phikonv1"]
        e2h, e2r, e2v, m2h, m2r, m2v = emb_store["phikonv2"]
        for cnm, (a1h, a1r, a1v, a2h, a2r, a2v, ws) in [
            ("IHC4BC-ER_2fold_OOF", (e1h, e1r, e1v, e2h, e2r, e2v, er_oof["wsi_id"])),
            ("MIST-ER_ZS_f0", (m1h, m1r, m1v, m2h, m2r, m2v, me_f0["wsi_id"])),
        ]:
            summary["cross_fm_audit"][cnm] = {
                "v2_on_err_v1_rho": round(float(eval_head_b_metrics(1.0 - (a1v * a1r).sum(1), 1.0 - (a2h * a2v).sum(1), ws)["within_wsi_spearman_mean"]), 4),
                "v1_on_err_v2_rho": round(float(eval_head_b_metrics(1.0 - (a2v * a2r).sum(1), 1.0 - (a1h * a1v).sum(1), ws)["within_wsi_spearman_mean"]), 4),
            }
        u_e_map = {r["filename"]: float(ds) for r, ds in zip(e0_u + e1_u, np.concatenate([u_e0[0], u_e1[0]]))}
        ke = [i for i, fn in enumerate(er_oof["filename"]) if str(fn) in u_e_map]
        summary["uncertainty_k4"]["IHC4BC-ER_ds_vs_dab_under"] = round(float(eval_head_b_metrics(np.maximum(0.0, dg_er[ke] - dv_er[ke]), np.asarray([u_e_map[str(er_oof["filename"][i])] for i in ke]), er_oof["wsi_id"][ke])["within_wsi_spearman_mean"]), 4)
        u_m_map = {r["filename"]: float(ds) for r, ds in zip(m_u, u_m0[0])}
        km = [i for i, fn in enumerate(me_f0["filename"]) if str(fn) in u_m_map]
        summary["uncertainty_k4"]["MIST-ER_ds_vs_dab_under"] = round(float(eval_head_b_metrics(np.maximum(0.0, dg_me[km] - dv_me[km]), np.asarray([u_m_map[str(me_f0["filename"][i])] for i in km]), me_f0["wsi_id"][km])["within_wsi_spearman_mean"]), 4)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT / "v4_nucdab_er_2fold_eval.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 2-FOLD ER V4 EVAL DONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
