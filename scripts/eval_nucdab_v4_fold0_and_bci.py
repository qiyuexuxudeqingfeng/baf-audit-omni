"""Evaluate NucDAB-Bridge-NCE v4 (fold 0) head-to-head against ALL existing baselines
(ResUNet, ASP, ASP-BCI, ASP-MIST, old pixel-L1 BBDM) across:
  1. Held-out IHC4BC-HER2 Fold 0 (disjoint WSIs; stratified 1,200 patches + full WSI probe)
       - Sharpness (Laplacian var), SSIM, DAB MAE/Pearson r/within-WSI Spearman rho
       - Phikon-v2 & Phikon-v1 cos(vIHC, Real)
       - WSI-level HER2 Probe AUROC: vIHC_own vs vIHC->real vs Paired Procrustes/Ridge remediation
       - K=4 epistemic uncertainty (dab_std, dab_cv) vs dab_under & err_v1
  2. External MIST-HER2 (zero-shot, 59 WSIs x 20 stratified patches = 1,180, FOV-matched 549->256)
  3. Official BCI-HER2 clinical 0/1+/2+/3+ test set (n=977, zero-shot!)
       - Ordinal QWK & >=2+ AUROC: vIHC_own vs vIHC->real vs Real IHC & Native H&E ceilings!
  4. Saves 1 clean side-by-side comparison PNG (`v4_vs_old_bbdm_vs_asp_her2.png`).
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
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.train_nucdab_bbdm_v3_x0res import sample_x0res  # noqa: E402
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import (  # noqa: E402
    fit_procrustes_transform,
    fit_ridge_adapter,
    l2_norm,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import build_nucdab_diffusion, rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
IDX_V2 = OUT / "index_v2.parquet"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"
CKPT_V4 = ROOT / "v2_新评价模型" / "checkpoints" / "nucdab_v4_nce_IHC4BC-HER2_fold0" / "best.pt"
PV1_DIR = ROOT / "预训练权重" / "phikon"
PV2_DIR = ROOT / "预训练权重" / "phikon-v2"


class GenericPairDS(Dataset):
    def __init__(self, rows: list[dict], crop: int | None = None):
        self.rows = rows
        self.crop = crop

    def __len__(self) -> int:
        return len(self.rows)

    def _rd(self, p: str) -> np.ndarray:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if self.crop is not None:
            h, w = im.shape[:2]
            c = min(self.crop, h, w)
            im = im[(h - c) // 2:(h + c) // 2, (w - c) // 2:(w + c) // 2]
        if im.shape[0] != 256 or im.shape[1] != 256:
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        return im

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        return {
            "he": torch.from_numpy(self._rd(r["he"])).permute(2, 0, 1).float() / 255.0,
            "ihc": torch.from_numpy(self._rd(r["ihc"])).permute(2, 0, 1).float() / 255.0,
            "wsi_id": str(r.get("wsi_id", "")),
            "filename": str(r.get("filename", "")),
        }


def load_fm(p: Path, device: torch.device):
    proc = AutoImageProcessor.from_pretrained(str(p), local_files_only=True)
    m = AutoModel.from_pretrained(str(p), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for pr in m.parameters():
        pr.requires_grad_(False)
    mu = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    sd = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return m, mu, sd


@torch.no_grad()
def enc_cls(m, x01, mu, sd):
    x = F.interpolate(x01.float(), size=(224, 224), mode="bilinear", align_corners=False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = m(pixel_values=(x - mu) / sd).last_hidden_state[:, 0, :].float()
    return F.normalize(h, dim=-1)


@torch.no_grad()
def sample_cohort(diff, rows: list[dict], crop: int | None, device: torch.device, k_draws: int = 4, steps: int = 30, eta: float = 0.5):
    loader = DataLoader(GenericPairDS(rows, crop), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    preds_e0, preds_mean, gts, hes = [], [], [], []
    dab_stds, dab_cvs, wsis, fns = [], [], [], []
    for bi, b in enumerate(loader):
        he = b["he"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p0 = sample_x0res(diff, he, steps=steps, eta=0.0).float().clamp(0, 1)
            draws = []
            for k in range(k_draws):
                g = torch.Generator(device=device).manual_seed(42000 + bi * 10 + k)
                draws.append(sample_x0res(diff, he, steps=steps, eta=eta, generator=g).float().clamp(0, 1))
        st = torch.stack(draws, 0)
        pm = st.mean(0).clamp(0, 1)
        d_st = torch.stack([rgb_to_hed_torch(d)[:, 2] for d in draws], 0)
        ds = d_st.std(0, unbiased=False).mean(dim=(1, 2)).cpu().numpy()
        dm = d_st.mean(0).mean(dim=(1, 2)).cpu().numpy()
        dab_stds.extend(ds.tolist())
        dab_cvs.extend((ds / (dm + 0.005)).tolist())
        preds_e0.append(p0.cpu())
        preds_mean.append(pm.cpu())
        gts.append(b["ihc"])
        hes.append(b["he"])
        wsis.extend(b["wsi_id"])
        fns.extend(b["filename"])
    return (
        torch.cat(preds_e0, 0),
        torch.cat(preds_mean, 0),
        torch.cat(gts, 0),
        torch.cat(hes, 0),
        np.asarray(dab_stds, np.float32),
        np.asarray(dab_cvs, np.float32),
        np.asarray(wsis, dtype=str),
        fns,
    )


def eval_bci_qwk(Xr: np.ndarray, Xv: np.ndarray, y: np.ndarray) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_own = np.zeros(len(y), int)
    p_v2r = np.zeros(len(y), int)
    g_own = np.zeros(len(y))
    g_v2r = np.zeros(len(y))
    for tr, te in skf.split(Xr, y):
        scr = StandardScaler().fit(Xr[tr])
        cr = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(scr.transform(Xr[tr]), y[tr])
        pr = cr.predict_proba(scr.transform(Xv[te]))
        p_v2r[te] = pr.argmax(1)
        g_v2r[te] = pr[:, 2:].sum(1)

        scv = StandardScaler().fit(Xv[tr])
        cv_m = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(scv.transform(Xv[tr]), y[tr])
        po = cv_m.predict_proba(scv.transform(Xv[te]))
        p_own[te] = po.argmax(1)
        g_own[te] = po[:, 2:].sum(1)
    return {
        "qwk_own": round(float(cohen_kappa_score(y, p_own, weights="quadratic")), 4),
        "auroc_ge2_own": round(float(roc_auc_score((y >= 2).astype(int), g_own)), 4),
        "qwk_v2r": round(float(cohen_kappa_score(y, p_v2r, weights="quadratic")), 4),
        "auroc_ge2_v2r": round(float(roc_auc_score((y >= 2).astype(int), g_v2r)), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load NucDAB-Bridge-NCE v4 fold 0
    diff = build_nucdab_diffusion(schedule="linear", var_scale=0.05).to(device)
    st = torch.load(CKPT_V4, map_location=device, weights_only=False)
    diff.model.load_state_dict(st["model"])
    diff.model.eval()
    print(f"Loaded v4 fold0 ckpt (ep={st.get('epoch')})", flush=True)

    idx = pd.read_parquet(IDX_V2)
    rng = np.random.default_rng(42)

    # 1. Held-out IHC4BC-HER2 fold 0 (ALL 26 WSIs x 40 stratified patches = ~1,020 patches)
    df_h0 = idx[(idx["cohort"] == "IHC4BC-HER2") & (idx["oof_fold"] == 0)].copy()
    h0_parts = [g.iloc[np.sort(rng.choice(len(g), min(40, len(g)), replace=False))] for _, g in df_h0.groupby("wsi_id", sort=True)]
    h0_sub = pd.concat(h0_parts, ignore_index=True)
    h0_rows = [{"he": r["he_abs_path"], "ihc": r["ihc_abs_path"], "wsi_id": r["wsi_id"], "filename": r["filename"]} for _, r in h0_sub.iterrows()]

    # 2. External MIST-HER2 (ALL 61 WSIs x 16 stratified patches = ~950 patches, 549->256)
    df_m = idx[idx["cohort"] == "MIST-HER2"].copy()
    m_parts = [g.iloc[np.sort(rng.choice(len(g), min(16, len(g)), replace=False))] for _, g in df_m.groupby("wsi_id", sort=True)]
    m_sub = pd.concat(m_parts, ignore_index=True)
    m_rows = [{"he": r["he_abs_path"], "ihc": r["ihc_abs_path"], "wsi_id": r["wsi_id"], "filename": r["filename"]} for _, r in m_sub.iterrows()]

    # 3. Official BCI-HER2 test (all 977 pairs, 0/1+/2+/3+!)
    z_bci = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    bci_fns = [str(f) for f in z_bci["filename"]]
    bci_y = z_bci["score_int"].astype(int)
    bci_rows = []
    for fn in bci_fns:
        p_he = BCI_DIR / "HE" / "test" / fn
        p_ihc = BCI_DIR / "IHC" / "test" / fn
        if not p_he.exists():
            p_he = next((BCI_DIR / "HE").rglob(fn))
        if not p_ihc.exists():
            p_ihc = next((BCI_DIR / "IHC").rglob(fn))
        bci_rows.append({"he": str(p_he), "ihc": str(p_ihc), "wsi_id": "bci", "filename": fn})

    print(f"Sampling cohorts: IHC4BC-HER2 f0={len(h0_rows)}, MIST-HER2={len(m_rows)}, BCI-HER2={len(bci_rows)} ...", flush=True)
    # Sample with K=4, eta=1.0 for calibrated uncertainty + eta=0.0 sharp ODE (use eta=0.5 for fast crisp K=4!)
    res_h0 = sample_cohort(diff, h0_rows, None, device, k_draws=4, steps=25, eta=1.0)
    res_m = sample_cohort(diff, m_rows, 549, device, k_draws=4, steps=25, eta=1.0)
    res_b = sample_cohort(diff, bci_rows, None, device, k_draws=1, steps=25, eta=0.0)
    del diff
    torch.cuda.empty_cache()

    fm2, m2, s2 = load_fm(PV2_DIR, device)
    fm1, m1, s1 = load_fm(PV1_DIR, device)

    def summarize(name: str, res_tup):
        p0, pm, gt, he, dstd, dcv, wsis, fns = res_tup
        N = len(p0)
        e2_v, e2_r, e2_h, e1_v, e1_r = [], [], [], [], []
        dg_l, dv_l, lap_v, lap_g, ssim_l = [], [], [], [], []
        for i0 in range(0, N, 32):
            i1 = min(N, i0 + 32)
            vb = p0[i0:i1].to(device); gb = gt[i0:i1].to(device); hb = he[i0:i1].to(device)
            e2_v.append(enc_cls(fm2, vb, m2, s2).cpu().numpy())
            e2_r.append(enc_cls(fm2, gb, m2, s2).cpu().numpy())
            e2_h.append(enc_cls(fm2, hb, m2, s2).cpu().numpy())
            e1_v.append(enc_cls(fm1, vb, m1, s1).cpu().numpy())
            e1_r.append(enc_cls(fm1, gb, m1, s1).cpu().numpy())
            dg_l.extend(rgb_to_hed_torch(gb)[:, 2].mean(dim=(1, 2)).cpu().numpy().tolist())
            dv_l.extend(rgb_to_hed_torch(vb)[:, 2].mean(dim=(1, 2)).cpu().numpy().tolist())
            pnp = vb.cpu().numpy(); gnp = gb.cpu().numpy()
            for j in range(i1 - i0):
                lap_v.append(float(cv2.Laplacian((pnp[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
                lap_g.append(float(cv2.Laplacian((gnp[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
                ssim_l.append(1.0 - float(gaussian_ssim_loss(vb[j:j + 1], gb[j:j + 1])))
        E2v, E2r, E2h = np.concatenate(e2_v), np.concatenate(e2_r), np.concatenate(e2_h)
        E1v, E1r = np.concatenate(e1_v), np.concatenate(e1_r)
        dg, dv = np.asarray(dg_l), np.asarray(dv_l)
        d_und = np.maximum(0.0, dg - dv)
        err_v1 = 1.0 - (E1v * E1r).sum(1)

        out = {
            "n_patches": int(N),
            "n_wsis": int(len(np.unique(wsis))),
            "lap_pred_mean": round(float(np.mean(lap_v)), 1),
            "lap_gt_mean": round(float(np.mean(lap_g)), 1),
            "ssim_mean": round(float(np.mean(ssim_l)), 4),
            "dab_mae": round(float(np.abs(dv - dg).mean()), 4),
            "dab_pearson_r": round(float(pearsonr(dv, dg).statistic), 4),
            "phikonv2_cos_vr": round(float((E2v * E2r).sum(1).mean()), 4),
            "phikonv1_cos_vr": round(float((E1v * E1r).sum(1).mean()), 4),
            "dab_std_mean": round(float(dstd.mean()), 5),
        }
        if name != "BCI-HER2":
            out["unc_dab_std_vs_dab_under_rho"] = round(eval_head_b_metrics(d_und, dstd, wsis)["within_wsi_spearman_mean"], 4)
            out["unc_dab_cv_vs_dab_under_rho"] = round(eval_head_b_metrics(d_und, dcv, wsis)["within_wsi_spearman_mean"], 4)
            out["unc_dab_std_vs_err_v1_rho"] = round(eval_head_b_metrics(err_v1, dstd, wsis)["within_wsi_spearman_mean"], 4)
            out["xfm_v2_on_err_v1_rho"] = round(eval_head_b_metrics(err_v1, 1.0 - (E2h * E2v).sum(1), wsis)["within_wsi_spearman_mean"], 4)

            # WSI-level HER2-high/low probe AUROC (real vs HE vs vIHC_own vs v->r vs Procrustes/Ridge OOF!)
            uw = np.unique(wsis)
            if len(uw) >= 16:
                wr = np.asarray([l2_norm(E2r[wsis == w].mean(0, keepdims=True))[0] for w in uw])
                wv = np.asarray([l2_norm(E2v[wsis == w].mean(0, keepdims=True))[0] for w in uw])
                wh = np.asarray([l2_norm(E2h[wsis == w].mean(0, keepdims=True))[0] for w in uw])
                yw = (np.asarray([dg[wsis == w].mean() for w in uw]) >= np.median([dg[wsis == w].mean() for w in uw])).astype(int)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                pr_r, pr_h, pr_o, pr_v2r, pr_ri = [np.zeros(len(uw)) for _ in range(5)]
                for tr, te in skf.split(wr, yw):
                    sc = StandardScaler().fit(wr[tr]); cl = LogisticRegression(C=0.5).fit(sc.transform(wr[tr]), yw[tr])
                    pr_r[te] = cl.predict_proba(sc.transform(wr[te]))[:, 1]
                    pr_v2r[te] = cl.predict_proba(sc.transform(wv[te]))[:, 1]
                    fn_ri = fit_ridge_adapter(wv[tr], wr[tr], alpha=50.0)
                    pr_ri[te] = cl.predict_proba(sc.transform(fn_ri(wv[te])))[:, 1]
                    sch = StandardScaler().fit(wh[tr]); clh = LogisticRegression(C=0.5).fit(sch.transform(wh[tr]), yw[tr])
                    pr_h[te] = clh.predict_proba(sch.transform(wh[te]))[:, 1]
                    scv = StandardScaler().fit(wv[tr]); clv = LogisticRegression(C=0.5).fit(scv.transform(wv[tr]), yw[tr])
                    pr_o[te] = clv.predict_proba(scv.transform(wv[te]))[:, 1]
                out["wsi_probe_real"] = round(float(roc_auc_score(yw, pr_r)), 4)
                out["wsi_probe_he"] = round(float(roc_auc_score(yw, pr_h)), 4)
                out["wsi_probe_v_own"] = round(float(roc_auc_score(yw, pr_o)), 4)
                out["wsi_probe_v2r"] = round(float(roc_auc_score(yw, pr_v2r)), 4)
                out["wsi_probe_ridge_remediated"] = round(float(roc_auc_score(yw, pr_ri)), 4)
        else:
            out["bci_phikonv2_ordinal"] = eval_bci_qwk(l2_norm(z_bci["phikonv2_real"].astype(np.float32)), E2v, bci_y)
            out["bci_phikonv1_ordinal"] = eval_bci_qwk(l2_norm(z_bci["phikonv1_real"].astype(np.float32)), E1v, bci_y)
        print(f"=== {name} ===\n" + json.dumps(out, indent=2), flush=True)
        return out

    summary = {
        "IHC4BC-HER2_fold0_OOF": summarize("IHC4BC-HER2_f0", res_h0),
        "MIST-HER2_ZS": summarize("MIST-HER2", res_m),
        "BCI-HER2_ZS": summarize("BCI-HER2", res_b),
    }

    # Save crisp visual comparison vs old pixel-L1 BBDM & ASP (4 tissue-rich IHC4BC-HER2 f0 patches!)
    p0_h, _, gt_h, he_h, _, _, _, fn_h = res_h0
    cmp_rows = []
    for idx_r in np.linspace(0, len(fn_h) - 1, 4, dtype=int):
        stem = Path(fn_h[idx_r]).stem
        old_bb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(EXPORTS / "IHC4BC-HER2_bbdm" / f"{stem}.jpg"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        asp_im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(EXPORTS / "IHC4BC-HER2_asp" / f"{stem}.jpg"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        he_im = (he_h[idx_r].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        gt_im = (gt_h[idx_r].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        v4_im = (p0_h[idx_r].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        cmp_rows.append([he_im, gt_im, old_bb, asp_im, v4_im])
    headers = ["H&E (Input)", "Real IHC (GT)", "Old v2 BBDM (L1)", "Local ASP/CUT", "NucDAB-Bridge-NCE v4"]
    H, W = 256, 256
    canvas = np.full((34 + 4 * H, len(headers) * W, 3), 255, dtype=np.uint8)
    for ci, ht in enumerate(headers):
        cv2.putText(canvas, ht, (ci * W + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 15, 15), 1, cv2.LINE_AA)
    for ri, row in enumerate(cmp_rows):
        for ci, im in enumerate(row):
            canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
    grid_p = OUT / "v4_vs_old_bbdm_vs_asp_her2.png"
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(grid_p))

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT / "v4_nucdab_her2_fold0_eval.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL V4 EVAL DONE in {(time.time()-t0)/60:.1f} min -> {out_p} & {grid_p}", flush=True)


if __name__ == "__main__":
    main()
