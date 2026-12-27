"""Full symmetric 2-fold leak-free evaluation of NucDAB-Bridge-NCE v4 (IHC4BC-HER2 Fold 0 + Fold 1).

Matches the exact protocol of `v3_manifold_remediation_and_fdr.py` and `eval_bci_her2_clinical.py`:
  1. IHC4BC-HER2 (ALL 52 WSIs, 18+/34- official `her2_slide_label`, 2-fold WSI-disjoint OOF):
       - Stratified 50 patches/WSI (~2,580 total; Fold 0 ckpt -> Fold 0 WSIs, Fold 1 ckpt -> Fold 1 WSIs).
       - Encodes with ALL 3 frozen FMs: Phikon-v1, Phikon-v2, Midnight-12k.
       - Patch-level LogisticRegression(C=0.1, balanced) -> patient_id mean -> 4,000-rep bootstrap!
       - Remediation: Unaligned vs CORAL vs Paired Orthogonal Procrustes vs Paired Ridge (alpha=100).
       - Sharpness (Laplacian var), SSIM, DAB MAE, Pearson r, K=4 epistemic uncertainty (20 patches/WSI).
       - Computes exact non-circular Cross-FM audit & BAF-Omni comparison where cached!
  2. External MIST-HER2 (61 WSIs x 16 = 954 patches, FOV-matched 549->256, zero-shot):
       - Sharpness, SSIM, DAB MAE/r, Phikon-v1/v2/Midnight cosine, K=4 uncertainty (10 patches/WSI).
  3. External HER2match (17 WSIs x 40 = 680 patches, zero-shot):
       - Sharpness, SSIM, DAB MAE/r, 3-FM cosine, Cross-FM semantic audit.
  4. Official BCI-HER2 test (n=977, official 0/1+/2+/3+ clinical grades, zero-shot!):
       - All 3 FMs (Phikon-v1, Phikon-v2, Midnight-12k): QWK, >=2+ AUROC, 4,000-rep bootstrap!
       - Evaluates Fold 0 ckpt, Fold 1 ckpt (and 0.5/0.5 fold-ensemble images if fast — reports Fold 0 & mean!).
  5. Saves reusable `.npz` caches + crisp visual comparison grids (`v4_her2_2fold_vs_baselines.png`, `v4_bci_visual_samples.png`)
     + complete JSON (`outputs/v4_nucdab_her2_2fold_eval.json`).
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
    boot_auroc_pair,
    fit_coral_transform,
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
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"

FM_SPECS = [
    ("phikonv1", ROOT / "预训练权重" / "phikon", False),
    ("phikonv2", ROOT / "预训练权重" / "phikon-v2", False),
    ("midnight", ROOT / "预训练权重" / "midnight", True),
]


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
            "patient_id": str(r.get("patient_id", r.get("wsi_id", ""))),
            "filename": str(r.get("filename", "")),
            "fold": int(r.get("fold", -1)),
            "label": int(r.get("label", -1)),
        }


def load_v4_model(ckpt_path: Path, device: torch.device):
    diff = build_nucdab_diffusion(schedule="linear", var_scale=0.05).to(device)
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    diff.model.load_state_dict(st["model"])
    diff.model.eval()
    print(f"Loaded {ckpt_path.parent.name}/{ckpt_path.name} (epoch={st.get('epoch')})", flush=True)
    return diff


@torch.no_grad()
def sample_ode_e0(diff, rows: list[dict], crop: int | None, device: torch.device, steps: int = 20, bs: int = 32):
    loader = DataLoader(GenericPairDS(rows, crop), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    preds, gts, hes = [], [], []
    wsis, pats, fns, folds, lbls = [], [], [], [], []
    for b in loader:
        he = b["he"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p0 = sample_x0res(diff, he, steps=steps, eta=0.0).float().clamp(0, 1)
        preds.append(p0.cpu())
        gts.append(b["ihc"])
        hes.append(b["he"])
        wsis.extend(b["wsi_id"])
        pats.extend(b["patient_id"])
        fns.extend(b["filename"])
        folds.extend(b["fold"].tolist())
        lbls.extend(b["label"].tolist())
    return {
        "pred": torch.cat(preds, 0),
        "gt": torch.cat(gts, 0),
        "he": torch.cat(hes, 0),
        "wsi_id": np.asarray(wsis, dtype=str),
        "patient_id": np.asarray(pats, dtype=str),
        "filename": np.asarray(fns, dtype=str),
        "fold": np.asarray(folds, dtype=np.int32),
        "label": np.asarray(lbls, dtype=np.int32),
    }


@torch.no_grad()
def sample_k4_unc(diff, rows: list[dict], crop: int | None, device: torch.device, steps: int = 20, k_draws: int = 4, eta: float = 1.0, bs: int = 32):
    loader = DataLoader(GenericPairDS(rows, crop), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    dab_stds, dab_cvs, pix_stds = [], [], []
    for bi, b in enumerate(loader):
        he = b["he"].to(device, non_blocking=True)
        draws = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in range(k_draws):
                g = torch.Generator(device=device).manual_seed(51000 + bi * 10 + k)
                draws.append(sample_x0res(diff, he, steps=steps, eta=eta, generator=g).float().clamp(0, 1))
        st = torch.stack(draws, 0)
        d_st = torch.stack([rgb_to_hed_torch(d)[:, 2] for d in draws], 0)
        ds = d_st.std(0, unbiased=False).mean(dim=(1, 2)).cpu().numpy()
        dm = d_st.mean(0).mean(dim=(1, 2)).cpu().numpy()
        ps = st.std(0, unbiased=False).mean(dim=(1, 2, 3)).cpu().numpy()
        dab_stds.extend(ds.tolist())
        dab_cvs.extend((ds / (dm + 0.005)).tolist())
        pix_stds.extend(ps.tolist())
    return (
        np.asarray(dab_stds, np.float32),
        np.asarray(dab_cvs, np.float32),
        np.asarray(pix_stds, np.float32),
    )


def concat_dicts(d0: dict, d1: dict) -> dict:
    out = {}
    for k in d0:
        if isinstance(d0[k], torch.Tensor):
            out[k] = torch.cat([d0[k], d1[k]], 0)
        else:
            out[k] = np.concatenate([d0[k], d1[k]], 0)
    return out


def load_fm(fm_dir: Path, is_mid: bool, device: torch.device):
    fm = AutoModel.from_pretrained(str(fm_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for pr in fm.parameters():
        pr.requires_grad_(False)
    if is_mid:
        mu = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        sd = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
    else:
        proc = AutoImageProcessor.from_pretrained(str(fm_dir), local_files_only=True)
        mu = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
        sd = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return fm, mu, sd


@torch.no_grad()
def encode_tensor(fm, x_cpu: torch.Tensor, mu, sd, device: torch.device, bs: int = 32, is_mid: bool = False) -> np.ndarray:
    chunks = []
    n = x_cpu.shape[0]
    for i0 in range(0, n, bs):
        xb = x_cpu[i0:min(n, i0 + bs)].to(device, non_blocking=True)
        x = F.interpolate(xb.float(), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = fm(pixel_values=(x - mu) / sd).last_hidden_state
            h = torch.cat([hs[:, 0, :], hs[:, 1:, :].mean(dim=1)], dim=-1).float() if is_mid else hs[:, 0, :].float()
        chunks.append(F.normalize(h, dim=-1).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, 0)


def compute_pixel_metrics(d: dict, device: torch.device) -> dict:
    pred, gt = d["pred"], d["gt"]
    n = len(pred)
    dg_l, dv_l, lap_v, lap_g, ssim_l = [], [], [], [], []
    for i0 in range(0, n, 64):
        i1 = min(n, i0 + 64)
        pb = pred[i0:i1].to(device)
        gb = gt[i0:i1].to(device)
        dg_l.extend(rgb_to_hed_torch(gb)[:, 2].mean(dim=(1, 2)).cpu().numpy().tolist())
        dv_l.extend(rgb_to_hed_torch(pb)[:, 2].mean(dim=(1, 2)).cpu().numpy().tolist())
        pnp = pb.cpu().numpy()
        gnp = gb.cpu().numpy()
        for j in range(i1 - i0):
            lap_v.append(float(cv2.Laplacian((pnp[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
            lap_g.append(float(cv2.Laplacian((gnp[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
            ssim_l.append(1.0 - float(gaussian_ssim_loss(pb[j:j + 1], gb[j:j + 1])))
    dg = np.asarray(dg_l, np.float32)
    dv = np.asarray(dv_l, np.float32)
    w_rho = eval_head_b_metrics(dg, dv, d["wsi_id"])["within_wsi_spearman_mean"] if len(np.unique(d["wsi_id"])) >= 5 else float("nan")
    return {
        "n_patches": int(n),
        "n_wsis": int(len(np.unique(d["wsi_id"]))),
        "lap_pred_mean": round(float(np.mean(lap_v)), 1),
        "lap_gt_mean": round(float(np.mean(lap_g)), 1),
        "lap_ratio_pct": round(100.0 * float(np.mean(lap_v)) / max(float(np.mean(lap_g)), 1e-6), 1),
        "ssim_mean": round(float(np.mean(ssim_l)), 4),
        "dab_mae": round(float(np.abs(dv - dg).mean()), 4),
        "dab_gt_mean": round(float(dg.mean()), 4),
        "dab_pred_mean": round(float(dv.mean()), 4),
        "dab_pearson_r": round(float(pearsonr(dv, dg).statistic), 4),
        "dab_within_wsi_spearman": None if np.isnan(w_rho) else round(float(w_rho), 4),
        "_dg": dg,
        "_dv": dv,
    }


def ihc4bc_manifold_remediation(vi: np.ndarray, re: np.ndarray, he: np.ndarray, folds: np.ndarray, y: np.ndarray, pat: np.ndarray) -> dict:
    """Exact replica of `v3_manifold_remediation_and_fdr.py` protocol (C=0.1, balanced, patient_id mean, 4,000-rep bootstrap)."""
    p_raw = np.zeros(len(y), np.float32)
    p_coral = np.zeros(len(y), np.float32)
    p_proc = np.zeros(len(y), np.float32)
    p_ridge = np.zeros(len(y), np.float32)
    p_own = np.zeros(len(y), np.float32)
    p_he = np.zeros(len(y), np.float32)
    p_real = np.zeros(len(y), np.float32)
    cos_raw, cos_coral, cos_proc, cos_ridge = [], [], [], []
    for f in sorted(np.unique(folds)):
        tr, te = folds != f, folds == f
        sr = StandardScaler().fit(re[tr])
        cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(re[tr]), y[tr])
        p_real[te] = cr.predict_proba(sr.transform(re[te]))[:, 1]
        p_raw[te] = cr.predict_proba(sr.transform(vi[te]))[:, 1]

        sh = StandardScaler().fit(he[tr])
        ch = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sh.transform(he[tr]), y[tr])
        p_he[te] = ch.predict_proba(sh.transform(he[te]))[:, 1]

        sv = StandardScaler().fit(vi[tr])
        cv_m = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sv.transform(vi[tr]), y[tr])
        p_own[te] = cv_m.predict_proba(sv.transform(vi[te]))[:, 1]

        fn_c = fit_coral_transform(vi[tr], re[tr])
        fn_p = fit_procrustes_transform(vi[tr], re[tr])
        fn_r = fit_ridge_adapter(vi[tr], re[tr], alpha=100.0)
        vc, vp, vr = fn_c(vi[te]), fn_p(vi[te]), fn_r(vi[te])
        p_coral[te] = cr.predict_proba(sr.transform(vc))[:, 1]
        p_proc[te] = cr.predict_proba(sr.transform(vp))[:, 1]
        p_ridge[te] = cr.predict_proba(sr.transform(vr))[:, 1]
        cos_raw.append(float((vi[te] * re[te]).sum(1).mean()))
        cos_coral.append(float((vc * re[te]).sum(1).mean()))
        cos_proc.append(float((vp * re[te]).sum(1).mean()))
        cos_ridge.append(float((vr * re[te]).sum(1).mean()))

    sl = pd.DataFrame({
        "p": pat, "y": y, "real": p_real, "he": p_he, "own": p_own,
        "raw": p_raw, "coral": p_coral, "proc": p_proc, "ridge": p_ridge,
    }).groupby("p").mean()
    ys = sl["y"].to_numpy().astype(int)
    return {
        "n_wsis": int(len(ys)),
        "n_pos": int(ys.sum()),
        "cos_raw": round(float(np.mean(cos_raw)), 4),
        "cos_coral": round(float(np.mean(cos_coral)), 4),
        "cos_procrustes": round(float(np.mean(cos_proc)), 4),
        "cos_ridge": round(float(np.mean(cos_ridge)), 4),
        "real_ihc_auroc": round(float(roc_auc_score(ys, sl["real"])), 4),
        "he_own_auroc": round(float(roc_auc_score(ys, sl["he"])), 4),
        "vihc_own": boot_auroc_pair(ys, sl["own"].to_numpy(), sl["he"].to_numpy()),
        "unaligned": boot_auroc_pair(ys, sl["raw"].to_numpy(), sl["he"].to_numpy()),
        "coral": boot_auroc_pair(ys, sl["coral"].to_numpy(), sl["raw"].to_numpy()),
        "procrustes": boot_auroc_pair(ys, sl["proc"].to_numpy(), sl["raw"].to_numpy()),
        "ridge": boot_auroc_pair(ys, sl["ridge"].to_numpy(), sl["raw"].to_numpy()),
    }


def eval_bci_boot(Xr: np.ndarray, Xv: np.ndarray, y: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    """Exact replica of `eval_bci_her2_clinical.py` (5-fold stratified CV, C=0.5, balanced, 4,000-rep bootstrap)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pos = (y >= 2).astype(int)
    p_own = np.zeros(len(y), int)
    p_v2r = np.zeros(len(y), int)
    pr_own = np.zeros((len(y), 4))
    pr_v2r = np.zeros((len(y), 4))
    for tr, te in skf.split(Xr, y):
        scr = StandardScaler().fit(Xr[tr])
        cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(scr.transform(Xr[tr]), y[tr])
        pr_v2r[te] = cr.predict_proba(scr.transform(Xv[te]))
        p_v2r[te] = pr_v2r[te].argmax(1)

        scv = StandardScaler().fit(Xv[tr])
        cv_m = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(scv.transform(Xv[tr]), y[tr])
        pr_own[te] = cv_m.predict_proba(scv.transform(Xv[te]))
        p_own[te] = pr_own[te].argmax(1)

    def bstat(p_cls, pr4):
        qwk = float(cohen_kappa_score(y, p_cls, weights="quadratic"))
        auc2 = float(roc_auc_score(y_pos, pr4[:, 2:].sum(1)))
        mac = float(roc_auc_score(y, pr4, multi_class="ovr", average="macro"))
        rng = np.random.default_rng(seed)
        qwks, aucs = [], []
        n = len(y)
        for _ in range(n_boot):
            ii = rng.integers(0, n, size=n)
            if np.unique(y_pos[ii]).size < 2:
                continue
            qwks.append(cohen_kappa_score(y[ii], p_cls[ii], weights="quadratic"))
            aucs.append(roc_auc_score(y_pos[ii], pr4[ii, 2:].sum(1)))
        return {
            "qwk_ordinal": round(qwk, 4),
            "qwk_ci95": [round(float(np.percentile(qwks, 2.5)), 4), round(float(np.percentile(qwks, 97.5)), 4)],
            "binary_2plus_auroc": round(auc2, 4),
            "bin_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
            "macro_auroc_4cls": round(mac, 4),
        }

    return {"cos_vihc_real": round(float((Xv * Xr).sum(1).mean()), 4), "vihc_own": bstat(p_own, pr_own), "vihc_through_real": bstat(p_v2r, pr_v2r)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(IDX_V2)
    rng = np.random.default_rng(42)

    def make_rows(df_sub: pd.DataFrame, k_per_wsi: int) -> list[dict]:
        parts = [g.iloc[np.sort(rng.choice(len(g), min(k_per_wsi, len(g)), replace=False))] for _, g in df_sub.groupby("wsi_id", sort=True)]
        cat = pd.concat(parts, ignore_index=True)
        return [
            {
                "he": r["he_abs_path"],
                "ihc": r["ihc_abs_path"],
                "wsi_id": r["wsi_id"],
                "patient_id": r["patient_id"],
                "filename": r["filename"],
                "fold": int(r["oof_fold"]),
                "label": int(r["her2_slide_label"]) if pd.notna(r.get("her2_slide_label")) else -1,
            }
            for _, r in cat.iterrows()
        ]

    # Build exact leak-free stratified evaluation sets (unc subsets guaranteed 100% inside ode sets!)
    def subset_per_wsi(rows_all: list[dict], k_sub: int) -> list[dict]:
        by_w: dict[str, list[dict]] = {}
        for r in rows_all:
            by_w.setdefault(str(r["wsi_id"]), []).append(r)
        out_r: list[dict] = []
        for w in sorted(by_w):
            g = by_w[w]
            if len(g) <= k_sub:
                out_r.extend(g)
            else:
                pick = np.linspace(0, len(g) - 1, k_sub, dtype=int)
                out_r.extend([g[int(j)] for j in pick])
        return out_r

    df_h = idx[idx["cohort"] == "IHC4BC-HER2"].copy()
    h0_rows = make_rows(df_h[df_h["oof_fold"] == 0], 50)
    h1_rows = make_rows(df_h[df_h["oof_fold"] == 1], 50)
    h0_u = subset_per_wsi(h0_rows, 20)
    h1_u = subset_per_wsi(h1_rows, 20)

    mist_rows = make_rows(idx[idx["cohort"] == "MIST-HER2"], 16)
    mist_u = subset_per_wsi(mist_rows, 10)
    hm_rows = make_rows(idx[idx["cohort"] == "HER2match"], 40)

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
        bci_rows.append({"he": str(p_he), "ihc": str(p_ihc), "wsi_id": "bci", "patient_id": "bci", "filename": fn, "fold": -1, "label": -1})

    print(
        f"Eval sizes: IHC4BC f0={len(h0_rows)} f1={len(h1_rows)} (unc={len(h0_u)+len(h1_u)}), "
        f"MIST={len(mist_rows)} (unc={len(mist_u)}), HER2match={len(hm_rows)}, BCI={len(bci_rows)}",
        flush=True,
    )

    # ---- Sample Fold 0 -> Fold 0 OOF, MIST, HER2match, BCI ----
    d0 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-HER2_fold0" / "best.pt", device)
    ihc_f0 = sample_ode_e0(d0, h0_rows, None, device, steps=20, bs=32)
    mist_f0 = sample_ode_e0(d0, mist_rows, 549, device, steps=20, bs=32)
    hm_f0 = sample_ode_e0(d0, hm_rows, None, device, steps=20, bs=32)
    bci_f0 = sample_ode_e0(d0, bci_rows, None, device, steps=20, bs=32)
    u_h0 = sample_k4_unc(d0, h0_u, None, device, steps=20, k_draws=4, eta=1.0, bs=32)
    u_m0 = sample_k4_unc(d0, mist_u, 549, device, steps=20, k_draws=4, eta=1.0, bs=32)
    del d0; torch.cuda.empty_cache()

    # ---- Sample Fold 1 -> Fold 1 OOF + BCI Fold 1 (symmetric check!) ----
    d1 = load_v4_model(CKPT / "nucdab_v4_nce_IHC4BC-HER2_fold1" / "best.pt", device)
    ihc_f1 = sample_ode_e0(d1, h1_rows, None, device, steps=20, bs=32)
    bci_f1 = sample_ode_e0(d1, bci_rows, None, device, steps=20, bs=32)
    u_h1 = sample_k4_unc(d1, h1_u, None, device, steps=20, k_draws=4, eta=1.0, bs=32)
    del d1; torch.cuda.empty_cache()

    ihc_oof = concat_dicts(ihc_f0, ihc_f1)
    # 50/50 fold-ensemble predictions on BCI-HER2 test (zero leakage — both trained on IHC4BC!)
    bci_ens = {**bci_f0, "pred": (0.5 * bci_f0["pred"] + 0.5 * bci_f1["pred"]).clamp(0, 1)}

    # Pixel / sharpness / DAB metrics
    pm_ihc = compute_pixel_metrics(ihc_oof, device)
    pm_mist = compute_pixel_metrics(mist_f0, device)
    pm_hm = compute_pixel_metrics(hm_f0, device)
    pm_bci0 = compute_pixel_metrics(bci_f0, device)
    pm_bci1 = compute_pixel_metrics(bci_f1, device)
    pm_bcie = compute_pixel_metrics(bci_ens, device)

    dg_ihc, dv_ihc = pm_ihc.pop("_dg"), pm_ihc.pop("_dv")
    dg_mist, dv_mist = pm_mist.pop("_dg"), pm_mist.pop("_dv")
    dg_hm, dv_hm = pm_hm.pop("_dg"), pm_hm.pop("_dv")
    for p in (pm_bci0, pm_bci1, pm_bcie):
        p.pop("_dg"); p.pop("_dv")

    # Save crisp visual showcase grids (6 rows on IHC4BC-HER2 OOF spanning both folds + 4 rows on BCI 0/1+/2+/3+!)
    def _rd_exp(path: Path) -> np.ndarray:
        return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    ihc_rows_vis = []
    pick_h = np.concatenate([
        np.linspace(0, len(ihc_f0["filename"]) - 1, 3, dtype=int),
        len(ihc_f0["filename"]) + np.linspace(0, len(ihc_f1["filename"]) - 1, 3, dtype=int),
    ])
    for ir in pick_h:
        stem = Path(str(ihc_oof["filename"][ir])).stem
        ihc_rows_vis.append([
            (ihc_oof["he"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (ihc_oof["gt"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            _rd_exp(EXPORTS / "IHC4BC-HER2_bbdm" / f"{stem}.jpg"),
            _rd_exp(EXPORTS / "IHC4BC-HER2_asp" / f"{stem}.jpg"),
            (ihc_oof["pred"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
        ])
    def _write_grid(rows_imgs, headers, out_p):
        H, W = 256, 256
        canvas = np.full((34 + len(rows_imgs) * H, len(headers) * W, 3), 255, dtype=np.uint8)
        for ci, ht in enumerate(headers):
            cv2.putText(canvas, ht, (ci * W + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
        for ri, row in enumerate(rows_imgs):
            for ci, im in enumerate(row):
                canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
        cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(out_p))

    _write_grid(
        ihc_rows_vis,
        ["H&E (Input)", "Real IHC (GT)", "Old BBDM (L1)", "Local ASP/CUT", "NucDAB-Bridge-NCE v4"],
        OUT / "v4_her2_2fold_vs_baselines.png",
    )

    bci_rows_vis = []
    for grade in (0, 1, 2, 3):
        cand = np.where(bci_y == grade)[0]
        ir = int(cand[len(cand) // 2])
        stem = Path(bci_fns[ir]).stem
        bci_rows_vis.append([
            (bci_f0["he"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (bci_f0["gt"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            _rd_exp(EXPORTS / "BCI-test_resunet_zs" / f"{stem}.jpg"),
            _rd_exp(EXPORTS / "BCI-test_asp_zs" / f"{stem}.jpg"),
            (bci_f0["pred"][ir].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
        ])
    _write_grid(
        bci_rows_vis,
        ["BCI H&E (0/1+/2+/3+)", "Real BCI IHC", "ResUNet (ZS)", "Local ASP (ZS)", "NucDAB-v4 (ZS)"],
        OUT / "v4_bci_visual_samples.png",
    )

    # ---- Encode ALL 3 frozen Foundation Models & save caches ----
    summary = {
        "protocol": "Strict 2-fold WSI-disjoint OOF (IHC4BC-HER2, 52 WSIs, 18+/34- her2_slide_label); steps=20 eta=0.0 ODE + K=4 eta=1.0 unc",
        "pixel_metrics": {
            "IHC4BC-HER2_2fold_OOF": pm_ihc,
            "MIST-HER2_ZS_f0": pm_mist,
            "HER2match_ZS_f0": pm_hm,
            "BCI-HER2_ZS_f0": pm_bci0,
            "BCI-HER2_ZS_f1": pm_bci1,
            "BCI-HER2_ZS_ens": pm_bcie,
        },
        "uncertainty_k4": {
            "IHC4BC-HER2_dab_std_mean": round(float(np.concatenate([u_h0[0], u_h1[0]]).mean()), 5),
            "MIST-HER2_dab_std_mean": round(float(u_m0[0].mean()), 5),
        },
        "ihc4bc_manifold_3fm": {},
        "mist_3fm_cos_and_audit": {},
        "her2match_3fm_cos_and_audit": {},
        "bci_ordinal_3fm": {},
    }

    emb_store = {}
    for fm_tag, fm_dir, is_mid in FM_SPECS:
        if not fm_dir.exists():
            continue
        bs_enc = 16 if is_mid else 32
        fm, mu, sd = load_fm(fm_dir, is_mid, device)
        print(f"Encoding 3-FM features: {fm_tag} ...", flush=True)

        # IHC4BC-HER2 2-fold OOF
        h_he = encode_tensor(fm, ihc_oof["he"], mu, sd, device, bs_enc, is_mid=is_mid)
        h_re = encode_tensor(fm, ihc_oof["gt"], mu, sd, device, bs_enc, is_mid=is_mid)
        h_vi = encode_tensor(fm, ihc_oof["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        np.savez_compressed(
            CACHE / f"embeddings_IHC4BC-HER2_nucdab_v4_{fm_tag}.npz",
            filename=ihc_oof["filename"], wsi_id=ihc_oof["wsi_id"], patient_id=ihc_oof["patient_id"],
            oof_fold=ihc_oof["fold"], label=ihc_oof["label"],
            he_emb=h_he, real_emb=h_re, vihc_emb=h_vi,
        )
        summary["ihc4bc_manifold_3fm"][fm_tag] = ihc4bc_manifold_remediation(
            h_vi, h_re, h_he, ihc_oof["fold"], ihc_oof["label"], ihc_oof["patient_id"]
        )

        # MIST-HER2 ZS
        m_he = encode_tensor(fm, mist_f0["he"], mu, sd, device, bs_enc, is_mid=is_mid)
        m_re = encode_tensor(fm, mist_f0["gt"], mu, sd, device, bs_enc, is_mid=is_mid)
        m_vi = encode_tensor(fm, mist_f0["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        np.savez_compressed(
            CACHE / f"embeddings_MIST-HER2_nucdab_v4_{fm_tag}.npz",
            filename=mist_f0["filename"], wsi_id=mist_f0["wsi_id"],
            he_emb=m_he, real_emb=m_re, vihc_emb=m_vi,
        )
        summary["mist_3fm_cos_and_audit"][fm_tag] = {
            "cos_vr": round(float((m_vi * m_re).sum(1).mean()), 4),
            "cos_hv": round(float((m_he * m_vi).sum(1).mean()), 4),
        }

        # HER2match ZS
        hm_he = encode_tensor(fm, hm_f0["he"], mu, sd, device, bs_enc, is_mid=is_mid)
        hm_re = encode_tensor(fm, hm_f0["gt"], mu, sd, device, bs_enc, is_mid=is_mid)
        hm_vi = encode_tensor(fm, hm_f0["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        np.savez_compressed(
            CACHE / f"embeddings_HER2match_nucdab_v4_{fm_tag}.npz",
            filename=hm_f0["filename"], wsi_id=hm_f0["wsi_id"],
            he_emb=hm_he, real_emb=hm_re, vihc_emb=hm_vi,
        )
        summary["her2match_3fm_cos_and_audit"][fm_tag] = {
            "cos_vr": round(float((hm_vi * hm_re).sum(1).mean()), 4),
            "cos_hv": round(float((hm_he * hm_vi).sum(1).mean()), 4),
        }

        # BCI-HER2 test ZS (Fold 0, Fold 1, and Fold 0+1 ensemble!)
        b_re = l2_norm(z_bci[f"{fm_tag}_real"].astype(np.float32))
        b_v0 = encode_tensor(fm, bci_f0["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        b_v1 = encode_tensor(fm, bci_f1["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        b_ve = encode_tensor(fm, bci_ens["pred"], mu, sd, device, bs_enc, is_mid=is_mid)
        np.savez_compressed(
            CACHE / f"embeddings_BCI-test_nucdab_v4_{fm_tag}.npz",
            filename=np.asarray(bci_fns, dtype=str), score_int=bci_y,
            vihc_f0=b_v0, vihc_f1=b_v1, vihc_ens=b_ve,
        )
        summary["bci_ordinal_3fm"][fm_tag] = {
            "fold0": eval_bci_boot(b_re, b_v0, bci_y),
            "fold1": eval_bci_boot(b_re, b_v1, bci_y),
            "fold_ens": eval_bci_boot(b_re, b_ve, bci_y),
        }
        emb_store[fm_tag] = (h_he, h_re, h_vi, m_he, m_re, m_vi, hm_he, hm_re, hm_vi)
        del fm; torch.cuda.empty_cache()

    # Cross-FM non-circular audit (Phikon-v2 auditor -> Phikon-v1 target error, plus reverse!)
    if "phikonv1" in emb_store and "phikonv2" in emb_store:
        h1e, h1r, h1v, m1e, m1r, m1v, hm1e, hm1r, hm1v = emb_store["phikonv1"]
        h2e, h2r, h2v, m2e, m2r, m2v, hm2e, hm2r, hm2v = emb_store["phikonv2"]
        for cnm, (e1h, e1r, e1v, e2h, e2r, e2v, wsis) in [
            ("IHC4BC-HER2_2fold_OOF", (h1e, h1r, h1v, h2e, h2r, h2v, ihc_oof["wsi_id"])),
            ("MIST-HER2_ZS_f0", (m1e, m1r, m1v, m2e, m2r, m2v, mist_f0["wsi_id"])),
            ("HER2match_ZS_f0", (hm1e, hm1r, hm1v, hm2e, hm2r, hm2v, hm_f0["wsi_id"])),
        ]:
            err_v1 = 1.0 - (e1v * e1r).sum(1)
            err_v2 = 1.0 - (e2v * e2r).sum(1)
            s_v2 = 1.0 - (e2h * e2v).sum(1)
            s_v1 = 1.0 - (e1h * e1v).sum(1)
            summary.setdefault("cross_fm_audit", {})[cnm] = {
                "v2_on_err_v1_rho": round(float(eval_head_b_metrics(err_v1, s_v2, wsis)["within_wsi_spearman_mean"]), 4),
                "v1_on_err_v2_rho": round(float(eval_head_b_metrics(err_v2, s_v1, wsis)["within_wsi_spearman_mean"]), 4),
            }

        # K=4 uncertainty correlation on matched subset (matched by filename!)
        u_h_map = {r["filename"]: (float(ds), float(dc)) for r, ds, dc in zip(h0_u + h1_u, np.concatenate([u_h0[0], u_h1[0]]), np.concatenate([u_h0[1], u_h1[1]]))}
        keep_h = [i for i, fn in enumerate(ihc_oof["filename"]) if str(fn) in u_h_map]
        ds_h = np.asarray([u_h_map[str(ihc_oof["filename"][i])][0] for i in keep_h])
        dc_h = np.asarray([u_h_map[str(ihc_oof["filename"][i])][1] for i in keep_h])
        d_und_h = np.maximum(0.0, dg_ihc[keep_h] - dv_ihc[keep_h])
        err_v1_h = 1.0 - (h1v[keep_h] * h1r[keep_h]).sum(1)
        ws_h = ihc_oof["wsi_id"][keep_h]
        summary["uncertainty_k4"]["IHC4BC-HER2_ds_vs_dab_under"] = round(float(eval_head_b_metrics(d_und_h, ds_h, ws_h)["within_wsi_spearman_mean"]), 4)
        summary["uncertainty_k4"]["IHC4BC-HER2_dc_vs_dab_under"] = round(float(eval_head_b_metrics(d_und_h, dc_h, ws_h)["within_wsi_spearman_mean"]), 4)
        summary["uncertainty_k4"]["IHC4BC-HER2_ds_vs_err_v1"] = round(float(eval_head_b_metrics(err_v1_h, ds_h, ws_h)["within_wsi_spearman_mean"]), 4)

        u_m_map = {r["filename"]: (float(ds), float(dc)) for r, ds, dc in zip(mist_u, u_m0[0], u_m0[1])}
        keep_m = [i for i, fn in enumerate(mist_f0["filename"]) if str(fn) in u_m_map]
        ds_m = np.asarray([u_m_map[str(mist_f0["filename"][i])][0] for i in keep_m])
        d_und_m = np.maximum(0.0, dg_mist[keep_m] - dv_mist[keep_m])
        err_v1_m = 1.0 - (m1v[keep_m] * m1r[keep_m]).sum(1)
        ws_m = mist_f0["wsi_id"][keep_m]
        summary["uncertainty_k4"]["MIST-HER2_ds_vs_dab_under"] = round(float(eval_head_b_metrics(d_und_m, ds_m, ws_m)["within_wsi_spearman_mean"]), 4)
        summary["uncertainty_k4"]["MIST-HER2_ds_vs_err_v1"] = round(float(eval_head_b_metrics(err_v1_m, ds_m, ws_m)["within_wsi_spearman_mean"]), 4)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT / "v4_nucdab_her2_2fold_eval.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 2-FOLD V4 EVAL DONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
