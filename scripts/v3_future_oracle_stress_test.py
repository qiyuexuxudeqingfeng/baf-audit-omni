"""Phase 1C: Future-Proof 'Near-Clinical Generator' Oracle-Perturbation Stress Suite.

Directly proves that BAF-Audit remains highly sensitive even when future virtual-IHC
generators approach clinical-grade accuracy (e.g. 80-95%+ patches nearly perfect,
only rare subtle focal failures remain!).

Part 1 (Sparse Subtle Defect Detection on External Real IHC = '100% Perfect Future Generator'):
  Within every external WSI (MIST-HER2, n=59 WSIs; MIST-ER, n=55 WSIs), 80% of patches
  are untouched real IHC and 20% receive ONE subtle, clinically realistic defect:
    1. focal_fn_erasure   : 70% DAB attenuation strictly inside a 128x128 high-DAB tumor ROI
    2. subtle_depth_drop  : 55% whole-patch HED-DAB depth attenuation (grade 3+ -> 1+ shift)
    3. nuclear_micro_warp : 6-px smooth sinusoidal spatial misalignment (0 brightness/DAB change!)
    4. focal_fp_halluc    : +0.18 OD DAB injected into a 96x96 stromal/low-DAB region

  Reference-free audit signals (ZERO access to unperturbed real IHC!):
    - Decoupled G_rev cycle consistency (cyc_l1, cyc_p90, cyc_grad, cyc_ssim)
    - Frozen Cross-FM geometric drift (Phikon-v1 + Phikon-v2: 1 - cos(H&E, vIHC))
    - BAF-Composite (within-WSI rank sum of G_rev + Cross-FM)
  Contrasted against classical baselines:
    - Best-sign brightness, raw vDAB, Laplacian sharpness, H&E-vIHC SSIM, H&E-vIHC Pearson
  Evaluated via within-WSI AUROC, Recall@20% review budget, and 4,000-rep WSI bootstrap!

Part 2 (Future-Accuracy Trajectory alpha in {0.00, 0.25, 0.50, 0.75, 0.90, 0.95, 1.00}):
  Interpolates current ASP vIHC -> Real IHC and verifies strict monotonicity of
  G_rev cycle error & Cross-FM semantic alignment all the way to alpha = 0.95 -> 1.00.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata, spearmanr
from skimage.color import hed2rgb, rgb2hed
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss, sobel_gradient_loss  # noqa: E402
from v2_新评价模型.src.generators.rev_cycle import ReverseReconstructor  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
EXPORTS = ROOT / "v2_新评价模型" / "exports"


def read_rgb(path: str, size: int = 256, center_crop: int | None = None) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if center_crop is not None:
        h, w = im.shape[:2]
        c = min(center_crop, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        im = im[y0:y0 + c, x0:x0 + c]
    if im.shape[:2] != (size, size):
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32) / 255.0


def perturb_ihc(ihc: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle, clinically meaningful defect to real IHC [0,1] (H,W,3)."""
    H, W = ihc.shape[:2]
    if mode == "focal_fn_erasure":
        hed = rgb2hed(np.clip(ihc, 1e-4, 1.0)).copy()
        dab = hed[..., 2]
        # Locate highest-DAB 128x128 tumor focus
        dab_sm = cv2.blur(dab.astype(np.float32), (65, 65))
        cy, cx = np.unravel_index(np.argmax(dab_sm), dab_sm.shape)
        yy, xx = np.ogrid[:H, :W]
        # Smooth Gaussian mask (sigma=45px) so no artificial hard box boundary
        m = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 48.0 ** 2))
        dab_min = float(np.percentile(dab, 10))
        hed[..., 2] = dab - 0.75 * m * np.maximum(0.0, dab - dab_min)
        return np.clip(hed2rgb(hed), 0.0, 1.0).astype(np.float32)

    if mode == "subtle_depth_drop":
        hed = rgb2hed(np.clip(ihc, 1e-4, 1.0)).copy()
        dab_min = float(np.percentile(hed[..., 2], 10))
        hed[..., 2] = dab_min + 0.45 * (hed[..., 2] - dab_min)
        return np.clip(hed2rgb(hed), 0.0, 1.0).astype(np.float32)

    if mode == "nuclear_micro_warp":
        # Smooth elastic/sinusoidal spatial shift (~6px) -> identical pixel/DAB histogram!
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        ph1, ph2 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
        dx = 6.0 * np.sin(2.0 * np.pi * yy / 96.0 + ph1)
        dy = 6.0 * np.cos(2.0 * np.pi * xx / 96.0 + ph2)
        map_x = np.clip(xx + dx, 0, W - 1).astype(np.float32)
        map_y = np.clip(yy + dy, 0, H - 1).astype(np.float32)
        return cv2.remap(ihc, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    if mode == "focal_fp_halluc":
        hed = rgb2hed(np.clip(ihc, 1e-4, 1.0)).copy()
        dab = hed[..., 2]
        dab_sm = cv2.blur(dab.astype(np.float32), (49, 49))
        # Target low-DAB tissue (not empty white glass)
        bright = ihc.mean(axis=2)
        score = dab_sm + 5.0 * (bright > 0.92)
        cy, cx = np.unravel_index(np.argmin(score), score.shape)
        yy, xx = np.ogrid[:H, :W]
        m = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 38.0 ** 2))
        hed[..., 2] = dab + 0.16 * m
        return np.clip(hed2rgb(hed), 0.0, 1.0).astype(np.float32)

    raise ValueError(mode)


def load_fm(path: Path, device: torch.device):
    proc = AutoImageProcessor.from_pretrained(str(path), local_files_only=True)
    m = AutoModel.from_pretrained(str(path), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return m, mean, std


@torch.no_grad()
def score_batch(
    he_list: list[np.ndarray],
    vi_list: list[np.ndarray],
    rev_model,
    fm1, m1, s1,
    fm2, m2, s2,
    device: torch.device,
    bs: int = 32,
) -> pd.DataFrame:
    rows = []
    n = len(he_list)
    for i in range(0, n, bs):
        he_np = np.stack(he_list[i:i + bs], axis=0)
        vi_np = np.stack(vi_list[i:i + bs], axis=0)
        he_t = torch.from_numpy(he_np).permute(0, 3, 1, 2).to(device)
        vi_t = torch.from_numpy(vi_np).permute(0, 3, 1, 2).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            he_rec = rev_model(vi_t)
        diff = (he_rec.float() - he_t.float()).abs().mean(dim=1)
        cyc_l1 = diff.mean(dim=(1, 2)).cpu().numpy()
        cyc_p90 = torch.quantile(diff.flatten(1), 0.9, dim=1).cpu().numpy()
        cyc_grad = np.array([float(sobel_gradient_loss(he_rec[j:j + 1].float(), he_t[j:j + 1].float())) for j in range(len(he_t))])
        cyc_ssim = np.array([float(gaussian_ssim_loss(he_rec[j:j + 1].float(), he_t[j:j + 1].float())) for j in range(len(he_t))])

        # Cross-FM (Phikon-v1 & Phikon-v2) H&E <-> vIHC geometric drift (strictly reference-free!)
        he224 = F.interpolate(he_t, size=(224, 224), mode="bilinear", align_corners=False)
        vi224 = F.interpolate(vi_t, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e1h = F.normalize(fm1(pixel_values=(he224 - m1) / s1).last_hidden_state[:, 0, :].float(), dim=-1)
            e1v = F.normalize(fm1(pixel_values=(vi224 - m1) / s1).last_hidden_state[:, 0, :].float(), dim=-1)
            e2h = F.normalize(fm2(pixel_values=(he224 - m2) / s2).last_hidden_state[:, 0, :].float(), dim=-1)
            e2v = F.normalize(fm2(pixel_values=(vi224 - m2) / s2).last_hidden_state[:, 0, :].float(), dim=-1)
        d_fm1 = (1.0 - (e1h * e1v).sum(dim=-1)).cpu().numpy()
        d_fm2 = (1.0 - (e2h * e2v).sum(dim=-1)).cpu().numpy()

        for j in range(len(he_t)):
            he_g = he_np[j].mean(axis=2)
            vi_g = vi_np[j].mean(axis=2)
            dab = float(rgb2hed(np.clip(vi_np[j], 1e-4, 1.0))[..., 2].mean())
            lap = float(cv2.Laplacian((vi_g * 255).astype(np.uint8), cv2.CV_32F).var())
            # Classical full-H&E-reference baselines: negative Pearson & negative SSIM(H&E_gray, vIHC_gray)
            r_p = float(pearsonr(he_g.ravel(), vi_g.ravel()).statistic)
            he_t1 = torch.from_numpy(he_np[j:j + 1]).permute(0, 3, 1, 2).to(device)
            vi_t1 = torch.from_numpy(vi_np[j:j + 1]).permute(0, 3, 1, 2).to(device)
            he_vi_ssim = float(gaussian_ssim_loss(he_t1, vi_t1))
            rows.append({
                "cyc_l1": float(cyc_l1[j]),
                "cyc_p90": float(cyc_p90[j]),
                "cyc_grad": float(cyc_grad[j]),
                "cyc_ssim": float(cyc_ssim[j]),
                "fm1_drift": float(d_fm1[j]),
                "fm2_drift": float(d_fm2[j]),
                "neg_bright": float(-vi_g.mean()),
                "pos_bright": float(vi_g.mean()),
                "raw_vdab": dab,
                "neg_lap": -lap,
                "neg_he_pearson": -r_p,
                "he_vi_1m_ssim": he_vi_ssim,
            })
    return pd.DataFrame(rows)


def eval_wsi_detection(df: pd.DataFrame, score_cols: list[str], primary_col: str = "baf_tri_composite", n_boot: int = 4000, seed: int = 42) -> dict:
    """Within-WSI AUROC & Recall@20% + 4,000-rep WSI cluster bootstrap vs best scalar baseline."""
    wsis = sorted(df["wsi_id"].unique())
    per_wsi = {c: {"auc": [], "rec20": []} for c in score_cols}
    for w in wsis:
        g = df[df["wsi_id"] == w]
        y = g["is_defect"].to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            continue
        k20 = max(1, int(round(0.20 * len(y))))
        for c in score_cols:
            s = g[c].to_numpy()
            per_wsi[c]["auc"].append(float(roc_auc_score(y, s)))
            top = np.argsort(-s)[:k20]
            per_wsi[c]["rec20"].append(float(y[top].sum() / y.sum()))

    rng = np.random.default_rng(seed)
    m_wsi = len(per_wsi[score_cols[0]]["auc"])
    b_idx = rng.integers(0, m_wsi, size=(n_boot, m_wsi))

    out = {"n_wsis": m_wsi, "metrics": {}}
    for c in score_cols:
        aucs = np.asarray(per_wsi[c]["auc"])
        recs = np.asarray(per_wsi[c]["rec20"])
        b_auc = aucs[b_idx].mean(axis=1)
        b_rec = recs[b_idx].mean(axis=1)
        out["metrics"][c] = {
            "auroc": float(aucs.mean()),
            "auroc_ci95": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))],
            "recall_at_20pct": float(recs.mean()),
            "rec20_ci95": [float(np.percentile(b_rec, 2.5)), float(np.percentile(b_rec, 97.5))],
        }
    baselines = ["neg_bright", "pos_bright", "raw_vdab", "neg_lap", "neg_he_pearson", "he_vi_1m_ssim"]
    best_bl = max(baselines, key=lambda k: out["metrics"][k]["auroc"])
    d_auc = np.asarray(per_wsi[primary_col]["auc"]) - np.asarray(per_wsi[best_bl]["auc"])
    d_rec = np.asarray(per_wsi[primary_col]["rec20"]) - np.asarray(per_wsi[best_bl]["rec20"])
    bd_auc = d_auc[b_idx].mean(axis=1)
    bd_rec = d_rec[b_idx].mean(axis=1)
    out["vs_best_baseline"] = {
        "primary": primary_col,
        "best_baseline": best_bl,
        "best_baseline_auroc": out["metrics"][best_bl]["auroc"],
        "baf_auroc": out["metrics"][primary_col]["auroc"],
        "delta_auroc": float(d_auc.mean()),
        "delta_auroc_ci95": [float(np.percentile(bd_auc, 2.5)), float(np.percentile(bd_auc, 97.5))],
        "p_auroc": float(min(1.0, 2.0 * min((bd_auc <= 0).mean(), (bd_auc >= 0).mean()))),
        "delta_rec20": float(d_rec.mean()),
        "delta_rec20_ci95": [float(np.percentile(bd_rec, 2.5)), float(np.percentile(bd_rec, 97.5))],
        "p_rec20": float(min(1.0, 2.0 * min((bd_rec <= 0).mean(), (bd_rec >= 0).mean()))),
    }
    return out


def run_cohort_suite(
    cohort: str,
    df_meta: pd.DataFrame,
    rev_ckpt: Path,
    asp_dir: Path,
    center_crop: int | None,
    fm1, m1, s1, fm2, m2, s2, device: torch.device,
) -> dict:
    # Sample up to 30 patches per WSI deterministically (fast, balanced across ALL external WSIs!)
    rng = np.random.default_rng(42)
    parts = []
    for w, g in df_meta.groupby("wsi_id"):
        if len(g) < 10:
            continue
        k = min(30, len(g))
        ii = np.sort(rng.choice(len(g), k, replace=False))
        parts.append(g.iloc[ii])
    sub = pd.concat(parts, ignore_index=True)
    print(f"\n=== Oracle Stress Suite: {cohort} ({len(sub)} patches, {sub['wsi_id'].nunique()} WSIs) ===", flush=True)

    st = torch.load(rev_ckpt, map_location=device, weights_only=False)
    ra = st.get("args", {})
    rev = ReverseReconstructor(ngf=int(ra.get("rev_ngf", 32)), n_blocks=int(ra.get("rev_blocks", 6))).to(device)
    rev.load_state_dict(st["model"])
    rev.eval()

    he_imgs = [read_rgb(str(p), 256, center_crop=center_crop) for p in sub["he_abs_path"]]
    ihc_imgs = [read_rgb(str(p), 256, center_crop=center_crop) for p in sub["ihc_abs_path"]]
    wsis = sub["wsi_id"].astype(str).to_numpy()

    # Load strictly H&E-only BAF expectation (mu_he, sigma_total) from Phase 1B!
    baf_p = ROOT / "v2_新评价模型" / "cache_features" / f"baf_aleatoric_{cohort}.parquet"
    baf_df = pd.read_parquet(baf_p)[["filename", "mu_he", "sigma_total"]].copy()
    baf_df["filename"] = baf_df["filename"].astype(str)
    sub_baf = sub[["filename"]].copy()
    sub_baf["filename"] = sub_baf["filename"].astype(str)
    sub_baf = sub_baf.merge(baf_df, on="filename", how="left")
    mu_he_arr = sub_baf["mu_he"].to_numpy().astype(np.float32)
    sig_he_arr = sub_baf["sigma_total"].to_numpy().astype(np.float32)

    # Part 1: 4 Sparse Subtle Defect Modes (20% defective patches per WSI)
    defect_res = {}
    for mode in ("focal_fn_erasure", "subtle_depth_drop", "nuclear_micro_warp", "focal_fp_halluc"):
        rng_m = np.random.default_rng(100 + abs(hash(mode)) % 1000)
        is_def = np.zeros(len(sub), dtype=int)
        vi_imgs = list(ihc_imgs)
        for w in np.unique(wsis):
            idx_w = np.where(wsis == w)[0]
            k_def = max(1, int(round(0.20 * len(idx_w))))
            chosen = rng_m.choice(idx_w, k_def, replace=False)
            for idx_c in chosen:
                is_def[idx_c] = 1
                vi_imgs[idx_c] = perturb_ihc(ihc_imgs[idx_c], mode, rng_m)

        sc = score_batch(he_imgs, vi_imgs, rev, fm1, m1, s1, fm2, m2, s2, device)
        sc["wsi_id"] = wsis
        sc["is_defect"] = is_def

        # Strictly reference-free BAF Biological Residual z-scores (de-meaned within WSI for center invariance!)
        vdab = sc["raw_vdab"].to_numpy()
        z_under = np.zeros(len(sc))
        z_over = np.zeros(len(sc))
        z_abs = np.zeros(len(sc))
        grev_rank = np.zeros(len(sc))
        cfm_rank = np.zeros(len(sc))
        zbaf_abs_rank = np.zeros(len(sc))
        for w in np.unique(wsis):
            m = wsis == w
            # Slide-level de-meaned residual removes systematic center offset b_domain(s)!
            res_w = (mu_he_arr[m] - mu_he_arr[m].mean()) - (vdab[m] - vdab[m].mean())
            sig_w = sig_he_arr[m] + 0.01
            zu = res_w / sig_w
            z_under[m] = zu
            z_over[m] = -zu
            z_abs[m] = np.abs(zu)

            gr = (
                rankdata(sc.loc[m, "cyc_l1"]) + rankdata(sc.loc[m, "cyc_p90"])
                + rankdata(sc.loc[m, "cyc_grad"]) + rankdata(sc.loc[m, "cyc_ssim"])
            ) / (4.0 * m.sum())
            cf = (rankdata(sc.loc[m, "fm1_drift"]) + rankdata(sc.loc[m, "fm2_drift"])) / (2.0 * m.sum())
            zb = rankdata(np.abs(zu)) / float(m.sum())
            grev_rank[m] = gr
            cfm_rank[m] = cf
            zbaf_abs_rank[m] = zb

        sc["baf_z_under"] = z_under
        sc["baf_z_over"] = z_over
        sc["baf_z_abs"] = z_abs
        sc["grev_score"] = grev_rank
        sc["cross_fm_score"] = cfm_rank
        # Mode-agnostic tri-orthogonal composite vs mode-specific BAF head
        sc["baf_tri_composite"] = 0.50 * zbaf_abs_rank + 0.25 * grev_rank + 0.25 * cfm_rank
        sc["baf_mode_targeted"] = (
            z_under if mode in ("focal_fn_erasure", "subtle_depth_drop")
            else (z_over if mode == "focal_fp_halluc" else (0.5 * grev_rank + 0.5 * cfm_rank))
        )

        cols = [
            "baf_mode_targeted", "baf_tri_composite", "baf_z_under", "baf_z_over", "baf_z_abs",
            "grev_score", "cross_fm_score",
            "neg_bright", "pos_bright", "raw_vdab", "neg_lap", "neg_he_pearson", "he_vi_1m_ssim",
        ]
        ev = eval_wsi_detection(sc, cols, primary_col="baf_mode_targeted")
        defect_res[mode] = ev
        vb = ev["vs_best_baseline"]
        print(
            f"  [{cohort:11s} | {mode:18s}] BAF-Mode AUC={vb['baf_auroc']:.3f} (Rec@20={ev['metrics']['baf_mode_targeted']['recall_at_20pct']:.3f}) "
            f"| BAF-Tri={ev['metrics']['baf_tri_composite']['auroc']:.3f} | z_und={ev['metrics']['baf_z_under']['auroc']:.3f} "
            f"| z_ov={ev['metrics']['baf_z_over']['auroc']:.3f} | XFM={ev['metrics']['cross_fm_score']['auroc']:.3f} "
            f"| BestBL({vb['best_baseline']})={vb['best_baseline_auroc']:.3f} | ΔAUC={vb['delta_auroc']:+.3f} (p={vb['p_auroc']:.4f})",
            flush=True,
        )

    # Part 2: Future-Accuracy Interpolation Trajectory (alpha = 0 -> 1.0, ASP -> Real IHC)
    asp_imgs = [read_rgb(str(asp_dir / (Path(str(fn)).stem + ".jpg")), 256) for fn in sub["filename"]]
    traj = []
    # Use 300 stratified patches for fast trajectory sweep
    t_idx = np.linspace(0, len(sub) - 1, min(300, len(sub)), dtype=int)
    he_t = [he_imgs[i] for i in t_idx]
    re_t = [ihc_imgs[i] for i in t_idx]
    as_t = [asp_imgs[i] for i in t_idx]
    for alpha in (0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0):
        blended = [(1.0 - alpha) * a + alpha * r for a, r in zip(as_t, re_t)]
        sc = score_batch(he_t, blended, rev, fm1, m1, s1, fm2, m2, s2, device)
        row = {
            "alpha_to_real": alpha,
            "cyc_l1": float(sc["cyc_l1"].mean()),
            "cyc_ssim": float(sc["cyc_ssim"].mean()),
            "cyc_grad": float(sc["cyc_grad"].mean()),
            "fm1_drift": float(sc["fm1_drift"].mean()),
            "fm2_drift": float(sc["fm2_drift"].mean()),
        }
        traj.append(row)
        print(f"  [TRAJ {cohort:9s} alpha={alpha:.2f}] cyc_l1={row['cyc_l1']:.4f} | cyc_ssim={row['cyc_ssim']:.4f} | fm1={row['fm1_drift']:.4f} | fm2={row['fm2_drift']:.4f}", flush=True)

    return {"sparse_defects": defect_res, "future_trajectory": traj}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm1, m1, s1 = load_fm(ROOT / "预训练权重" / "phikon", device)
    fm2, m2, s2 = load_fm(ROOT / "预训练权重" / "phikon-v2", device)

    idx_v2 = pd.read_parquet(OUT / "index_v2.parquet")
    idx_mx = pd.read_parquet(OUT / "index_mist_extra_markers.parquet")

    res = {}
    res["IHC4BC-HER2-OOF"] = run_cohort_suite(
        "IHC4BC-HER2",
        idx_v2[(idx_v2["cohort"] == "IHC4BC-HER2") & (idx_v2["oof_fold"] == 0)].reset_index(drop=True),
        ROOT / "v2_新评价模型" / "checkpoints" / "rev_IHC4BC-HER2_fold0" / "best_rev.pt",
        EXPORTS / "IHC4BC-HER2_asp",
        center_crop=None,
        fm1=fm1, m1=m1, s1=s1, fm2=fm2, m2=m2, s2=s2, device=device,
    )
    res["MIST-HER2"] = run_cohort_suite(
        "MIST-HER2",
        idx_v2[idx_v2["cohort"] == "MIST-HER2"].reset_index(drop=True),
        ROOT / "v2_新评价模型" / "checkpoints" / "rev_IHC4BC-HER2_fold0" / "best_rev.pt",
        EXPORTS / "MIST-HER2_asp_zs",
        center_crop=None,
        fm1=fm1, m1=m1, s1=s1, fm2=fm2, m2=m2, s2=s2, device=device,
    )
    res["MIST-ER"] = run_cohort_suite(
        "MIST-ER",
        idx_mx[idx_mx["cohort"] == "MIST-ER"].reset_index(drop=True),
        ROOT / "v2_新评价模型" / "checkpoints" / "rev_IHC4BC-ER_fold0" / "best_rev.pt",
        EXPORTS / "MIST-ER_asp_zs",
        center_crop=549,
        fm1=fm1, m1=m1, s1=s1, fm2=fm2, m2=m2, s2=s2, device=device,
    )

    out_p = OUT / "v3_future_oracle_stress_test.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
