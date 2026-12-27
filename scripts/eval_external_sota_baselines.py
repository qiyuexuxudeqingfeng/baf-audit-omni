"""100% Offline Local RTX 4060 Ti Benchmark of Open-Source External SOTA Virtual Stainers:
  1. PSPStain-BCI  (MICCAI 2024, official pretrained BCI_net_G.pth, resnet_6blocks + spectral norm, native 512px)
  2. PSPStain-MIST (MICCAI 2024, official pretrained MIST_net_G.pth, resnet_6blocks + spectral norm, native 512px)
  3. PyramidPix2Pix-BCI (CVPRW 2022, official pretrained latest_net_G.pth, attention_unet_32, paper test mode train_bs1 at 256px)

Evaluates ALL THREE external SOTA checkpoints on the EXACT matched splits:
  - IHC4BC-HER2 (n=2,526, ALL 52 WSIs, exact matched filenames with v4_rebuttal Part A!)
  - Official BCI-HER2 test (n=977, 0/1+/2+/3+ clinical grades, BOTH 5-fold Stratified CV AND K=25 morphological cluster GroupKFold!)
  - External MIST-HER2 (n=954, 61 WSIs, FOV-matched 549px->256/512)

Metrics:
  - All 3 frozen Pathology Foundation Models (Phikon-v1, Phikon-v2, Midnight-12k)
  - Raw vIHC->real probe transfer vs CORAL vs Procrustes vs Ridge (alpha=100)
  - Pixel-space Stain Normalization control (Reinhard LAB & Macenko OD) before frozen Real-IHC probing
  - Sharpness (Laplacian var), SSIM, DAB MAE, Pearson r, within-slide Spearman rho
  - 100% Training-Free BAF-Omni-ZeroTrain + Cross-FM auditability (non-circular, paired ground truth!)
  - Saves reusable .npz embedding caches + JSON (`outputs/external_sota_gan_benchmark.json`) + visual samples (`outputs/external_sota_her2_samples.png`)
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import (  # noqa: E402
    FM_SPECS,
    encode_tensor,
    eval_bci_boot,
    ihc4bc_manifold_remediation,
    load_fm,
)
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import l2_norm  # noqa: E402
from v2_新评价模型.scripts.v4_rebuttal_pixel_norm_and_alignment import (  # noqa: E402
    apply_macenko_dataset,
    apply_reinhard_dataset,
    fit_macenko_basis,
    fit_reinhard_stats,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
WROOT = ROOT / "预训练权重" / "external_sota"
IDX_V2 = OUT / "index_v2.parquet"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"


def read_rgb(p: Path, crop: int | None = None, size: int = 256) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if crop is not None:
        h, w = im.shape[:2]
        c = min(crop, h, w)
        im = im[(h - c) // 2:(h + c) // 2, (w - c) // 2:(w + c) // 2]
    if im.shape[0] != size or im.shape[1] != size:
        interp = cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_CUBIC
        im = cv2.resize(im, (size, size), interpolation=interp)
    return im


def load_pspstain(ckpt_path: Path, device: torch.device):
    repo = str(ROOT / "v2_新评价模型" / "external_repos" / "PSPStain")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    for k in list(sys.modules):
        if k == "models" or k.startswith("models."):
            del sys.modules[k]
    from models import networks as pnet
    opt = types.SimpleNamespace(weight_norm="spectral", no_antialias=False, no_antialias_up=False)
    m = pnet.define_G(3, 3, 64, "resnet_6blocks", norm="instance", use_dropout=False, gpu_ids=[], opt=opt).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True)
    m.eval()
    sys.path.remove(repo)
    return m


def load_pyramidpix2pix(ckpt_path: Path, device: torch.device):
    repo = str(ROOT / "v2_新评价模型" / "external_repos" / "BCI" / "PyramidPix2pix")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    for k in list(sys.modules):
        if k == "models" or k.startswith("models."):
            del sys.modules[k]
    from models import networks as bnet
    m = bnet.define_G(3, 3, 64, "attention_unet_32", norm="batch", use_dropout=True, gpu_ids=[]).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True)
    # Paper test protocol (BCI/PyramidPix2pix/test.py): BN batch stats with bs=1 reproduces exact 21.16 dB!
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    sys.path.remove(repo)
    return m


@torch.no_grad()
def run_generator(model, paths: list[Path], crop: int | None, run_sz: int, bs: int, device: torch.device) -> torch.Tensor:
    """Returns float32 CPU tensor (N, 3, 256, 256) in [0, 1]."""
    out_chunks = []
    n = len(paths)
    for i0 in range(0, n, bs):
        batch_paths = paths[i0:min(n, i0 + bs)]
        imgs = [read_rgb(p, crop=crop, size=run_sz) for p in batch_paths]
        x = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0 for im in imgs], 0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = model(x).float().clamp(-1.0, 1.0)
        y = (y + 1.0) * 0.5
        if run_sz != 256:
            y = F.interpolate(y, size=(256, 256), mode="area")
        out_chunks.append(y.cpu())
    return torch.cat(out_chunks, 0)


def compute_image_metrics(pred_cpu: torch.Tensor, gt_cpu: torch.Tensor, wsi_ids: np.ndarray) -> dict:
    # DAB, SSIM, Laplacian sharpness
    n = pred_cpu.shape[0]
    p_dab, g_dab, ssims, laps_p, laps_g = [], [], [], [], []
    for i0 in range(0, n, 64):
        pb = pred_cpu[i0:min(n, i0 + 64)]
        gb = gt_cpu[i0:min(n, i0 + 64)]
        pdab = rgb_to_hed_torch(pb)[:, 2].mean(dim=(1, 2)).numpy()
        gdab = rgb_to_hed_torch(gb)[:, 2].mean(dim=(1, 2)).numpy()
        p_dab.extend(pdab.tolist())
        g_dab.extend(gdab.tolist())
        for j in range(pb.shape[0]):
            ssims.append(float(1.0 - gaussian_ssim_loss(pb[j:j+1], gb[j:j+1]).item()))
            pu8 = (pb[j].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            gu8 = (gb[j].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            laps_p.append(float(cv2.Laplacian(cv2.cvtColor(pu8, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()))
            laps_g.append(float(cv2.Laplacian(cv2.cvtColor(gu8, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()))
    p_dab = np.asarray(p_dab, np.float32)
    g_dab = np.asarray(g_dab, np.float32)
    err_dab = np.abs(p_dab - g_dab)
    pr = float(pearsonr(p_dab, g_dab)[0]) if np.std(p_dab) > 1e-8 and np.std(g_dab) > 1e-8 else 0.0
    sr = float(spearmanr(p_dab, g_dab)[0]) if np.std(p_dab) > 1e-8 and np.std(g_dab) > 1e-8 else 0.0
    # within-slide Spearman
    w_rhos = []
    for w in np.unique(wsi_ids):
        m = wsi_ids == w
        if m.sum() >= 5 and np.std(p_dab[m]) > 1e-7 and np.std(g_dab[m]) > 1e-7:
            r = spearmanr(p_dab[m], g_dab[m])[0]
            if np.isfinite(r):
                w_rhos.append(float(r))
    return {
        "n": int(n),
        "dab_mae": round(float(err_dab.mean()), 5),
        "dab_pred_mean": round(float(p_dab.mean()), 5),
        "dab_gt_mean": round(float(g_dab.mean()), 5),
        "dab_pearson_r": round(pr, 4),
        "dab_spearman_rho": round(sr, 4),
        "dab_within_slide_rho": round(float(np.mean(w_rhos)), 4) if w_rhos else 0.0,
        "ssim": round(float(np.mean(ssims)), 4),
        "lap_pred": round(float(np.mean(laps_p)), 1),
        "lap_gt": round(float(np.mean(laps_g)), 1),
        "lap_ratio_pct": round(100.0 * float(np.mean(laps_p)) / max(1e-6, float(np.mean(laps_g))), 1),
        "_p_dab": p_dab,
        "_g_dab": g_dab,
    }


def compute_baf_omni_zerotrain(he_cpu: torch.Tensor, pred_cpu: torch.Tensor, he_v2: np.ndarray, vi_v2: np.ndarray,
                               he_mid: np.ndarray, vi_mid: np.ndarray, err_v1: np.ndarray, wsi_ids: np.ndarray) -> dict:
    """100% Training-Free BAF-Omni-ZeroTrain audit on strictly non-circular Phikon-v1 paired error."""
    n = pred_cpu.shape[0]
    he_d2 = 1.0 - (he_v2 * vi_v2).sum(1)
    he_dm = 1.0 - (he_mid * vi_mid).sum(1)
    # Unsupervised OD-SVD chromogen variance & multi-texture (edge + SSIM + saturation)
    edge_diffs, sat_p, luma_p = [], [], []
    for i in range(n):
        h_g = he_cpu[i].mean(0).numpy()
        p_g = pred_cpu[i].mean(0).numpy()
        gx_h = cv2.Sobel(h_g, cv2.CV_32F, 1, 0, ksize=3)
        gy_h = cv2.Sobel(h_g, cv2.CV_32F, 0, 1, ksize=3)
        gx_p = cv2.Sobel(p_g, cv2.CV_32F, 1, 0, ksize=3)
        gy_p = cv2.Sobel(p_g, cv2.CV_32F, 0, 1, ksize=3)
        eh = np.hypot(gx_h, gy_h)
        ep = np.hypot(gx_p, gy_p)
        edge_diffs.append(float(np.mean(np.abs(eh - ep))))
        pu8 = (pred_cpu[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        hsv = cv2.cvtColor(pu8, cv2.COLOR_RGB2HSV)
        sat_p.append(float(hsv[:, :, 1].mean()) / 255.0)
        luma_p.append(float(p_g.mean()))
    edge_diffs = np.asarray(edge_diffs, np.float32)
    sat_p = np.asarray(sat_p, np.float32)
    luma_p = np.asarray(luma_p, np.float32)

    def wz(arr):
        out = np.zeros_like(arr, dtype=np.float32)
        for w in np.unique(wsi_ids):
            m = wsi_ids == w
            s = arr[m].std()
            out[m] = (arr[m] - arr[m].mean()) / (s + 1e-6)
        return out

    # Fixed non-circular ZeroTrain composite (no target labels, no training!)
    s_v2 = wz(he_d2)
    s_mid = wz(he_dm)
    s_edge = wz(edge_diffs)
    s_sat = wz(sat_p)
    score_zt = 0.35 * s_v2 + 0.35 * s_mid + 0.20 * s_edge + 0.10 * s_sat
    m_zt = eval_head_b_metrics(err_v1, score_zt, wsi_ids)
    m_v2 = eval_head_b_metrics(err_v1, he_d2, wsi_ids)
    m_mid = eval_head_b_metrics(err_v1, he_dm, wsi_ids)
    m_br = eval_head_b_metrics(err_v1, -luma_p, wsi_ids)
    return {
        "baf_omni_zerotrain_w_rho": round(float(m_zt["within_wsi_spearman_mean"]), 4),
        "baf_omni_zerotrain_drop20": round(float(m_zt["rel_error_reduction_20pct_review"]), 4),
        "cross_fm_phikonv2_w_rho": round(float(m_v2["within_wsi_spearman_mean"]), 4),
        "cross_fm_midnight_w_rho": round(float(m_mid["within_wsi_spearman_mean"]), 4),
        "brightness_baseline_w_rho": round(float(m_br["within_wsi_spearman_mean"]), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(IDX_V2)

    # 1. Exact matched IHC4BC-HER2 (n=2,526, 52 WSIs)
    z_ihc_ref = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    ihc_fns = [str(f) for f in z_ihc_ref["filename"]]
    ihc_folds = z_ihc_ref["oof_fold"].astype(int)
    ihc_y = z_ihc_ref["label"].astype(int)
    ihc_pat = z_ihc_ref["patient_id"].astype(str)
    ihc_wsi = z_ihc_ref["wsi_id"].astype(str)
    idx_h = idx[idx["cohort"] == "IHC4BC-HER2"].set_index("filename")
    ihc_he_paths = [Path(str(idx_h.loc[fn, "he_abs_path"])) for fn in ihc_fns]
    ihc_gt_paths = [Path(str(idx_h.loc[fn, "ihc_abs_path"])) for fn in ihc_fns]
    ihc_he_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in ihc_he_paths], 0)
    ihc_gt_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in ihc_gt_paths], 0)
    ihc_real_u8 = [(ihc_gt_cpu[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(ihc_fns))]

    # 2. Official BCI-HER2 test (n=977)
    z_bci_ref = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    bci_fns = [str(f) for f in z_bci_ref["filename"]]
    bci_y = z_bci_ref["score_int"].astype(int)
    bci_he_paths, bci_gt_paths = [], []
    for fn in bci_fns:
        p_he = BCI_DIR / "HE" / "test" / fn
        if not p_he.exists():
            p_he = next((BCI_DIR / "HE").rglob(fn))
        p_gt = Path(str(p_he).replace("\\HE\\", "\\IHC\\"))
        bci_he_paths.append(p_he)
        bci_gt_paths.append(p_gt)
    bci_he_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in bci_he_paths], 0)
    bci_gt_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in bci_gt_paths], 0)
    bci_real_u8 = [(bci_gt_cpu[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(bci_fns))]
    # Precompute K=25 morphological slide-proxy clusters on BCI H&E (exact match with v4_rebuttal Part C!)
    bci_cl_ids = KMeans(n_clusters=25, random_state=42, n_init=10).fit_predict(l2_norm(z_bci_ref["phikonv2_he"].astype(np.float32)))
    bci_rmu, bci_rsd = fit_reinhard_stats(bci_real_u8[::2])
    bci_mM, bci_mp99 = fit_macenko_basis(bci_real_u8[::2])

    # 3. External MIST-HER2 (n=954, 61 WSIs, exact matched filenames with nucdab_v4!)
    z_mist_ref = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    mist_fns = [str(f) for f in z_mist_ref["filename"]]
    mist_wsi = z_mist_ref["wsi_id"].astype(str)
    idx_m = idx[idx["cohort"] == "MIST-HER2"].set_index("filename")
    mist_he_paths = [Path(str(idx_m.loc[fn, "he_abs_path"])) for fn in mist_fns]
    mist_gt_paths = [Path(str(idx_m.loc[fn, "ihc_abs_path"])) for fn in mist_fns]
    mist_he_cpu = torch.stack([torch.from_numpy(read_rgb(p, 549, 256)).permute(2, 0, 1).float() / 255.0 for p in mist_he_paths], 0)
    mist_gt_cpu = torch.stack([torch.from_numpy(read_rgb(p, 549, 256)).permute(2, 0, 1).float() / 255.0 for p in mist_gt_paths], 0)

    gen_specs = [
        ("pspstain_bci", "PSPStain-BCI (MICCAI'24)", lambda: load_pspstain(WROOT / "PSPStain/extracted/PSPStain/BCI_net_G.pth", device), 512, 8),
        ("pspstain_mist", "PSPStain-MIST (MICCAI'24)", lambda: load_pspstain(WROOT / "PSPStain/extracted/PSPStain/MIST_net_G.pth", device), 512, 8),
        ("pyramidpix2pix_bci", "PyramidPix2Pix-BCI (CVPRW'22)", lambda: load_pyramidpix2pix(WROOT / "PyramidPix2Pix/extracted/trained_on_BCI/latest_net_G.pth", device), 256, 1),
    ]

    # Step 1: Run all 3 generators on IHC4BC-HER2, BCI-HER2, MIST-HER2
    preds = {"ihc4bc": {}, "bci": {}, "mist": {}}
    img_metrics = {"ihc4bc": {}, "bci": {}, "mist": {}}
    for gkey, gtitle, loader_fn, run_sz, bs in gen_specs:
        print(f"\n=== Running {gtitle} (run_sz={run_sz}, bs={bs}) ===", flush=True)
        model = loader_fn()
        for cname, paths, crop, gt_cpu, wids in [
            ("ihc4bc", ihc_he_paths, None, ihc_gt_cpu, ihc_wsi),
            ("bci", bci_he_paths, None, bci_gt_cpu, np.array(["bci"] * len(bci_fns))),
            ("mist", mist_he_paths, 549, mist_gt_cpu, mist_wsi),
        ]:
            tg = time.time()
            pred = run_generator(model, paths, crop, run_sz, bs, device)
            preds[cname][gkey] = pred
            m = compute_image_metrics(pred, gt_cpu, wids)
            m_clean = {k: v for k, v in m.items() if not k.startswith("_")}
            img_metrics[cname][gkey] = m_clean
            print(
                f"  [{cname:6s}] {gkey:18s}: {time.time()-tg:.1f}s | SSIM={m_clean['ssim']:.4f} | "
                f"DAB_MAE={m_clean['dab_mae']:.4f} | r={m_clean['dab_pearson_r']:.3f} | "
                f"w_rho={m_clean['dab_within_slide_rho']:.3f} | Lap={m_clean['lap_pred']:.0f} ({m_clean['lap_ratio_pct']:.0f}%)",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()

    # Save visual sample grid (4 IHC4BC + 4 BCI tiles)
    vis_rows = []
    idx_vis_ihc = [25, 420, 1180, 2150]
    idx_vis_bci = [0, 1, 2, 10]
    for cname, idxs, he_t, gt_t in [("IHC4BC", idx_vis_ihc, ihc_he_cpu, ihc_gt_cpu), ("BCI", idx_vis_bci, bci_he_cpu, bci_gt_cpu)]:
        row_list = [he_t[idxs], gt_t[idxs]] + [preds[cname.lower()][gk][idxs] for gk, _, _, _, _ in gen_specs]
        vis_rows.append(row_list)
    grid = Image.new("RGB", (256 * 5, 256 * 8), (255, 255, 255))
    r_idx = 0
    for block in vis_rows:
        for sample_i in range(4):
            for col_i, tens in enumerate(block):
                im = (tens[sample_i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                grid.paste(Image.fromarray(im), (col_i * 256, r_idx * 256))
            r_idx += 1
    grid.save(OUT / "external_sota_her2_samples.png")

    # Precompute pixel stain-normalized tensors for all 3 external SOTA gens on IHC4BC & BCI
    print("\n=== Precomputing Pixel Stain-Norm Tensors (Reinhard LAB & Macenko OD) ===", flush=True)
    ihc_pix_t = {}
    bci_pix_t = {}
    for gkey, _, _, _, _ in gen_specs:
        gu8 = [(preds["ihc4bc"][gkey][i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(ihc_fns))]
        t_rein = torch.zeros_like(ihc_gt_cpu)
        t_mac = torch.zeros_like(ihc_gt_cpu)
        for f in (0, 1):
            tr_idx = np.where(ihc_folds != f)[0]
            te_idx = np.where(ihc_folds == f)[0]
            ref_tr = [ihc_real_u8[i] for i in tr_idx[::3]]
            rmu, rsd = fit_reinhard_stats(ref_tr)
            mM, mp99 = fit_macenko_basis(ref_tr)
            t_rein[te_idx] = apply_reinhard_dataset([gu8[i] for i in te_idx], rmu, rsd)
            t_mac[te_idx] = apply_macenko_dataset([gu8[i] for i in te_idx], mM, mp99)
        ihc_pix_t[gkey] = {"reinhard": t_rein, "macenko": t_mac}

        bu8 = [(preds["bci"][gkey][i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(bci_fns))]
        bci_pix_t[gkey] = {
            "reinhard": apply_reinhard_dataset(bu8, bci_rmu, bci_rsd),
            "macenko": apply_macenko_dataset(bu8, bci_mM, bci_mp99),
        }

    # Step 2: Encode with ALL 3 frozen FMs & evaluate manifold alignment + pixel norm + cluster CV + auditability!
    ihc_3fm = {}
    bci_3fm = {}
    bci_cluster_3fm = {}
    mist_3fm = {}
    pix_norm_ihc = {}
    pix_norm_bci = {}
    emb_store = {"ihc4bc": {}, "mist": {}}

    gkf = GroupKFold(n_splits=5)

    for fm_tag, fm_dir, is_mid in FM_SPECS:
        print(f"\n=== Encoding & Evaluating under {fm_tag} ===", flush=True)
        fm, mu, sd = load_fm(fm_dir, is_mid, device)
        ihc_3fm[fm_tag] = {}
        bci_3fm[fm_tag] = {}
        bci_cluster_3fm[fm_tag] = {}
        mist_3fm[fm_tag] = {}
        pix_norm_ihc[fm_tag] = {}
        pix_norm_bci[fm_tag] = {}
        emb_store["ihc4bc"][fm_tag] = {}
        emb_store["mist"][fm_tag] = {}

        z_ihc = np.load(CACHE / f"embeddings_IHC4BC-HER2_nucdab_v4_{fm_tag}.npz", allow_pickle=True)
        ihc_re = z_ihc["real_emb"].astype(np.float32)
        ihc_he = z_ihc["he_emb"].astype(np.float32)
        bci_re = l2_norm(z_bci_ref[f"{fm_tag}_real"].astype(np.float32))
        z_mist = np.load(CACHE / f"embeddings_MIST-HER2_nucdab_v4_{fm_tag}.npz", allow_pickle=True)
        mist_re = z_mist["real_emb"].astype(np.float32)
        mist_he = z_mist["he_emb"].astype(np.float32)

        for gkey, _, _, _, _ in gen_specs:
            # --- IHC4BC-HER2 ---
            vi_ihc = encode_tensor(fm, preds["ihc4bc"][gkey], mu, sd, device, bs=32, is_mid=is_mid)
            emb_store["ihc4bc"][fm_tag][gkey] = vi_ihc
            np.savez_compressed(
                CACHE / f"embeddings_IHC4BC-HER2_{gkey}_{fm_tag}.npz",
                vihc_emb=vi_ihc, real_emb=ihc_re, he_emb=ihc_he,
                filename=np.asarray(ihc_fns), wsi_id=ihc_wsi, patient_id=ihc_pat, oof_fold=ihc_folds, label=ihc_y,
            )
            rec = ihc4bc_manifold_remediation(vi_ihc, ihc_re, ihc_he, ihc_folds, ihc_y, ihc_pat)
            ihc_3fm[fm_tag][gkey] = rec

            # Pixel norm IHC4BC
            pout = {"raw_v2r_auroc": round(rec["unaligned"]["auroc"], 4), "feat_procrustes_auroc": round(rec["procrustes"]["auroc"], 4)}
            for nnm in ("reinhard", "macenko"):
                en = encode_tensor(fm, ihc_pix_t[gkey][nnm], mu, sd, device, bs=32, is_mid=is_mid)
                pn = np.zeros(len(ihc_y), np.float32)
                for f in (0, 1):
                    tr, te = ihc_folds != f, ihc_folds == f
                    sr = StandardScaler().fit(ihc_re[tr])
                    cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(ihc_re[tr]), ihc_y[tr])
                    pn[te] = cr.predict_proba(sr.transform(en[te]))[:, 1]
                sl = pd.DataFrame({"p": ihc_pat, "y": ihc_y, "pn": pn}).groupby("p").mean()
                pout[f"pixel_{nnm}_v2r_auroc"] = round(float(roc_auc_score(sl["y"].to_numpy().astype(int), sl["pn"])), 4)
            pix_norm_ihc[fm_tag][gkey] = pout

            # --- BCI-HER2 (Standard 5-fold + K=25 Cluster GroupKFold + Pixel norm) ---
            vi_bci = encode_tensor(fm, preds["bci"][gkey], mu, sd, device, bs=32, is_mid=is_mid)
            np.savez_compressed(
                CACHE / f"embeddings_BCI-test_{gkey}_{fm_tag}.npz",
                vihc_emb=vi_bci, real_emb=bci_re, filename=np.asarray(bci_fns), score_int=bci_y,
            )
            brec = eval_bci_boot(bci_re, vi_bci, bci_y, n_boot=2000)
            bci_3fm[fm_tag][gkey] = brec

            # K=25 Cluster GroupKFold
            p_own_c = np.zeros(len(bci_y), int)
            p_v2r_c = np.zeros(len(bci_y), int)
            for tr, te in gkf.split(bci_re, bci_y, groups=bci_cl_ids):
                sr = StandardScaler().fit(bci_re[tr])
                cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(bci_re[tr]), bci_y[tr])
                p_v2r_c[te] = cr.predict(sr.transform(vi_bci[te]))
                sg = StandardScaler().fit(vi_bci[tr])
                cg = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sg.transform(vi_bci[tr]), bci_y[tr])
                p_own_c[te] = cg.predict(sg.transform(vi_bci[te]))
            bci_cluster_3fm[fm_tag][gkey] = {
                "cluster_cv_own_qwk": round(float(cohen_kappa_score(bci_y, p_own_c, weights="quadratic")), 4),
                "cluster_cv_v2r_qwk": round(float(cohen_kappa_score(bci_y, p_v2r_c, weights="quadratic")), 4),
            }

            # Pixel norm BCI
            bpout = {"raw_own_qwk": brec["vihc_own"]["qwk_ordinal"], "raw_v2r_qwk": brec["vihc_through_real"]["qwk_ordinal"]}
            for nnm in ("reinhard", "macenko"):
                en = encode_tensor(fm, bci_pix_t[gkey][nnm], mu, sd, device, bs=32, is_mid=is_mid)
                nb = eval_bci_boot(bci_re, en, bci_y, n_boot=1000)
                bpout[f"pixel_{nnm}_v2r_qwk"] = nb["vihc_through_real"]["qwk_ordinal"]
            pix_norm_bci[fm_tag][gkey] = bpout

            # --- MIST-HER2 ---
            vi_mist = encode_tensor(fm, preds["mist"][gkey], mu, sd, device, bs=32, is_mid=is_mid)
            emb_store["mist"][fm_tag][gkey] = vi_mist
            np.savez_compressed(
                CACHE / f"embeddings_MIST-HER2_{gkey}_{fm_tag}.npz",
                vihc_emb=vi_mist, real_emb=mist_re, he_emb=mist_he, filename=np.asarray(mist_fns), wsi_id=mist_wsi,
            )
            mist_3fm[fm_tag][gkey] = {
                "cos_vihc_real": round(float((vi_mist * mist_re).sum(1).mean()), 4),
                "cos_he_vihc": round(float((vi_mist * mist_he).sum(1).mean()), 4),
            }

            print(
                f"  [{fm_tag:8s}] {gkey:18s} | IHC4BC own={rec['vihc_own']['auroc']:.3f} v->r={rec['unaligned']['auroc']:.3f} "
                f"(Rein={pout['pixel_reinhard_v2r_auroc']:.3f}, Mac={pout['pixel_macenko_v2r_auroc']:.3f}, Proc={rec['procrustes']['auroc']:.3f}) | "
                f"BCI own={brec['vihc_own']['qwk_ordinal']:.3f} v->r={brec['vihc_through_real']['qwk_ordinal']:.3f} "
                f"(ClCV={bci_cluster_3fm[fm_tag][gkey]['cluster_cv_own_qwk']:.3f}->{bci_cluster_3fm[fm_tag][gkey]['cluster_cv_v2r_qwk']:.3f}, "
                f"Rein={bpout['pixel_reinhard_v2r_qwk']:.3f}, Mac={bpout['pixel_macenko_v2r_qwk']:.3f}) | "
                f"MIST cos={mist_3fm[fm_tag][gkey]['cos_vihc_real']:.3f}",
                flush=True,
            )
        del fm
        torch.cuda.empty_cache()

    # Step 3: Non-circular BAF-Omni-ZeroTrain auditability across ALL 3 external SOTA generators!
    print("\n=== BAF-Omni-ZeroTrain Auditability on External SOTA Generators (Target: Phikon-v1 Error) ===", flush=True)
    audit_res = {"ihc4bc": {}, "mist": {}}
    z_ihc_v1 = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv1.npz", allow_pickle=True)
    z_ihc_v2 = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    z_ihc_md = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_midnight.npz", allow_pickle=True)
    z_mst_v1 = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv1.npz", allow_pickle=True)
    z_mst_v2 = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    z_mst_md = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_midnight.npz", allow_pickle=True)

    for gkey, _, _, _, _ in gen_specs:
        err_ihc = 1.0 - (emb_store["ihc4bc"]["phikonv1"][gkey] * z_ihc_v1["real_emb"].astype(np.float32)).sum(1)
        ai = compute_baf_omni_zerotrain(
            ihc_he_cpu, preds["ihc4bc"][gkey],
            z_ihc_v2["he_emb"].astype(np.float32), emb_store["ihc4bc"]["phikonv2"][gkey],
            z_ihc_md["he_emb"].astype(np.float32), emb_store["ihc4bc"]["midnight"][gkey],
            err_ihc, ihc_wsi,
        )
        audit_res["ihc4bc"][gkey] = ai

        err_mst = 1.0 - (emb_store["mist"]["phikonv1"][gkey] * z_mst_v1["real_emb"].astype(np.float32)).sum(1)
        am = compute_baf_omni_zerotrain(
            mist_he_cpu, preds["mist"][gkey],
            z_mst_v2["he_emb"].astype(np.float32), emb_store["mist"]["phikonv2"][gkey],
            z_mst_md["he_emb"].astype(np.float32), emb_store["mist"]["midnight"][gkey],
            err_mst, mist_wsi,
        )
        audit_res["mist"][gkey] = am
        print(
            f"  [AUDIT] {gkey:18s} | IHC4BC BAF-ZeroTrain={ai['baf_omni_zerotrain_w_rho']:+.3f} (Drop20={ai['baf_omni_zerotrain_drop20']:+.3f}, Br={ai['brightness_baseline_w_rho']:+.3f}) | "
            f"MIST BAF-ZeroTrain={am['baf_omni_zerotrain_w_rho']:+.3f} (Drop20={am['baf_omni_zerotrain_drop20']:+.3f}, Br={am['brightness_baseline_w_rho']:+.3f})",
            flush=True,
        )

    report = {
        "image_metrics": img_metrics,
        "ihc4bc_matched_2526_3fm": ihc_3fm,
        "bci_test_977_3fm": bci_3fm,
        "bci_cluster_cv_3fm": bci_cluster_3fm,
        "mist_her2_954_3fm": mist_3fm,
        "pixel_stain_norm_ihc4bc": pix_norm_ihc,
        "pixel_stain_norm_bci": pix_norm_bci,
        "baf_omni_zerotrain_audit": audit_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "external_sota_gan_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE EXTERNAL SOTA BENCHMARK in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
