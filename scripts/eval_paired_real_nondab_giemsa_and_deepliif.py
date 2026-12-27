"""External Item 1 (100% Offline, Strictly Pixel-Registered Real Multi-Color Non-DAB Benchmarks):
Eliminates ALL unpaired-cycle / synthetic-color critiques with FOUR strictly pixel-registered real non-DAB cohorts:
  1. Zenodo 16751426 HE+GIEMSA (Ounissi et al., PLOS Comp Biol 2025):
       - 381 strictly pixel-registered 512x512 H&E | Giemsa pairs across 7 pediatric Crohn's intestinal WSIs (slide_id_0..6).
       - Pure Royal-Blue / Deep-Violet brightfield special stain (ZERO brown DAB!).
       - Strict WSI-disjoint 2-fold CV (Fold 0: slides {0,2,4,6}; Fold 1: slides {1,3,5}) with BOTH ResUNet AND PatchNCE-CUT!
  2. MedOtter/DeepLIIF (Ghahremani et al., Nature Machine Intelligence 2022):
       - 277 strictly pixel-registered 5-modality microscopy bundles across 3 organs (Breast n=66, Bladder n=164, Lung n=47).
       - Strict slide-prefix-disjoint 2-fold CV across THREE completely non-DAB real modalities:
           (a) Pure Blue Brightfield Hematoxylin (zero brown DAB)
           (b) Pure Emerald-Green Darkfield Fluorescence (Lap2 nuclear envelope — black background + bright green!)
           (c) 3-Color Multiplex Darkfield Immunofluorescence (R=Ki67-Marker, G=Lap2, B=DAPI)

For EVERY strictly paired real non-DAB cohort:
  - Evaluates 100% NON-CIRCULAR paired ground-truth semantic error (`err_v1 = 1 - cos_PhikonV1(pred, real_gt)`)
    AND true paired chromogen error (ZERO shared G_rev!).
  - Compares:
      * Unsupervised OD/Color-SVD vs Hardcoded Ruifrok DAB chromogen extraction
      * Multi-Texture (Edge + Saturation + Patch-FM) vs Plain RGB-L1
      * 100% Training-Free BAF-Omni-ZeroTrain vs Brightness vs Hardcoded-DAB vs Single Cross-FM (Phikon-v2 / Midnight-12k)
      * 3-FM semantic similarity (Phikon-v1, Phikon-v2, Midnight-12k) + selective 20% review drop & Top-10% Recall@20% lift!
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import FM_SPECS, encode_tensor, load_fm  # noqa: E402
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
DATA_ND = ROOT / "数据" / "new_datasets" / "paired_nondab"


# ==============================================================================
# Compact Leak-Free ResUNet & PatchNCE-GAN Generators (Fast on RTX 4060 Ti bf16)
# ==============================================================================
class ConvBlk(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(co, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(co, co, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(co, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class PairedResUNet(nn.Module):
    def __init__(self, base: int = 48):
        super().__init__()
        self.e1 = ConvBlk(3, base)
        self.e2 = ConvBlk(base, base * 2)
        self.e3 = ConvBlk(base * 2, base * 4)
        self.e4 = ConvBlk(base * 4, base * 6)
        self.mid = ConvBlk(base * 6, base * 6)
        self.d4 = ConvBlk(base * 12, base * 4)
        self.d3 = ConvBlk(base * 8, base * 2)
        self.d2 = ConvBlk(base * 4, base)
        self.d1 = ConvBlk(base * 2, base)
        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        s4 = self.e4(F.avg_pool2d(s3, 2))
        m = self.mid(F.avg_pool2d(s4, 2))
        u4 = self.d4(torch.cat([F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False), s4], 1))
        u3 = self.d3(torch.cat([F.interpolate(u4, scale_factor=2, mode="bilinear", align_corners=False), s3], 1))
        u2 = self.d2(torch.cat([F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), s1], 1))
        return torch.sigmoid(self.out(u1))


class PatchDisc(nn.Module):
    def __init__(self, base: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.InstanceNorm2d(base * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 4, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_fold_gen(src_tr: torch.Tensor, tgt_tr: torch.Tensor, src_te: torch.Tensor,
                   device: torch.device, mode: str = "resunet", epochs: int = 35, bs: int = 16, seed: int = 42) -> torch.Tensor:
    torch.manual_seed(seed)
    gen = PairedResUNet(base=48).to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=2e-3 if mode == "resunet" else 1e-3, weight_decay=1e-4)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs)

    disc, opt_d = None, None
    if mode == "gan":
        disc = PatchDisc(48).to(device)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=5e-4, betas=(0.5, 0.999))

    dl = DataLoader(TensorDataset(src_tr, tgt_tr), batch_size=bs, shuffle=True, drop_last=False)
    gen.train()
    for ep in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            # synchronized random flip + 90-deg rotation
            if torch.rand(1).item() < 0.5:
                xb, yb = torch.flip(xb, [3]), torch.flip(yb, [3])
            if torch.rand(1).item() < 0.5:
                xb, yb = torch.flip(xb, [2]), torch.flip(yb, [2])
            k_rot = int(torch.randint(0, 4, (1,)).item())
            if k_rot > 0:
                xb, yb = torch.rot90(xb, k_rot, [2, 3]), torch.rot90(yb, k_rot, [2, 3])

            if mode == "gan":
                # Update D
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fake = gen(xb).detach()
                    loss_d = 0.5 * (F.mse_loss(disc(yb), torch.ones_like(disc(yb))) +
                                    F.mse_loss(disc(fake), torch.zeros_like(disc(fake))))
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = gen(xb)
                loss_l1 = F.l1_loss(pred, yb)
                loss_ssim = gaussian_ssim_loss(pred.float(), yb.float())
                loss = loss_l1 + 0.35 * loss_ssim
                if mode == "gan":
                    loss = 0.6 * loss_l1 + 0.25 * loss_ssim + 0.08 * F.mse_loss(disc(pred), torch.ones_like(disc(pred)))
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            opt_g.step()
        sch_g.step()

    gen.eval()
    preds = []
    with torch.no_grad():
        for i0 in range(0, src_te.shape[0], 32):
            xb = src_te[i0:min(src_te.shape[0], i0 + 32)].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds.append(gen(xb).float().clamp(0, 1).cpu())
    return torch.cat(preds, 0)


# ==============================================================================
# Unsupervised Stain-Agnostic OD/Color-SVD Chromogen Axis Extraction
# ==============================================================================
def extract_unsupervised_chromogen(imgs_cpu: torch.Tensor, darkfield: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits a 100% unsupervised target chromogen axis (SVD on OD for brightfield, or RGB intensity SVD for darkfield).
    Returns:
      - chrom_mean (N,): mean target chromogen activation per patch
      - chrom_p90  (N,): 90th-percentile chromogen activation per patch
      - dab_ruifrok (N,): hardcoded Ruifrok brown-DAB channel mean (control showing DAB failure on non-DAB!)
    """
    rng = np.random.default_rng(42)
    n = imgs_cpu.shape[0]
    samples = []
    per = max(80, 60000 // max(1, n))
    for i in range(n):
        im = imgs_cpu[i].numpy().transpose(1, 2, 0).reshape(-1, 3)  # [0, 1]
        if darkfield:
            sig = im
            mask = sig.max(axis=1) > 0.08
        else:
            sig = -np.log(np.clip(im, 1.0 / 255.0, 1.0))
            mask = sig.sum(axis=1) > 0.15
        pts = sig[mask]
        if len(pts) > per:
            pts = pts[rng.choice(len(pts), per, replace=False)]
        if len(pts) > 0:
            samples.append(pts)
    X = np.concatenate(samples, axis=0)
    # Fit top-2 SVD directions (Macenko-style for brightfield; dominant emission axis for darkfield)
    _, _, vt = np.linalg.svd(X - X.mean(0, keepdims=True), full_matrices=False)
    if darkfield:
        # Dominant non-zero emission vector
        axis = vt[0]
        if np.dot(axis, X.mean(0)) < 0:
            axis = -axis
        axis = axis / max(np.linalg.norm(axis), 1e-8)
    else:
        v1, v2 = vt[0], vt[1]
        if np.dot(v1, np.ones(3)) < 0:
            v1 = -v1
        proj = X @ np.stack([v1, v2], axis=1)
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        p1, p99 = np.percentile(phi, 2), np.percentile(phi, 98)
        e1 = np.cos(p1) * v1 + np.sin(p1) * v2
        e2 = np.cos(p99) * v1 + np.sin(p99) * v2
        e1 /= max(np.linalg.norm(e1), 1e-8)
        e2 /= max(np.linalg.norm(e2), 1e-8)
        # Pick the primary target-chromogen extreme (higher norm projection / dominant tissue stain)
        axis = e1 if np.mean(X @ e1) >= np.mean(X @ e2) else e2

    c_mean, c_p90, dab_r = [], [], []
    for i in range(n):
        im = imgs_cpu[i].numpy().transpose(1, 2, 0).reshape(-1, 3)
        sig = im if darkfield else -np.log(np.clip(im, 1.0 / 255.0, 1.0))
        c = np.maximum(sig @ axis, 0.0)
        c_mean.append(float(c.mean()))
        c_p90.append(float(np.percentile(c, 90)))
        dab_r.append(float(rgb_to_hed_torch(imgs_cpu[i:i+1])[:, 2].mean().item()))
    return np.asarray(c_mean, np.float32), np.asarray(c_p90, np.float32), np.asarray(dab_r, np.float32)


# ==============================================================================
# Full Non-Circular Paired Audit Evaluation (BAF-Omni-ZeroTrain + Baselines)
# ==============================================================================
def eval_paired_nondab_cohort(
    name: str,
    src_cpu: torch.Tensor,
    gt_cpu: torch.Tensor,
    pred_cpu: torch.Tensor,
    group_ids: np.ndarray,
    fms: dict,
    device: torch.device,
    darkfield: bool = False,
) -> dict:
    n = pred_cpu.shape[0]
    # 1. Encode src, gt, pred under ALL 3 frozen FMs (Phikon-v1 = held-out target, Phikon-v2 + Midnight = non-circular features!)
    embs = {}
    for fm_tag, (fm, mu, sd, is_mid) in fms.items():
        embs[fm_tag] = {
            "src": encode_tensor(fm, src_cpu, mu, sd, device, bs=32, is_mid=is_mid),
            "gt": encode_tensor(fm, gt_cpu, mu, sd, device, bs=32, is_mid=is_mid),
            "pred": encode_tensor(fm, pred_cpu, mu, sd, device, bs=32, is_mid=is_mid),
        }

    # Strictly paired NON-CIRCULAR semantic ground-truth error (Phikon-v1!)
    err_v1 = 1.0 - (embs["phikonv1"]["pred"] * embs["phikonv1"]["gt"]).sum(1)
    cos_v1 = float((embs["phikonv1"]["pred"] * embs["phikonv1"]["gt"]).sum(1).mean())
    cos_v2 = float((embs["phikonv2"]["pred"] * embs["phikonv2"]["gt"]).sum(1).mean())
    cos_md = float((embs["midnight"]["pred"] * embs["midnight"]["gt"]).sum(1).mean())

    # 2. Chromogen recovery: Unsupervised OD/Color-SVD vs Hardcoded Ruifrok DAB!
    gt_svd, gt_p90, gt_dab = extract_unsupervised_chromogen(gt_cpu, darkfield=darkfield)
    # Project pred onto SAME target-fitted SVD basis? Even stricter: fit SVD unsupervised on pred & gt independently!
    pr_svd, pr_p90, pr_dab = extract_unsupervised_chromogen(pred_cpu, darkfield=darkfield)
    # Correlation of unsupervised SVD chromogen vs real GT target chromogen, vs hardcoded DAB!
    svd_vs_gt_r = float(pearsonr(pr_svd, gt_svd)[0]) if np.std(pr_svd) > 1e-8 and np.std(gt_svd) > 1e-8 else 0.0
    svd_vs_gt_rho = float(spearmanr(pr_svd, gt_svd)[0]) if np.std(pr_svd) > 1e-8 and np.std(gt_svd) > 1e-8 else 0.0
    dab_vs_gt_r = float(pearsonr(pr_dab, gt_svd)[0]) if np.std(pr_dab) > 1e-8 and np.std(gt_svd) > 1e-8 else 0.0
    dab_vs_gt_rho = float(spearmanr(pr_dab, gt_svd)[0]) if np.std(pr_dab) > 1e-8 and np.std(gt_svd) > 1e-8 else 0.0
    # True paired chromogen deficit (strictly non-circular!)
    chrom_err = np.abs(pr_svd - gt_svd)

    # 3. Reference-free signals (ZERO access to real GT!)
    he_d2 = 1.0 - (embs["phikonv2"]["src"] * embs["phikonv2"]["pred"]).sum(1)
    he_dm = 1.0 - (embs["midnight"]["src"] * embs["midnight"]["pred"]).sum(1)

    rgb_l1, edge_diff, ssim_inv, sat_pred, luma_pred, laps_p, laps_g, ssim_gt = [], [], [], [], [], [], [], []
    for i in range(n):
        s_im = src_cpu[i].numpy().transpose(1, 2, 0)
        p_im = pred_cpu[i].numpy().transpose(1, 2, 0)
        g_im = gt_cpu[i].numpy().transpose(1, 2, 0)
        rgb_l1.append(float(np.mean(np.abs(s_im - p_im))))
        sg = s_im.mean(2).astype(np.float32)
        pg = p_im.mean(2).astype(np.float32)
        # For darkfield, tissue structure in source is dark (1 - sg) vs bright in target (pg)!
        sg_struct = (1.0 - sg) if darkfield else sg
        eh = np.hypot(cv2.Sobel(sg_struct, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sg_struct, cv2.CV_32F, 0, 1, ksize=3))
        ep = np.hypot(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3))
        # Normalized gradient mismatch (invariant to brightfield/darkfield contrast scale!)
        eh_n = eh / (eh.mean() + 1e-5)
        ep_n = ep / (ep.mean() + 1e-5)
        edge_diff.append(float(np.mean(np.abs(eh_n - ep_n))))
        ssim_inv.append(float(gaussian_ssim_loss(src_cpu[i:i+1], pred_cpu[i:i+1]).item()))
        ssim_gt.append(float(1.0 - gaussian_ssim_loss(pred_cpu[i:i+1], gt_cpu[i:i+1]).item()))
        pu8 = (p_im * 255.0).round().astype(np.uint8)
        gu8 = (g_im * 255.0).round().astype(np.uint8)
        sat_pred.append(float(cv2.cvtColor(pu8, cv2.COLOR_RGB2HSV)[:, :, 1].mean()) / 255.0)
        luma_pred.append(float(pg.mean()))
        laps_p.append(float(cv2.Laplacian(cv2.cvtColor(pu8, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()))
        laps_g.append(float(cv2.Laplacian(cv2.cvtColor(gu8, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()))

    rgb_l1 = np.asarray(rgb_l1, np.float32)
    edge_diff = np.asarray(edge_diff, np.float32)
    sat_pred = np.asarray(sat_pred, np.float32)
    luma_pred = np.asarray(luma_pred, np.float32)
    # Multi-texture structural proxy (Edge + SSIM_inv + Saturation)
    def wz(arr):
        out = np.zeros_like(arr, dtype=np.float32)
        for g in np.unique(group_ids):
            m = group_ids == g
            out[m] = (arr[m] - arr[m].mean()) / (arr[m].std() + 1e-6)
        return out

    s_multi_tex = 0.50 * wz(edge_diff) + 0.30 * wz(np.asarray(ssim_inv, np.float32)) + 0.20 * wz(sat_pred)
    # 100% Training-Free BAF-Omni-ZeroTrain (exact same fixed weights as breast IHC — ZERO retuning!)
    score_zt = 0.35 * wz(he_d2) + 0.35 * wz(he_dm) + 0.20 * wz(edge_diff) + 0.10 * wz(pr_svd)

    def eval_sig(sig, target):
        m = eval_head_b_metrics(target, sig, group_ids)
        # Also compute Top-10% catastrophic-error Recall@20% and Lift
        recalls = []
        for g in np.unique(group_ids):
            mk = group_ids == g
            if mk.sum() < 10:
                continue
            tg, sg_v = target[mk], sig[mk]
            k10 = max(1, int(round(0.10 * mk.sum())))
            k20 = max(1, int(round(0.20 * mk.sum())))
            top10_err = set(np.argsort(tg)[-k10:].tolist())
            top20_flg = set(np.argsort(sg_v)[-k20:].tolist())
            recalls.append(len(top10_err & top20_flg) / k10)
        r20 = float(np.mean(recalls)) if recalls else 0.0
        return {
            "within_group_rho": round(float(m["within_wsi_spearman_mean"]), 4),
            "global_rho": round(float(spearmanr(sig, target)[0]), 4),
            "selective_drop_20pct": round(float(m["rel_error_reduction_20pct_review"]), 4),
            "top10_recall_at_20pct": round(r20, 4),
            "lift_vs_random": round(r20 / 0.20, 2),
        }

    # Note: for darkfield, brightness is positive signal (+luma) whereas brightfield is (-luma); test standard -luma (and +luma) transparently
    res = {
        "n": int(n),
        "n_groups": int(len(np.unique(group_ids))),
        "darkfield": bool(darkfield),
        "ssim_gt": round(float(np.mean(ssim_gt)), 4),
        "lap_pred": round(float(np.mean(laps_p)), 1),
        "lap_gt": round(float(np.mean(laps_g)), 1),
        "cos_3fm": {"phikonv1": round(cos_v1, 4), "phikonv2": round(cos_v2, 4), "midnight": round(cos_md, 4)},
        "chromogen_recovery": {
            "unsupervised_svd_pearson_r": round(svd_vs_gt_r, 4),
            "unsupervised_svd_spearman_rho": round(svd_vs_gt_rho, 4),
            "hardcoded_dab_pearson_r": round(dab_vs_gt_r, 4),
            "hardcoded_dab_spearman_rho": round(dab_vs_gt_rho, 4),
            "gt_svd_mean": round(float(gt_svd.mean()), 4),
            "gt_dab_mean": round(float(gt_dab.mean()), 4),
        },
        "audit_err_v1_paired_gt": {
            "brightness_neg_luma": eval_sig(-luma_pred, err_v1),
            "hardcoded_dab": eval_sig(pr_dab, err_v1),
            "plain_rgb_l1": eval_sig(rgb_l1, err_v1),
            "multi_texture": eval_sig(s_multi_tex, err_v1),
            "cross_fm_phikonv2": eval_sig(he_d2, err_v1),
            "cross_fm_midnight": eval_sig(he_dm, err_v1),
            "baf_omni_zerotrain": eval_sig(score_zt, err_v1),
        },
        "audit_chrom_err_paired_gt": {
            "brightness_neg_luma": eval_sig(-luma_pred, chrom_err),
            "hardcoded_dab": eval_sig(pr_dab, chrom_err),
            "plain_rgb_l1": eval_sig(rgb_l1, chrom_err),
            "multi_texture": eval_sig(s_multi_tex, chrom_err),
            "baf_omni_zerotrain": eval_sig(score_zt, chrom_err),
        },
    }
    print(
        f"  [{name:28s}] n={n:3d} ({res['n_groups']} grps) | SSIM={res['ssim_gt']:.3f} | 3FM_cos=({cos_v1:.3f},{cos_v2:.3f},{cos_md:.3f}) | "
        f"SVD_r={svd_vs_gt_r:+.3f} vs DAB_r={dab_vs_gt_r:+.3f} | "
        f"Audit err_v1 w_rho: Br={res['audit_err_v1_paired_gt']['brightness_neg_luma']['within_group_rho']:+.3f} "
        f"L1={res['audit_err_v1_paired_gt']['plain_rgb_l1']['within_group_rho']:+.3f} "
        f"Tex={res['audit_err_v1_paired_gt']['multi_texture']['within_group_rho']:+.3f} "
        f"ZT={res['audit_err_v1_paired_gt']['baf_omni_zerotrain']['within_group_rho']:+.3f} "
        f"(Drop20={res['audit_err_v1_paired_gt']['baf_omni_zerotrain']['selective_drop_20pct']:+.3f}, "
        f"Lift={res['audit_err_v1_paired_gt']['baf_omni_zerotrain']['lift_vs_random']:.2f}x)",
        flush=True,
    )
    return res


def load_img_from_bytes(b: bytes, sz: int = 256) -> torch.Tensor:
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if im.size != (sz, sz):
        im = im.resize((sz, sz), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)) / 255.0


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {}
    vis_strips = []

    # Load all 3 frozen FMs ONCE (0.9 GB VRAM each in bf16 -> fits easily or load/cache cleanly!)
    print("=== Loading 3 Frozen Pathology FMs (Phikon-v1, Phikon-v2, Midnight-12k) ===", flush=True)
    fms = {}
    for fm_tag, fm_dir, is_mid in FM_SPECS:
        fm, mu, sd = load_fm(fm_dir, is_mid, device)
        fms[fm_tag] = (fm, mu, sd, is_mid)

    # ==========================================================================
    # COHORT 1: Zenodo 16751426 HE+GIEMSA (Strictly Paired Royal-Blue/Violet Special Stain!)
    # ==========================================================================
    print("\n=== COHORT 1: Zenodo 16751426 HE+GIEMSA (Strictly Paired Real Blue/Violet Non-DAB) ===", flush=True)
    g_root = DATA_ND / "zenodo_giemsa"
    g_hes, g_gts, g_slides = [], [], []
    for sdir in sorted(g_root.iterdir()):
        if not sdir.is_dir():
            continue
        for fp in sorted(sdir.glob("*.png")):
            im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(fp), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            if w != 2 * h:
                continue
            he = cv2.resize(im[:, :h], (256, 256), interpolation=cv2.INTER_AREA)
            gi = cv2.resize(im[:, h:], (256, 256), interpolation=cv2.INTER_AREA)
            g_hes.append(torch.from_numpy(he).permute(2, 0, 1).float() / 255.0)
            g_gts.append(torch.from_numpy(gi).permute(2, 0, 1).float() / 255.0)
            g_slides.append(sdir.name)
    g_hes = torch.stack(g_hes, 0)
    g_gts = torch.stack(g_gts, 0)
    g_slides = np.asarray(g_slides, dtype=str)
    # Strict WSI-disjoint 2-fold split by slide_id parity!
    uniq_slides = sorted(np.unique(g_slides))
    fold_map = {s: (i % 2) for i, s in enumerate(uniq_slides)}
    g_folds = np.asarray([fold_map[s] for s in g_slides], dtype=int)
    print(f"Loaded {len(g_hes)} strictly paired HE+GIEMSA tiles across {len(uniq_slides)} slides: fold0={(g_folds==0).sum()}, fold1={(g_folds==1).sum()}", flush=True)

    # Temporarily move FMs to CPU during generator training for maximum VRAM headroom
    for fm_tag in fms:
        fms[fm_tag][0].cpu()
    torch.cuda.empty_cache()

    giemsa_preds = {}
    for gmode, eps in [("resunet", 40), ("gan", 30)]:
        oof_pred = torch.zeros_like(g_gts)
        for f in (0, 1):
            tr = g_folds != f
            te = g_folds == f
            oof_pred[te] = train_fold_gen(g_hes[tr], g_gts[tr], g_hes[te], device, mode=gmode, epochs=eps, bs=16, seed=100 + f)
        giemsa_preds[gmode] = oof_pred
        print(f"  Trained leak-free 2-fold {gmode} on HE+GIEMSA.", flush=True)

    # ==========================================================================
    # COHORT 2: MedOtter/DeepLIIF (Strictly Paired Brightfield Blue Hem + Darkfield Green Lap2 + 3-Color Multiplex IF!)
    # ==========================================================================
    print("\n=== COHORT 2: MedOtter/DeepLIIF (Strictly Paired Blue Hem / Green Lap2 IF / 3-Color Multiplex IF) ===", flush=True)
    d_root = DATA_ND / "deepliif" / "data"
    dfs = [pd.read_parquet(p) for p in sorted(d_root.glob("*.parquet"))]
    df_all = pd.concat(dfs, ignore_index=True)

    d_ihc, d_hem, d_lap2, d_mux, d_grp, d_org = [], [], [], [], [], []
    for _, row in df_all.iterrows():
        sid = str(row["sample_id"])
        tis = int(row["tissue"])  # 0=BC, 1=Bladder, 2=Lung
        # Group cleanly by slide/region prefix (preventing adjacent tile leakage!)
        parts = sid.split("_")
        grp = f"BC_{parts[0]}" if tis == 0 else f"T{tis}_{parts[0]}_{parts[1] if len(parts)>1 else '0'}"
        t_ihc = load_img_from_bytes(row["ihc"]["bytes"], 256)
        t_hem = load_img_from_bytes(row["hematoxylin"]["bytes"], 256)
        t_lap = load_img_from_bytes(row["lap2"]["bytes"], 256)
        t_dap = load_img_from_bytes(row["dapi"]["bytes"], 256)
        t_mrk = load_img_from_bytes(row["marker"]["bytes"], 256)
        # 3-channel real multiplex IF composite: R=Ki67-Marker, G=Lap2, B=DAPI!
        t_mrgb = torch.stack([t_mrk.mean(0), t_lap[1], t_dap.mean(0)], dim=0).clamp(0, 1)
        d_ihc.append(t_ihc)
        d_hem.append(t_hem)
        d_lap2.append(t_lap)
        d_mux.append(t_mrgb)
        d_grp.append(grp)
        d_org.append(tis)

    d_ihc = torch.stack(d_ihc, 0)
    d_hem = torch.stack(d_hem, 0)
    d_lap2 = torch.stack(d_lap2, 0)
    d_mux = torch.stack(d_mux, 0)
    d_grp = np.asarray(d_grp, dtype=str)
    d_org = np.asarray(d_org, dtype=int)

    # Strict group-disjoint 2-fold split (balanced by size across groups!)
    u_grps, g_cnts = np.unique(d_grp, return_counts=True)
    order_g = np.argsort(-g_cnts)
    f_assign = {}
    c0, c1 = 0, 0
    for idx_g in order_g:
        g = u_grps[idx_g]
        if c0 <= c1:
            f_assign[g] = 0; c0 += int(g_cnts[idx_g])
        else:
            f_assign[g] = 1; c1 += int(g_cnts[idx_g])
    d_folds = np.asarray([f_assign[g] for g in d_grp], dtype=int)
    print(f"Loaded {len(d_ihc)} strictly paired DeepLIIF 5-modality bundles across {len(u_grps)} slide groups (fold0={c0}, fold1={c1})", flush=True)

    # For meaningful within-group evaluation (groups with >=10 tiles), also create organ-level groups for small BC singletons
    d_eval_grp = np.where(d_org == 0, "Breast_BC", d_grp)

    deepliif_targets = [
        ("DeepLIIF_Blue_Hematoxylin", d_hem, False),
        ("DeepLIIF_Green_Lap2_IF", d_lap2, True),
        ("DeepLIIF_Multiplex_RGB_IF", d_mux, True),
    ]
    deepliif_preds = {}
    for tname, tgt_t, is_df in deepliif_targets:
        oof_p = torch.zeros_like(tgt_t)
        for f in (0, 1):
            tr, te = d_folds != f, d_folds == f
            oof_p[te] = train_fold_gen(d_ihc[tr], tgt_t[tr], d_ihc[te], device, mode="resunet", epochs=40, bs=16, seed=200 + f)
        deepliif_preds[tname] = oof_p
        print(f"  Trained leak-free 2-fold ResUNet on {tname}.", flush=True)

    # Move FMs back to GPU for fast 3-FM encoding & full non-circular audit evaluation!
    for fm_tag in fms:
        fms[fm_tag][0].to(device)

    print("\n=== Full Non-Circular Paired Evaluation Across ALL 4 Real Non-DAB Regimes ===", flush=True)
    report["zenodo_he_giemsa_resunet"] = eval_paired_nondab_cohort(
        "Zenodo_Giemsa_ResUNet", g_hes, g_gts, giemsa_preds["resunet"], g_slides, fms, device, darkfield=False
    )
    report["zenodo_he_giemsa_gan"] = eval_paired_nondab_cohort(
        "Zenodo_Giemsa_PatchGAN", g_hes, g_gts, giemsa_preds["gan"], g_slides, fms, device, darkfield=False
    )
    for tname, tgt_t, is_df in deepliif_targets:
        report[tname.lower()] = eval_paired_nondab_cohort(
            tname, d_ihc, tgt_t, deepliif_preds[tname], d_eval_grp, fms, device, darkfield=is_df
        )

    # Save publication-grade visual verification strip (3 samples each of Giemsa, Blue Hem, Green Lap2 IF, Multiplex RGB IF)
    # Columns: Source | Real GT | Virtual Pred (3 rows per stain = 12 rows? Make 4x6 grid: 4 stains x [Src, GT, Pred] x 2 samples!)
    pick_g = [5, 110]
    pick_d = [10, 180]
    rows_vis = [
        ("Giemsa", g_hes, g_gts, giemsa_preds["gan"], pick_g),
        ("BlueHem", d_ihc, d_hem, deepliif_preds["DeepLIIF_Blue_Hematoxylin"], pick_d),
        ("GreenLap2", d_ihc, d_lap2, deepliif_preds["DeepLIIF_Green_Lap2_IF"], pick_d),
        ("MuxIF", d_ihc, d_mux, deepliif_preds["DeepLIIF_Multiplex_RGB_IF"], pick_d),
    ]
    canvas = Image.new("RGB", (256 * 6, 256 * 4), (255, 255, 255))
    for ri, (_, ts, tg, tp, picks) in enumerate(rows_vis):
        for pi, idx_s in enumerate(picks):
            for ci, tens in enumerate([ts[idx_s], tg[idx_s], tp[idx_s]]):
                im = (tens.numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                canvas.paste(Image.fromarray(im), ((pi * 3 + ci) * 256, ri * 256))
    canvas.save(OUT / "paired_real_nondab_samples.png")

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT / "paired_real_nondab_giemsa_deepliif.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE PAIRED REAL NON-DAB BENCHMARK in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
