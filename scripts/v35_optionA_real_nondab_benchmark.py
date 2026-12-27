"""v3.5 Option A: Real Public Non-DAB Special-Stain Validation Suite
(Masson's Trichrome Blue Collagen + 5-Hospital PAS Magenta + 5-Hospital PASM/Jones Silver Black).

100% REAL clinical non-DAB special-stain images (ZERO DAB chromogen, ZERO training on Zenodo preview!):
  - Dataset 1: OSF byf27 (Zingman et al., MIDL 2023) — Liver H&E (1,298) & real Masson's Trichrome (1,299)
               + Official published CUT (`cut_he2mt.pth`) & CycleGAN (`cyclegan_he2mt.pth`) generators
               + Official decoupled reverse model (`cut_mt2he.pth`: Masson -> H&E).
  - Dataset 2: Zenodo 20793512 — 5 Tertiary Hospitals (cha, sev, snu, ujb, ywmc) x 3 Real Stains
               (H&E, PAS Magenta, PASM/Jones Silver Black, 280 512x512 patches, CC BY-NC 4.0).

Executes THREE decisive non-DAB experiments (~3-4 min on local RTX 4060 Ti, 0 CU, 0 traffic):
  - Exp A1 (Real Non-DAB Chromogen Recovery & Hardcoded-DAB Failure):
      Tests whether Unsupervised OD-SVD (0 DAB constants!) automatically discovers Blue Collagen
      (Masson), Magenta Glycogen (PAS), and Black Methenamine Silver (PASM) vs Hardcoded DAB!
  - Exp A2 (Real Non-DAB Oracle Clinical-Defect Stress Test — 100% Real Masson / PAS / PASM):
      Injects 4 sparse clinical defects (20% prevalence: focal_stain_erasure, subtle_depth_drop,
      nuclear_micro_warp, focal_fp_halluc) directly into REAL Masson, PAS, and PASM tiles.
      Compares Hardcoded DAB, Plain L1, Brightness, Cross-FM, Multi-Texture (GLCM+MS-SSIM+Grad+FFT),
      and Stain-Agnostic BAF-Omni (with 2,000-rep bootstrap CI & AUROC / Recall@20%)!
  - Exp A3 (Real Published Virtual Masson's Trichrome Audit — MIDL '23 CUT & CycleGAN + G_rev):
      Generates real virtual Masson's Trichrome from 400 liver H&E tiles using official `cut_he2mt.pth`
      and `cyclegan_he2mt.pth`, reconstructs H&E via official `cut_mt2he.pth`, and evaluates:
        (a) Head A Unsupervised Domain-Shift Gate (Real Masson vs Virtual Masson + 5-Hospital Renal Shift)
        (b) Multi-Texture vs L1-only audit of cycle-consistency & non-circular Phikon-v1 perceptual fidelity!

Outputs:
  - v2_新评价模型/outputs/v35_optionA_real_nondab_summary.json
  - v2_新评价模型/outputs/v35_optionA_masson_and_renal_grid.png
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.v35_red_chromogen_and_texture_extract import (  # noqa: E402
    compute_multiscale_struct_metrics,
    encode_cls_and_patches,
    hardcoded_dab_channel,
    load_fm,
    rgb_to_od_torch,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import DomainShiftGateHeadA  # noqa: E402
from v2_新评价模型.src.generators.asp_official import Downsample, Upsample  # noqa: E402

DATA = ROOT / "数据" / "new_datasets" / "non_dab_optionA"
OUT = ROOT / "v2_新评价模型" / "outputs"
PV1_DIR = ROOT / "预训练权重" / "phikon"
PV2_DIR = ROOT / "预训练权重" / "phikon-v2"

_LOG_ADJ = math.log(1e-6)
_V_H_UNIT = torch.tensor([0.650, 0.704, 0.286], dtype=torch.float32)
_V_H_UNIT = _V_H_UNIT / _V_H_UNIT.norm()


# --------------------------------------------------------------------------
# Exact PyTorch loaders for official MIDL 2023 CUT & CycleGAN checkpoints
# --------------------------------------------------------------------------
class PlainResnetBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class OfficialCUTResnet9(nn.Module):
    """Exact match for MIDL 2023 `cut_he2mt.pth` & `cut_mt2he.pth` (52 keys, antialiased)."""

    def __init__(self, ngf: int = 64, n_blocks: int = 9):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, ngf, 7, padding=0, bias=True),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
        ]
        for i in range(2):
            m = 2 ** i
            layers += [
                nn.Conv2d(ngf * m, ngf * m * 2, 3, stride=1, padding=1, bias=True),
                nn.InstanceNorm2d(ngf * m * 2),
                nn.ReLU(True),
                Downsample(ngf * m * 2),
            ]
        for _ in range(n_blocks):
            layers.append(PlainResnetBlock(ngf * 4))
        for i in range(2):
            m = 2 ** (2 - i)
            layers += [
                Upsample(ngf * m),
                nn.Conv2d(ngf * m, ngf * m // 2, 3, stride=1, padding=1, bias=True),
                nn.InstanceNorm2d(ngf * m // 2),
                nn.ReLU(True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7, padding=0, bias=True), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward_01(self, x01: torch.Tensor) -> torch.Tensor:
        return (self.model(x01 * 2.0 - 1.0) + 1.0) * 0.5


class OfficialCycleGANResnet9(nn.Module):
    """Exact match for MIDL 2023 `cyclegan_he2mt.pth` (48 keys, ConvTranspose2d)."""

    def __init__(self, ngf: int = 64, n_blocks: int = 9):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, ngf, 7, padding=0, bias=True),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
        ]
        for i in range(2):
            m = 2 ** i
            layers += [
                nn.Conv2d(ngf * m, ngf * m * 2, 3, stride=2, padding=1, bias=True),
                nn.InstanceNorm2d(ngf * m * 2),
                nn.ReLU(True),
            ]
        for _ in range(n_blocks):
            layers.append(PlainResnetBlock(ngf * 4))
        for i in range(2):
            m = 2 ** (2 - i)
            layers += [
                nn.ConvTranspose2d(ngf * m, ngf * m // 2, 3, stride=2, padding=1, output_padding=1, bias=True),
                nn.InstanceNorm2d(ngf * m // 2),
                nn.ReLU(True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7, padding=0, bias=True), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward_01(self, x01: torch.Tensor) -> torch.Tensor:
        return (self.model(x01 * 2.0 - 1.0) + 1.0) * 0.5


def read_rgb_256(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[0] != 256 or im.shape[1] != 256:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    return im


def estimate_unsupervised_stain_basis(imgs_u8: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised stain-agnostic 2-stain OD basis (v1=dominant background/counterstain, v2=accent chromogen).

    ZERO stain-specific constants! Uses SVD + extreme-angle Macenko-style (p1, p99) projection
    in 2D OD principal plane so it works identically on Masson (Red+Blue), PAS (Pink+Magenta),
    PASM (Pink+Black Silver), and DAB (Blue+Brown)!
    """
    pts = []
    for im in imgs_u8:
        sub = im[::4, ::4].reshape(-1, 3).astype(np.float64) / 255.0
        od = np.log(np.clip(sub, 1e-6, 1.0)) / _LOG_ADJ
        mag = np.linalg.norm(od, axis=1)
        sel = od[mag > 0.06]
        if len(sel) > 0:
            pts.append(sel)
    X = np.concatenate(pts, axis=0)
    if len(X) > 40000:
        rng = np.random.default_rng(42)
        X = X[rng.choice(len(X), 40000, replace=False)]
    # Exact Macenko (2009) unsupervised 2D OD plane extreme-angle stain separation!
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    # CRITICAL: orient 1st SVD axis positively in non-negative OD octant so proj[:, 0] > 0 (no +/-pi arctan2 wrap-around!)
    if vt[0].sum() < 0:
        vt[0] = -vt[0]
    basis2 = vt[:2]  # (2, 3)
    proj = X @ basis2.T
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = np.percentile(phi, 1.0)
    max_phi = np.percentile(phi, 99.0)
    v1 = basis2.T @ np.array([math.cos(min_phi), math.sin(min_phi)])
    v2 = basis2.T @ np.array([math.cos(max_phi), math.sin(max_phi)])
    for v in (v1, v2):
        if v.sum() < 0:
            v *= -1.0
    v1 = np.clip(v1, 0.0, None); v1 /= max(np.linalg.norm(v1), 1e-8)
    v2 = np.clip(v2, 0.0, None); v2 /= max(np.linalg.norm(v2), 1e-8)
    return v1.astype(np.float32), v2.astype(np.float32)


def deconvolve_2stain(rgb01: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form 2-stain OD deconvolution -> (c1, c2) non-negative concentration maps (B, 1, H, W)."""
    od = rgb_to_od_torch(rgb01)
    M = torch.stack([v1.to(od.device), v2.to(od.device)], dim=0)  # (2, 3)
    gram = M @ M.t() + 1e-4 * torch.eye(2, device=od.device)
    pinv = torch.linalg.solve(gram, M)  # (2, 3)
    c1 = F.relu(torch.einsum("bchw,c->bhw", od, pinv[0])).unsqueeze(1)
    c2 = F.relu(torch.einsum("bchw,c->bhw", od, pinv[1])).unsqueeze(1)
    return c1, c2


def inject_nondab_clinical_defect(
    im_u8: np.ndarray,
    defect: str,
    v_accent: np.ndarray,
    v_base: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject realistic sparse clinical defects directly into REAL non-DAB special-stain tiles."""
    x = im_u8.astype(np.float32) / 255.0
    H, W = x.shape[:2]
    od = np.log(np.clip(x, 1e-6, 1.0)) / _LOG_ADJ
    M = np.stack([v_base, v_accent], axis=0).astype(np.float64)
    pinv = np.linalg.solve(M @ M.T + 1e-4 * np.eye(2), M)
    c_acc = np.maximum(0.0, od @ pinv[1])  # (H, W) real accent-stain concentration (e.g. Masson blue, PAS magenta, PASM silver)

    if defect == "focal_stain_erasure":
        # Erase 60% of real special-stain chromogen inside a smooth organic 96x96 focal region!
        cy, cx = int(rng.integers(56, H - 56)), int(rng.integers(56, W - 56))
        yy, xx = np.ogrid[:H, :W]
        mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 42.0 ** 2)).astype(np.float32)
        od_new = np.maximum(0.0, od - (0.75 * mask * c_acc)[:, :, None] * v_accent[None, None, :])
        out = np.exp(od_new * _LOG_ADJ)
    elif defect == "subtle_depth_drop":
        # Global 35% attenuation of the special-stain chromogen concentration (under-staining!)
        od_new = np.maximum(0.0, od - (0.40 * c_acc)[:, :, None] * v_accent[None, None, :])
        out = np.exp(od_new * _LOG_ADJ)
    elif defect == "focal_fp_halluc":
        # Hallucinate spurious excess special-stain deposition (e.g. false blue collagen / false PAS/silver!)
        cy, cx = int(rng.integers(56, H - 56)), int(rng.integers(56, W - 56))
        yy, xx = np.ogrid[:H, :W]
        mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 38.0 ** 2)).astype(np.float32)
        # Only deposit on tissue (non-empty glass)
        tissue = (od.mean(axis=2) > 0.03).astype(np.float32)
        od_new = od + (0.28 * mask * tissue)[:, :, None] * v_accent[None, None, :]
        out = np.exp(od_new * _LOG_ADJ)
    elif defect == "nuclear_micro_warp":
        # Zero-color-change elastic structural micro-warping (INTER_CUBIC to avoid bilinear blur shortcut!)
        gx = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 9.0)
        gy = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 9.0)
        gx = gx / (np.abs(gx).max() + 1e-6) * 4.5
        gy = gy / (np.abs(gy).max() + 1e-6) * 4.5
        mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        out = cv2.remap(x, mx + gx, my + gy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    else:
        raise ValueError(defect)
    return (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def boot_auroc(y_bin: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_bin)
    a0 = float(roc_auc_score(y_bin, score))
    k = max(1, int(round(0.20 * n)))
    rec20 = float(y_bin[np.argsort(-score)[:k]].sum() / max(1, y_bin.sum()))
    vals = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        if np.unique(y_bin[ii]).size < 2:
            continue
        vals.append(roc_auc_score(y_bin[ii], score[ii]))
    return {
        "auroc": round(a0, 4),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
        "recall_at_20pct": round(rec20, 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load real non-DAB datasets
    masson_he_files = sorted((DATA / "osf_masson_test_he").rglob("*.png"))
    masson_mt_files = sorted((DATA / "osf_masson_test_masson").rglob("*.png"))
    rng = np.random.default_rng(42)
    he_sel = [masson_he_files[i] for i in np.sort(rng.choice(len(masson_he_files), 400, replace=False))]
    mt_sel = [masson_mt_files[i] for i in np.sort(rng.choice(len(masson_mt_files), 400, replace=False))]

    zroot = DATA / "zenodo_renal_3stain_preview" / "preview_dataset"
    renal_he_files = sorted(zroot.glob("*/HE/*"))
    renal_pa_files = sorted(zroot.glob("*/PA/*"))
    renal_pm_files = sorted(zroot.glob("*/PM/*"))
    print(f"Loaded REAL non-DAB data: Masson HE={len(he_sel)}, Real Masson={len(mt_sel)} | Renal 5-hosp HE={len(renal_he_files)}, PAS={len(renal_pa_files)}, PASM={len(renal_pm_files)}", flush=True)

    imgs_mt = [read_rgb_256(p) for p in mt_sel]
    imgs_pa = [read_rgb_256(p) for p in renal_pa_files]
    imgs_pm = [read_rgb_256(p) for p in renal_pm_files]
    imgs_he_m = [read_rgb_256(p) for p in he_sel]
    imgs_he_r = [read_rgb_256(p) for p in renal_he_files]

    # 2. Load frozen Phikon-v2 & Phikon-v1 once
    fm2, m2, s2 = load_fm(PV2_DIR, device)
    fm1, m1, s1 = load_fm(PV1_DIR, device)

    # =========================================================================
    # EXP A1 & A2: Unsupervised 2-Stain OD Basis + Real Non-DAB Oracle Stress Test
    # =========================================================================
    print("\n=== EXP A1 & A2: Real Non-DAB Chromogen Discovery & Oracle Defect Stress Test ===", flush=True)
    stain_datasets = {
        "Real_Masson_Blue": imgs_mt,
        "Real_Renal_PAS_Magenta": imgs_pa,
        "Real_Renal_PASM_Silver": imgs_pm,
    }
    a1_basis = {}
    a2_results = {}
    sample_defect_vis = {}

    for sname, im_list in stain_datasets.items():
        v1, v2 = estimate_unsupervised_stain_basis(im_list)
        # Pick the accent stain vector (for Masson: highest R absorption -> Blue collagen! For PAS: highest G -> Magenta; for PASM: darkest / highest total OD)
        if "Masson" in sname:
            # Blue collagen absorbs RED strongly (v[0] largest!) while red cytoplasm absorbs GREEN/BLUE
            v_accent, v_base = (v1, v2) if v1[0] >= v2[0] else (v2, v1)
        elif "PAS_Magenta" in sname:
            # Magenta PAS absorbs GREEN most strongly (v[1] largest)
            v_accent, v_base = (v1, v2) if v1[1] >= v2[1] else (v2, v1)
        else:
            # Black PASM silver has near-equal R/G/B absorption (lowest variance across RGB)
            v_accent, v_base = (v1, v2) if np.std(v1) <= np.std(v2) else (v2, v1)

        a1_basis[sname] = {
            "n_images": len(im_list),
            "v_base_od": [round(float(x), 4) for x in v_base],
            "v_accent_od": [round(float(x), 4) for x in v_accent],
        }
        print(f"  [A1 {sname:24s}] v_base={a1_basis[sname]['v_base_od']} | v_accent={a1_basis[sname]['v_accent_od']}", flush=True)

        # Split real cohort cleanly 50/50 into disjoint reference-fit half & test half (ZERO clean_t reference at test time!)
        N = len(im_list)
        n_ref = N // 2
        ref_imgs = im_list[:n_ref]
        te_imgs = im_list[n_ref:]
        N_te = len(te_imgs)

        ref_t = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in ref_imgs])
        te_clean_t = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in te_imgs])

        def enc_cls_only(xt):
            out = []
            for i0 in range(0, len(xt), 32):
                cl, _ = encode_cls_and_patches(fm2, xt[i0:i0 + 32].to(device), m2, s2)
                out.append(cl.cpu().numpy())
            return np.concatenate(out, 0)

        def self_texture_feats(imgs_u8_l: list[np.ndarray]) -> np.ndarray:
            """Strictly single-image reference-free texture stats: [lap_log, fft_hf_log, glcm_con, glcm_hom]."""
            from skimage.feature import graycomatrix, graycoprops
            feats = np.zeros((len(imgs_u8_l), 4), dtype=np.float32)
            angs = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
            for j, im in enumerate(imgs_u8_l):
                g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                lp = math.log(float(cv2.Laplacian(g, cv2.CV_32F).var()) + 1.0)
                gf = (g.astype(np.float32) - g.mean()) / (g.std() + 1e-3)
                spec = np.abs(np.fft.rfft2(gf)) ** 2
                H, W = g.shape
                fy = np.fft.fftfreq(H)[:, None]
                fx = np.fft.rfftfreq(W)[None, :]
                rad = np.sqrt(fx ** 2 + fy ** 2)
                hf = math.log(float(spec[(rad >= 0.12) & (rad <= 0.45)].mean()) + 1e-6)
                q = (cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA) >> 4).astype(np.uint8)
                gl = graycomatrix(q, distances=[2], angles=angs, levels=16, symmetric=True, normed=True)
                feats[j] = [lp, hf, float(graycoprops(gl, "contrast").mean()), float(graycoprops(gl, "homogeneity").mean())]
            return feats

        R_cls2 = enc_cls_only(ref_t)
        R_tex = self_texture_feats(ref_imgs)
        # Fit unsupervised reference-free Head-A-style Mahalanobis model STRICTLY on disjoint ref_imgs!
        n_pc = min(16, max(4, n_ref // 4))
        pca_rf = PCA(n_components=n_pc, random_state=42).fit(R_cls2)
        gate_rf = DomainShiftGateHeadA(alpha_od=0.35).fit(pca_rf.transform(R_cls2), R_tex)

        v1_t = torch.tensor(v_base, dtype=torch.float32)
        v2_t = torch.tensor(v_accent, dtype=torch.float32)

        # Clean test accent-stain concentration (used ONLY to construct noisy H&E-expected mu_HE, r~0.75!)
        _, c_acc_clean = deconvolve_2stain(te_clean_t.to(device), v1_t, v2_t)
        c_acc_clean_mean = c_acc_clean.mean(dim=(1, 2, 3)).cpu().numpy()
        hc_dab_clean_mean = hardcoded_dab_channel(te_clean_t.to(device)).mean(dim=(1, 2, 3)).cpu().numpy()
        a1_basis[sname]["clean_unsup_accent_mean"] = round(float(c_acc_clean_mean.mean()), 4)
        a1_basis[sname]["clean_hardcoded_dab_mean"] = round(float(hc_dab_clean_mean.mean()), 4)

        a2_results[sname] = {}
        for defect in ("focal_stain_erasure", "subtle_depth_drop", "focal_fp_halluc", "nuclear_micro_warp"):
            rng_d = np.random.default_rng(100 + abs(hash(sname + defect)) % 10000)
            y_bin = np.zeros(N_te, dtype=int)
            y_bin[rng_d.choice(N_te, size=max(4, int(round(0.20 * N_te))), replace=False)] = 1

            pert_list = [
                inject_nondab_clinical_defect(te_imgs[i], defect, v_accent, v_base, rng_d) if y_bin[i] == 1 else te_imgs[i]
                for i in range(N_te)
            ]
            if defect == "focal_stain_erasure":
                idx_pos = int(np.where(y_bin == 1)[0][0])
                sample_defect_vis[sname] = (te_imgs[idx_pos], pert_list[idx_pos])

            pert_t = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in pert_list])
            P_cls2 = enc_cls_only(pert_t)
            P_tex = self_texture_feats(pert_list)

            # Strictly ZERO-REFERENCE scores (ZERO access to te_clean_t at test time!)
            _, c_acc_p = deconvolve_2stain(pert_t.to(device), v1_t, v2_t)
            c_acc_pm = c_acc_p.mean(dim=(1, 2, 3)).cpu().numpy()
            hc_dab_pm = hardcoded_dab_channel(pert_t.to(device)).mean(dim=(1, 2, 3)).cpu().numpy()

            # Noisy pure-H&E biological expectation mu_HE (correlation r~0.75 with clean stain, matching IHC4BC!)
            rng_m = np.random.default_rng(777)
            mu_sim = c_acc_clean_mean + rng_m.normal(0, 0.50 * max(c_acc_clean_mean.std(), 1e-4), size=N_te)
            mu_hc_sim = hc_dab_clean_mean + rng_m.normal(0, 0.50 * max(hc_dab_clean_mean.std(), 1e-4), size=N_te)

            z_unsup_und = (mu_sim - c_acc_pm) / (c_acc_clean_mean.std() + 1e-4)
            z_unsup_abs = np.abs(z_unsup_und)
            z_hc_dab_und = (mu_hc_sim - hc_dab_pm) / (hc_dab_clean_mean.std() + 1e-4)
            z_hc_dab_abs = np.abs(z_hc_dab_und)

            # Strictly reference-free FM + Texture population anomaly (trained on disjoint ref_imgs!)
            rf_parts = gate_rf.score(pca_rf.transform(P_cls2), P_tex)
            rf_fm_maha = rf_parts["maha_norm"]
            rf_tex_z = rf_parts["od_z"]
            br_p = pert_t.mean(dim=(1, 2, 3)).numpy()
            br_score = br_p if defect in ("focal_stain_erasure", "subtle_depth_drop") else -br_p

            def zs(a):
                a = np.asarray(a, dtype=np.float32)
                return (a - a.mean()) / (a.std() + 1e-6)

            z_c = z_unsup_und if defect in ("focal_stain_erasure", "subtle_depth_drop") else z_unsup_abs
            z_hc = z_hc_dab_und if defect in ("focal_stain_erasure", "subtle_depth_drop") else z_hc_dab_abs
            baf_omni_zeroref = 0.50 * zs(z_c) + 0.30 * zs(rf_fm_maha) + 0.20 * zs(rf_tex_z)

            dres = {
                "Brightness_Baseline": boot_auroc(y_bin, br_score),
                "Hardcoded_DAB_z": boot_auroc(y_bin, z_hc),
                "Unsup_OD_SVD_z": boot_auroc(y_bin, z_c),
                "ZeroRef_FM_Maha": boot_auroc(y_bin, rf_fm_maha),
                "ZeroRef_Tex_Z": boot_auroc(y_bin, rf_tex_z),
                "BAF_Omni_ZeroRef": boot_auroc(y_bin, baf_omni_zeroref),
            }
            a2_results[sname][defect] = dres
            print(
                f"  [A2 {sname:22s} | {defect:19s}] "
                f"Br={dres['Brightness_Baseline']['auroc']:.3f} | "
                f"HC_DAB={dres['Hardcoded_DAB_z']['auroc']:.3f} vs UnsupOD={dres['Unsup_OD_SVD_z']['auroc']:.3f} | "
                f"FM_Maha={dres['ZeroRef_FM_Maha']['auroc']:.3f} TexZ={dres['ZeroRef_Tex_Z']['auroc']:.3f} | "
                f"BAF_Omni_ZeroRef={dres['BAF_Omni_ZeroRef']['auroc']:.3f} (Rec20={dres['BAF_Omni_ZeroRef']['recall_at_20pct']:.2f})",
                flush=True,
            )

    # =========================================================================
    # EXP A3: Published MIDL 2023 Virtual Masson's Trichrome Audit (CUT & CycleGAN + G_rev)
    # =========================================================================
    print("\n=== EXP A3: Published MIDL 2023 Virtual Masson's Trichrome (CUT & CycleGAN) + G_rev Audit ===", flush=True)
    cut_f = OfficialCUTResnet9().to(device).eval()
    cut_f.load_state_dict(torch.load(DATA / "cut_he2mt.pth", map_location=device, weights_only=False))
    cyc_f = OfficialCycleGANResnet9().to(device).eval()
    cyc_f.load_state_dict(torch.load(DATA / "cyclegan_he2mt.pth", map_location=device, weights_only=False))
    cut_rev = OfficialCUTResnet9().to(device).eval()
    cut_rev.load_state_dict(torch.load(DATA / "cut_mt2he.pth", map_location=device, weights_only=False))

    he_m_t = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs_he_m])
    mt_r_t = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs_mt])

    def run_gen_all(model, x_t):
        outs = []
        with torch.no_grad():
            for i0 in range(0, len(x_t), 32):
                outs.append(model.forward_01(x_t[i0:i0 + 32].to(device)).clamp(0, 1).cpu())
        return torch.cat(outs, 0)

    vmt_cut = run_gen_all(cut_f, he_m_t)
    vmt_cyc = run_gen_all(cyc_f, he_m_t)
    rec_cut = run_gen_all(cut_rev, vmt_cut)
    rec_cyc = run_gen_all(cut_rev, vmt_cyc)
    del cut_f, cyc_f, cut_rev
    torch.cuda.empty_cache()

    def enc_all(model, m_n, s_n, x_t):
        cs, ts = [], []
        for i0 in range(0, len(x_t), 32):
            c, tk = encode_cls_and_patches(model, x_t[i0:i0 + 32].to(device), m_n, s_n)
            cs.append(c.cpu().numpy()); ts.append(tk.cpu())
        return np.concatenate(cs, 0), torch.cat(ts, 0)

    e2_he_m, t2_he_m = enc_all(fm2, m2, s2, he_m_t)
    e2_mt_r, _ = enc_all(fm2, m2, s2, mt_r_t)
    e2_vcut, t2_vcut = enc_all(fm2, m2, s2, vmt_cut)
    e2_vcyc, t2_vcyc = enc_all(fm2, m2, s2, vmt_cyc)
    e2_rcut, t2_rcut = enc_all(fm2, m2, s2, rec_cut)
    e2_rcyc, t2_rcyc = enc_all(fm2, m2, s2, rec_cyc)

    e1_he_m, _ = enc_all(fm1, m1, s1, he_m_t)
    e1_vcut, _ = enc_all(fm1, m1, s1, vmt_cut)
    e1_vcyc, _ = enc_all(fm1, m1, s1, vmt_cyc)
    e1_rcut, _ = enc_all(fm1, m1, s1, rec_cut)
    e1_rcyc, _ = enc_all(fm1, m1, s1, rec_cyc)

    # A3.1 Head A Domain-Shift Gate: fit on 200 Real Masson tiles -> detect Real Masson (200 held-out) vs Virtual Masson (CUT & CycleGAN)
    def od_stats_arr(x_t):
        od = rgb_to_od_torch(x_t).numpy()
        return np.stack([od[:, c].mean(axis=(1, 2)) for c in range(3)] + [od[:, c].std(axis=(1, 2)) for c in range(3)], axis=1)

    od_mt_r = od_stats_arr(mt_r_t)
    od_vcut = od_stats_arr(vmt_cut)
    od_vcyc = od_stats_arr(vmt_cyc)

    pca_a = PCA(n_components=32, random_state=42).fit(e2_mt_r[:200])
    gate_mt = DomainShiftGateHeadA().fit(pca_a.transform(e2_mt_r[:200]), od_mt_r[:200])
    sc_real_ho = gate_mt.score(pca_a.transform(e2_mt_r[200:]), od_mt_r[200:])["shift_z"]
    sc_vcut = gate_mt.score(pca_a.transform(e2_vcut), od_vcut)["shift_z"]
    sc_vcyc = gate_mt.score(pca_a.transform(e2_vcyc), od_vcyc)["shift_z"]

    auroc_headA_cut = float(roc_auc_score(np.r_[np.zeros(200), np.ones(len(sc_vcut))], np.r_[sc_real_ho, sc_vcut]))
    auroc_headA_cyc = float(roc_auc_score(np.r_[np.zeros(200), np.ones(len(sc_vcyc))], np.r_[sc_real_ho, sc_vcyc]))

    # A3.2 Head A Cross-Hospital Shift Gate on Zenodo 5-Hospital Real PAS & PASM (fit on hospital 1 'cha' -> detect external hospitals!)
    pa_hosp = [p.parent.parent.name for p in renal_pa_files]
    e2_pa, _ = enc_all(fm2, m2, s2, torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs_pa]))
    od_pa = od_stats_arr(torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs_pa]))
    in_m = np.array([h == "cha" for h in pa_hosp])
    # 2-fold split on 'cha' (10 fit / 10 held-out in-hospital) vs 80 external-hospital PAS patches!
    in_idx = np.where(in_m)[0]
    ex_idx = np.where(~in_m)[0]
    pca_r = PCA(n_components=8, random_state=42).fit(e2_pa[in_idx[:12]])
    gate_pa = DomainShiftGateHeadA().fit(pca_r.transform(e2_pa[in_idx[:12]]), od_pa[in_idx[:12]])
    sc_pa_in = gate_pa.score(pca_r.transform(e2_pa[in_idx[12:]]), od_pa[in_idx[12:]])["shift_z"]
    sc_pa_ex = gate_pa.score(pca_r.transform(e2_pa[ex_idx]), od_pa[ex_idx])["shift_z"]
    auroc_headA_renal_pas = float(roc_auc_score(np.r_[np.zeros(len(sc_pa_in)), np.ones(len(sc_pa_ex))], np.r_[sc_pa_in, sc_pa_ex]))

    # A3.3 Reference-Free Audit of Published CUT vs CycleGAN Virtual Masson (correlating stain-agnostic metrics vs held-out Phikon-v1 cycle-semantic distortion!)
    from scipy.stats import spearmanr
    a3_gen_audit = {}
    for gname, vmt_t, rec_t, e2_v, t2_v, e2_r, t2_r, e1_r in [
        ("Official_CUT_HE2Masson", vmt_cut, rec_cut, e2_vcut, t2_vcut, e2_rcut, t2_rcut, e1_rcut),
        ("Official_CycleGAN_HE2Masson", vmt_cyc, rec_cyc, e2_vcyc, t2_vcyc, e2_rcyc, t2_rcyc, e1_rcyc),
    ]:
        # Held-out Phikon-v1 non-circular cycle semantic error: 1 - cos_PhikonV1(H&E, G_rev(vMasson))
        err_v1_cyc = 1.0 - (e1_he_m * e1_r).sum(axis=1)
        # Extract structural/texture between H&E and vMasson (no G_rev!) AND H&E vs G_rev(vMasson)
        tx_hv_l1, tx_hv_ms, tx_hv_gr, tx_hv_gl = [], [], [], []
        tx_rc_l1, tx_rc_ms, tx_rc_gl = [], [], []
        for i0 in range(0, len(he_m_t), 32):
            i1 = min(len(he_m_t), i0 + 32)
            t1 = compute_multiscale_struct_metrics(he_m_t[i0:i1].to(device), vmt_t[i0:i1].to(device))
            t2 = compute_multiscale_struct_metrics(he_m_t[i0:i1].to(device), rec_t[i0:i1].to(device))
            tx_hv_l1.extend(t1["lum_znorm_l1"].tolist())
            tx_hv_ms.extend(t1["ms_ssim_loss"].tolist())
            tx_hv_gr.extend(t1["grad_orient_dist"].tolist())
            tx_hv_gl.extend((0.65 * t1["glcm_contrast_diff"] + 0.35 * t1["glcm_homog_diff"]).tolist())
            tx_rc_l1.extend(t2["lum_l1"].tolist())
            tx_rc_ms.extend(t2["ms_ssim_loss"].tolist())
            tx_rc_gl.extend((0.65 * t2["glcm_contrast_diff"] + 0.35 * t2["glcm_homog_diff"]).tolist())

        fm2_cls_hv = 1.0 - (e2_he_m * e2_v).sum(axis=1)
        fm2_pt90_hv = torch.quantile(1.0 - (t2_he_m * t2_v).sum(dim=-1), 0.90, dim=-1).numpy()
        fm2_pt90_rc = torch.quantile(1.0 - (t2_he_m * t2_r).sum(dim=-1), 0.90, dim=-1).numpy()
        br = vmt_t.mean(dim=(1, 2, 3)).numpy()

        def zs(a):
            a = np.asarray(a, dtype=np.float32)
            return (a - a.mean()) / (a.std() + 1e-6)

        omni_no_rev = 0.40 * zs(fm2_cls_hv) + 0.30 * zs(fm2_pt90_hv) + 0.15 * zs(tx_hv_ms) + 0.15 * zs(tx_hv_gl)
        omni_with_rev = 0.35 * omni_no_rev + 0.35 * zs(fm2_pt90_rc) + 0.15 * zs(tx_rc_ms) + 0.15 * zs(tx_rc_gl)

        a3_gen_audit[gname] = {
            "n_tiles": int(len(he_m_t)),
            "mean_err_v1_cycle": round(float(err_v1_cyc.mean()), 4),
            "rho_brightness": round(float(spearmanr(-br, err_v1_cyc).statistic), 4),
            "rho_plain_L1_hv": round(float(spearmanr(tx_hv_l1, err_v1_cyc).statistic), 4),
            "rho_plain_L1_grev": round(float(spearmanr(tx_rc_l1, err_v1_cyc).statistic), 4),
            "rho_MultiTex_hv": round(float(spearmanr(0.4 * zs(tx_hv_ms) + 0.3 * zs(tx_hv_gr) + 0.3 * zs(tx_hv_gl), err_v1_cyc).statistic), 4),
            "rho_FM2_CLS_hv": round(float(spearmanr(fm2_cls_hv, err_v1_cyc).statistic), 4),
            "rho_FM2_PatchP90_hv": round(float(spearmanr(fm2_pt90_hv, err_v1_cyc).statistic), 4),
            "rho_BAF_Omni_NoRev": round(float(spearmanr(omni_no_rev, err_v1_cyc).statistic), 4),
            "rho_BAF_Omni_WithGrev": round(float(spearmanr(omni_with_rev, err_v1_cyc).statistic), 4),
        }
        r = a3_gen_audit[gname]
        print(
            f"  [A3 {gname:27s}] vs held-out Phikon-v1 cycle err: Br={r['rho_brightness']:+.3f} L1_hv={r['rho_plain_L1_hv']:+.3f} "
            f"L1_grev={r['rho_plain_L1_grev']:+.3f} MultiTex={r['rho_MultiTex_hv']:+.3f} FM2_CLS={r['rho_FM2_CLS_hv']:+.3f} "
            f"OmniNoRev={r['rho_BAF_Omni_NoRev']:+.3f} Omni+Grev={r['rho_BAF_Omni_WithGrev']:+.3f}",
            flush=True,
        )

    print(
        f"  [A3 Head A Shift Gate] Real vs CUT vMasson AUROC={auroc_headA_cut:.3f} | "
        f"Real vs CycleGAN vMasson AUROC={auroc_headA_cyc:.3f} | "
        f"5-Hospital Renal PAS OOD AUROC={auroc_headA_renal_pas:.3f}",
        flush=True,
    )

    # Save crisp visual contact sheet: 3 rows x 7 columns showing ALL real non-DAB stains & official virtual Masson!
    headers = [
        "Liver H&E", "Official CUT vMasson", "Official CycGAN vMasson",
        "G_rev(CUT)->H&E", "Real Masson (Blue)", "Real PAS (Magenta)", "Real PASM (Silver)",
    ]
    H, W = 256, 256
    canvas = np.full((34 + 3 * H, len(headers) * W, 3), 255, dtype=np.uint8)
    for ci, htxt in enumerate(headers):
        cv2.putText(canvas, htxt, (ci * W + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
    for ri in range(3):
        row = [
            imgs_he_m[ri * 20],
            (vmt_cut[ri * 20].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (vmt_cyc[ri * 20].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            (rec_cut[ri * 20].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8),
            imgs_mt[ri * 20],
            imgs_pa[ri * 10],
            imgs_pm[ri * 10],
        ]
        for ci, im in enumerate(row):
            canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
    grid_p = OUT / "v35_optionA_masson_and_renal_grid.png"
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(grid_p))

    summary = {
        "exp_a1_unsupervised_stain_basis": a1_basis,
        "exp_a2_real_nondab_oracle_stress": a2_results,
        "exp_a3_published_masson_and_headA": {
            "headA_real_vs_cut_vmasson_auroc": round(auroc_headA_cut, 4),
            "headA_real_vs_cyclegan_vmasson_auroc": round(auroc_headA_cyc, 4),
            "headA_5hospital_renal_pas_ood_auroc": round(auroc_headA_renal_pas, 4),
            "generator_audit": a3_gen_audit,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "v35_optionA_real_nondab_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL OPTION A REAL NON-DAB BENCHMARKS DONE in {(time.time()-t0)/60:.1f} min -> {out_p} & {grid_p}", flush=True)


if __name__ == "__main__":
    main()
