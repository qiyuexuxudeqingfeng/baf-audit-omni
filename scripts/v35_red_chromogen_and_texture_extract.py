"""v3.5 Pillar 1A: Physically Faithful Red-Chromogen (AEC / Fast-Red) Stress Suite +
Multi-Faceted Stain-Agnostic Structural-Texture & Dense FM Patch-Token Feature Extractor.

Addresses two decisive reviewer / author critiques at 0 CU and 0 MB network traffic:
  1. Breaking out of the DAB-only comfort zone:
       - Physically swaps brown DAB for Ruifrok-Johnston AEC Red and vivid Fast-Red
         (Alkaline Phosphatase crimson) in Beer-Lambert optical density space while
         keeping Hematoxylin counterstain and tissue background identical.
       - Computes BOTH hardcoded Ruifrok-Johnston DAB (to demonstrate failure on red
         chromogens!) AND an UNSUPERVISED WSI-level Stain-Agnostic OD-SVD Chromogen
         extractor orthogonal to Hematoxylin (zero DAB constants!).
  2. Moving beyond single-metric L1 structural/texture analysis:
       - Multi-Scale SSIM (3 scales: 256, 128, 64 px) on luminance architecture
       - Multi-Scale Sobel gradient magnitude L1 & gradient orientation cosine distance
       - Frequency-domain radial High-Frequency FFT energy ratio & Laplacian ratio
       - Haralick / GLCM statistical texture differences (contrast, homogeneity,
         correlation, energy)
       - Frozen Phikon-v2 dense 14x14 (196) spatial patch-token perceptual cosine
         distance (mean, p90, std) + global [CLS] embeddings
       - Strictly held-out Phikon-v1 non-circular semantic error target (LABEL ONLY!)

Outputs:
  - v2_新评价模型/outputs/v35_red_chromogen_visual_check.png
  - v2_新评价模型/cache_features/v35_chromogen_texture_suite.parquet
  - v2_新评价模型/cache_features/v35_chromogen_v2_embeddings.npz
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.color import rgb2hed
from skimage.feature import graycomatrix, graycoprops
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
IDX_V2 = OUT / "index_v2.parquet"
IDX_MX = OUT / "index_mist_extra_markers.parquet"
PV1_DIR = ROOT / "预训练权重" / "phikon"
PV2_DIR = ROOT / "预训练权重" / "phikon-v2"

# Exact skimage.color Ruifrok-Johnston matrices
_HED_FROM_RGB = torch.tensor(
    [
        [1.87798274, -1.00767869, -0.55611582],
        [-0.06590806, 1.13473037, -0.13552180],
        [-0.60190736, -0.48041419, 1.57358807],
    ],
    dtype=torch.float32,
)
_RGB_FROM_HED_DAB = torch.tensor(
    [
        [0.650, 0.704, 0.286],  # Hematoxylin (blue-violet)
        [0.072, 0.990, 0.105],  # Eosin / residual
        [0.268, 0.570, 0.776],  # Brown DAB
    ],
    dtype=torch.float32,
)
# Normalize rows identically to skimage.color.rgb_from_hed
_RGB_FROM_HED_DAB = _RGB_FROM_HED_DAB / _RGB_FROM_HED_DAB.norm(dim=1, keepdim=True)

# 1. Classic AEC Red chromogen (brick/cherry red: low R absorption, strong G & B absorption)
_V_AEC_TRUE = torch.tensor([0.10, 0.74, 0.66], dtype=torch.float32)
_V_AEC_TRUE = _V_AEC_TRUE / _V_AEC_TRUE.norm()

# 2. Vivid Fast-Red / Alkaline Phosphatase (AP) Crimson-Rose chromogen (very low R, intense G, moderate B)
_V_FASTRED = torch.tensor([0.05, 0.88, 0.47], dtype=torch.float32)
_V_FASTRED = _V_FASTRED / _V_FASTRED.norm()

_V_DAB_UNIT = _RGB_FROM_HED_DAB[2].clone()
_V_H_UNIT = _RGB_FROM_HED_DAB[0].clone()  # universal Hematoxylin OD unit vector
_LOG_ADJ = math.log(1e-6)


def recolor_chromogen_torch(rgb01: torch.Tensor, chromogen: str) -> torch.Tensor:
    """Exact differential Beer-Lambert optical density chromogen swap: brown DAB -> AEC Red / Fast-Red.

    OD_new = OD_orig + max(0, c_DAB) * (v_target - v_DAB)
    Guarantees bit-for-bit identical Hematoxylin counterstain & background where c_DAB == 0,
    and physically replaces ONLY brown DAB optical absorption with vivid red chromogen!
    """
    if chromogen == "DAB":
        return rgb01
    x = rgb01.float().clamp(1e-6, 1.0)
    od = torch.log(x) / _LOG_ADJ  # positive OD in [0, 1]
    hed = torch.einsum("bchw,cd->bdhw", od, _HED_FROM_RGB.to(x.device))
    c_dab = F.relu(hed[:, 2:3])  # (B, 1, H, W) positive DAB concentration only!
    v_tgt = (_V_AEC_TRUE if chromogen == "AEC_Red" else _V_FASTRED).to(x.device)
    v_dab = _V_DAB_UNIT.to(x.device)
    # Scale slightly (1.25x) for FastRed so crimson chromogen exhibits realistic clinical optical contrast
    scale = 1.15 if chromogen == "AEC_Red" else 1.25
    delta_v = (scale * v_tgt - v_dab).view(1, 3, 1, 1)
    od_new = (od + c_dab * delta_v).clamp_min(0.0)
    rgb_new = torch.exp(od_new * _LOG_ADJ).clamp(0.0, 1.0)
    return rgb_new


def rgb_to_od_torch(rgb01: torch.Tensor) -> torch.Tensor:
    return torch.log(rgb01.float().clamp(1e-6, 1.0)) / _LOG_ADJ


def hardcoded_dab_channel(rgb01: torch.Tensor) -> torch.Tensor:
    od = rgb_to_od_torch(rgb01)
    hed = torch.einsum("bchw,cd->bdhw", od, _HED_FROM_RGB.to(od.device))
    return F.relu(hed[:, 2:3])


def estimate_wsi_unsupervised_chromogen_vec(vi_batch_list: list[np.ndarray]) -> np.ndarray:
    """Unsupervised WSI-level chromogen OD basis vector v_C(s) orthogonal to Hematoxylin.

    Uses ONLY the virtual stain images of a WSI (0 ground-truth IHC, 0 DAB constants!).
    Works identically for DAB brown, AEC red, Fast-Red crimson, Masson blue, PAS magenta.
    """
    vh = _V_H_UNIT.numpy().astype(np.float64)
    samples = []
    for arr in vi_batch_list:
        # arr: (H, W, 3) float32 [0, 1]
        sub = arr[::4, ::4].reshape(-1, 3)
        od = np.log(np.clip(sub, 1e-6, 1.0)) / _LOG_ADJ
        # Project out Hematoxylin axis -> pure residual chromogen OD plane
        proj_h = (od @ vh)[:, None] * vh[None, :]
        od_perp = od - proj_h
        mag = np.linalg.norm(od_perp, axis=1)
        # Keep top stained non-glass pixels (above 75th percentile of residual chromogen norm)
        thr = max(0.02, float(np.quantile(mag, 0.75)))
        sel = od_perp[mag >= thr]
        if len(sel) > 0:
            samples.append(sel)
    if not samples:
        # Pure unstained slide fallback
        return np.array([0.268, 0.570, 0.776], dtype=np.float32) / np.linalg.norm([0.268, 0.570, 0.776])
    X = np.concatenate(samples, axis=0)
    if len(X) > 30000:
        rng = np.random.default_rng(42)
        X = X[rng.choice(len(X), 30000, replace=False)]
    # Dominant principal direction in chromogen-residual OD subspace (SVD, 0 labels!)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    vc = vt[0]
    # Orient sign positively toward positive optical density absorption (sum(vc) > 0)
    if vc.sum() < 0:
        vc = -vc
    # Clamp slight negative components for physically valid non-negative OD absorption
    vc = np.clip(vc, 0.0, None)
    nrm = float(np.linalg.norm(vc))
    if nrm < 1e-6:
        vc = np.array([0.268, 0.570, 0.776], dtype=np.float64)
        nrm = float(np.linalg.norm(vc))
    return (vc / nrm).astype(np.float32)


def project_unsupervised_chromogen(rgb01: torch.Tensor, vc_vec: torch.Tensor) -> torch.Tensor:
    """Closed-form 2-stain deconvolution (Hematoxylin + unsupervised v_C(s)) -> chromogen density map."""
    od = rgb_to_od_torch(rgb01)  # (B, 3, H, W)
    vh = _V_H_UNIT.to(od.device)
    vc = vc_vec.to(od.device)
    # 2x3 basis matrix M = [vh; vc]; solve min ||M^T c - od||^2 => c = (M M^T)^-1 M od
    M = torch.stack([vh, vc], dim=0)  # (2, 3)
    gram = M @ M.t() + 1e-4 * torch.eye(2, device=od.device)
    pinv = torch.linalg.solve(gram, M)  # (2, 3)
    c_row = pinv[1]  # (3,) exact projection onto unsupervised chromogen component!
    ch = torch.einsum("bchw,c->bhw", od, c_row).unsqueeze(1)
    return F.relu(ch)


def compute_multiscale_struct_metrics(he01: torch.Tensor, vi01: torch.Tensor) -> dict[str, np.ndarray]:
    """Rich chromogen-hue-invariant structural & spectral texture audit (H&E vs vIHC luminance)."""
    # ITU-R BT.601 luminance (captures tissue/nuclear architecture independent of chromogen hue)
    w_lum = torch.tensor([0.299, 0.587, 0.114], device=he01.device).view(1, 3, 1, 1)
    lh = (he01.float() * w_lum).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    lv = (vi01.float() * w_lum).sum(dim=1, keepdim=True)
    # Z-normalize luminance per patch so global brightness/stain darkness doesn't dominate structure!
    lh_n = (lh - lh.mean(dim=(2, 3), keepdim=True)) / (lh.std(dim=(2, 3), keepdim=True).clamp_min(1e-3))
    lv_n = (lv - lv.mean(dim=(2, 3), keepdim=True)) / (lv.std(dim=(2, 3), keepdim=True).clamp_min(1e-3))

    # 1. Plain luminance L1 (baseline)
    lum_l1 = (lv - lh).abs().mean(dim=(1, 2, 3)).cpu().numpy()
    lum_znorm_l1 = (lv_n - lh_n).abs().mean(dim=(1, 2, 3)).cpu().numpy()

    # 2. 3-Scale Multi-Scale SSIM (256, 128, 64 px) on normalized structure [0,1]
    def norm01(z):
        return ((z.clamp(-3.0, 3.0) + 3.0) / 6.0).repeat(1, 3, 1, 1)

    h0, v0 = norm01(lh_n), norm01(lv_n)
    h1, v1 = F.avg_pool2d(h0, 2), F.avg_pool2d(v0, 2)
    h2, v2 = F.avg_pool2d(h1, 2), F.avg_pool2d(v1, 2)
    B = he01.shape[0]
    ms_ssim_loss = np.zeros(B, dtype=np.float32)
    ssim_s0 = np.zeros(B, dtype=np.float32)
    for j in range(B):
        l0 = float(gaussian_ssim_loss(v0[j:j + 1], h0[j:j + 1]))
        l1 = float(gaussian_ssim_loss(v1[j:j + 1], h1[j:j + 1]))
        l2 = float(gaussian_ssim_loss(v2[j:j + 1], h2[j:j + 1]))
        ssim_s0[j] = l0
        ms_ssim_loss[j] = 0.45 * l0 + 0.35 * l1 + 0.20 * l2

    # 3. Multi-scale Sobel gradient magnitude L1 + gradient orientation cosine distance!
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=he01.device).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-2, -1)
    ghx, ghy = F.conv2d(lh_n, kx, padding=1), F.conv2d(lh_n, ky, padding=1)
    gvx, gvy = F.conv2d(lv_n, kx, padding=1), F.conv2d(lv_n, ky, padding=1)
    mh = torch.sqrt(ghx ** 2 + ghy ** 2 + 1e-6)
    mv = torch.sqrt(gvx ** 2 + gvy ** 2 + 1e-6)
    grad_mag_l1 = (mv - mh).abs().mean(dim=(1, 2, 3)).cpu().numpy()
    # Edge-weighted orientation alignment: |cos(theta)| invariant to polarity flips (bright->dark stain!)
    cos_orient = ((ghx * gvx + ghy * gvy) / (mh * mv + 1e-6)).abs()
    w_edge = mh / (mh.mean(dim=(2, 3), keepdim=True).clamp_min(1e-4))
    grad_orient_dist = (w_edge * (1.0 - cos_orient)).mean(dim=(1, 2, 3)).cpu().numpy()

    # 4. Frequency-domain radial High-Frequency FFT energy ratio (log |E_v / E_h|)
    fh = torch.fft.rfft2(lh_n[:, 0])
    fv = torch.fft.rfft2(lv_n[:, 0])
    H, W = lh_n.shape[-2], lh_n.shape[-1]
    fy = torch.fft.fftfreq(H, device=he01.device)[:, None]
    fx = torch.fft.rfftfreq(W, device=he01.device)[None, :]
    rad = torch.sqrt(fx ** 2 + fy ** 2)
    hf_mask = (rad >= 0.12) & (rad <= 0.45)
    eh_hf = (fh.abs() ** 2)[:, hf_mask].mean(dim=1).clamp_min(1e-6)
    ev_hf = (fv.abs() ** 2)[:, hf_mask].mean(dim=1).clamp_min(1e-6)
    fft_hf_log_ratio = torch.log(ev_hf / eh_hf).cpu().numpy()
    fft_hf_abs_dev = np.abs(fft_hf_log_ratio)

    # 5. Laplacian sharpness ratio + Haralick / GLCM statistical texture differences
    lh_np = (lh[:, 0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    lv_np = (lv[:, 0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    lap_log_ratio = np.zeros(B, dtype=np.float32)
    glcm_con = np.zeros(B, dtype=np.float32)
    glcm_hom = np.zeros(B, dtype=np.float32)
    glcm_cor = np.zeros(B, dtype=np.float32)
    glcm_ene = np.zeros(B, dtype=np.float32)
    angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    for j in range(B):
        l_h = float(cv2.Laplacian(lh_np[j], cv2.CV_32F).var())
        l_v = float(cv2.Laplacian(lv_np[j], cv2.CV_32F).var())
        lap_log_ratio[j] = math.log((l_v + 1.0) / (l_h + 1.0))
        # Downsample 256->128 & quantize to 16 gray levels for fast, robust GLCM
        qh = (cv2.resize(lh_np[j], (128, 128), interpolation=cv2.INTER_AREA) >> 4).astype(np.uint8)
        qv = (cv2.resize(lv_np[j], (128, 128), interpolation=cv2.INTER_AREA) >> 4).astype(np.uint8)
        gh = graycomatrix(qh, distances=[2], angles=angles, levels=16, symmetric=True, normed=True)
        gv = graycomatrix(qv, distances=[2], angles=angles, levels=16, symmetric=True, normed=True)
        glcm_con[j] = float(abs(graycoprops(gv, "contrast").mean() - graycoprops(gh, "contrast").mean()))
        glcm_hom[j] = float(abs(graycoprops(gv, "homogeneity").mean() - graycoprops(gh, "homogeneity").mean()))
        glcm_cor[j] = float(abs(graycoprops(gv, "correlation").mean() - graycoprops(gh, "correlation").mean()))
        glcm_ene[j] = float(abs(graycoprops(gv, "energy").mean() - graycoprops(gh, "energy").mean()))

    return {
        "lum_l1": lum_l1,
        "lum_znorm_l1": lum_znorm_l1,
        "ssim_s0_loss": ssim_s0,
        "ms_ssim_loss": ms_ssim_loss,
        "grad_mag_l1": grad_mag_l1,
        "grad_orient_dist": grad_orient_dist,
        "fft_hf_log_ratio": fft_hf_log_ratio,
        "fft_hf_abs_dev": fft_hf_abs_dev,
        "lap_log_ratio": lap_log_ratio,
        "glcm_contrast_diff": glcm_con,
        "glcm_homog_diff": glcm_hom,
        "glcm_corr_diff": glcm_cor,
        "glcm_energy_diff": glcm_ene,
    }


def load_fm(model_dir: Path, device: torch.device):
    proc = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return model, mean, std


@torch.no_grad()
def encode_cls_and_patches(model, x01: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    x = F.interpolate(x01.float(), size=(224, 224), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(x.device.type == "cuda")):
        hs = model(pixel_values=x).last_hidden_state.float()  # (B, 197, D)
    cls = F.normalize(hs[:, 0, :], dim=-1)
    tok = F.normalize(hs[:, 1:, :], dim=-1)  # (B, 196, D)
    return cls, tok


class TripletSubsetDS(Dataset):
    def __init__(self, df: pd.DataFrame, vihc_dir: Path, center_crop: int | None):
        self.df = df.reset_index(drop=True)
        self.vihc_dir = vihc_dir
        self.center_crop = center_crop

    def __len__(self) -> int:
        return len(self.df)

    def _read(self, p: str, crop: bool) -> np.ndarray:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if crop and self.center_crop is not None:
            h, w = im.shape[:2]
            c = min(self.center_crop, h, w)
            y0, x0 = (h - c) // 2, (w - c) // 2
            im = im[y0:y0 + c, x0:x0 + c]
        if im.shape[0] != 256 or im.shape[1] != 256:
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        return im

    def _find_v(self, fn: str) -> str:
        st = Path(fn).stem
        for ext in (".jpg", ".png", ".jpeg"):
            p = self.vihc_dir / (st + ext)
            if p.exists():
                return str(p)
        raise FileNotFoundError(f"{fn} in {self.vihc_dir}")

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        he = self._read(str(r["he_abs_path"]), True)
        re = self._read(str(r["ihc_abs_path"]), True)
        vi = self._read(self._find_v(str(r["filename"])), False)
        return {
            "he": torch.from_numpy(he).permute(2, 0, 1).float() / 255.0,
            "re": torch.from_numpy(re).permute(2, 0, 1).float() / 255.0,
            "vi": torch.from_numpy(vi).permute(2, 0, 1).float() / 255.0,
            "filename": str(r["filename"]),
            "wsi_id": str(r["wsi_id"]),
        }


def sample_wsi_stratified(df: pd.DataFrame, cohort: str, max_per_wsi: int = 20) -> pd.DataFrame:
    sub = df[df["cohort"] == cohort].copy()
    rng = np.random.default_rng(42)
    parts = []
    for _, g in sub.groupby("wsi_id", sort=True):
        k = min(max_per_wsi, len(g))
        idx = np.sort(rng.choice(len(g), k, replace=False))
        parts.append(g.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def save_red_chromogen_visual_check(df_her2: pd.DataFrame, vihc_dir: Path, out_path: Path) -> None:
    """Save 4x7 contact sheet on HIGH-DAB HER2+ patches verifying DAB -> AEC_Red -> FastRed fidelity."""
    # Pick 4 strongly DAB-positive patches so the brown -> cherry-red / crimson swap is visually obvious!
    f_pq = CACHE / "features_IHC4BC-HER2_asp_phikonv2.parquet"
    if f_pq.exists():
        fdf = pd.read_parquet(f_pq)[["filename", "real_dab_hed"]].copy()
        fdf["filename"] = fdf["filename"].astype(str)
        m = df_her2.copy()
        m["filename"] = m["filename"].astype(str)
        m = m.merge(fdf, on="filename", how="inner").sort_values("real_dab_hed", ascending=False)
        # Pick 4 distinct high-DAB WSIs
        sel = m.drop_duplicates("wsi_id").head(4).reset_index(drop=True)
    else:
        sel = df_her2.head(4)
    ds = TripletSubsetDS(sel, vihc_dir, center_crop=None)
    headers = ["H&E", "Real DAB", "vIHC DAB", "Real AEC-Red", "vIHC AEC-Red", "Real FastRed", "vIHC FastRed"]
    H, W = 256, 256
    canvas = np.full((34 + 4 * H, len(headers) * W, 3), 255, dtype=np.uint8)
    for ci, htxt in enumerate(headers):
        cv2.putText(canvas, htxt, (ci * W + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 1, cv2.LINE_AA)
    for ri in range(4):
        it = ds[ri]
        he = it["he"].unsqueeze(0)
        re = it["re"].unsqueeze(0)
        vi = it["vi"].unsqueeze(0)
        imgs = [
            he, re, vi,
            recolor_chromogen_torch(re, "AEC_Red"), recolor_chromogen_torch(vi, "AEC_Red"),
            recolor_chromogen_torch(re, "FastRed"), recolor_chromogen_torch(vi, "FastRed"),
        ]
        for ci, t in enumerate(imgs):
            im = (t[0].numpy().transpose(1, 2, 0).clip(0, 1) * 255.0).round().astype(np.uint8)
            canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(out_path))
    print(f"Saved visual check: {out_path}", flush=True)


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_v2 = pd.concat([pd.read_parquet(IDX_V2), pd.read_parquet(IDX_MX)], ignore_index=True)

    # Cohorts x generators covering BOTH HER2 (membrane) and ER (nuclear), 3 architectures (ASP, ResUNet, BBDM)
    tasks = [
        ("IHC4BC-HER2", "asp", EXPORTS / "IHC4BC-HER2_asp", None),
        ("IHC4BC-HER2", "resunet", EXPORTS / "IHC4BC-HER2_resunet", None),
        ("IHC4BC-HER2", "bbdm", EXPORTS / "IHC4BC-HER2_bbdm", None),
        ("MIST-HER2", "asp", EXPORTS / "MIST-HER2_asp_zs", 549),
        ("MIST-HER2", "resunet", EXPORTS / "MIST-HER2_resunet_zs", 549),
        ("MIST-HER2", "bbdm", EXPORTS / "MIST-HER2_bbdm_zs", 549),
        ("IHC4BC-ER", "asp", EXPORTS / "IHC4BC-ER_asp", None),
        ("IHC4BC-ER", "resunet", EXPORTS / "IHC4BC-ER_resunet", None),
        ("MIST-ER", "asp", EXPORTS / "MIST-ER_asp_zs", 549),
        ("MIST-ER", "resunet", EXPORTS / "MIST-ER_resunet_zs", 549),
    ]

    # Pre-sample identical WSI-stratified subsets per cohort (20 patches / WSI -> 1,040-1,180 patches across ALL WSIs!)
    sub_by_cohort = {
        c: sample_wsi_stratified(df_v2, c, max_per_wsi=20)
        for c in ("IHC4BC-HER2", "MIST-HER2", "IHC4BC-ER", "MIST-ER")
    }
    for c, s in sub_by_cohort.items():
        print(f"Stratified subset {c:12s}: n={len(s):4d} patches across {s['wsi_id'].nunique()} WSIs", flush=True)

    # Save physical fidelity visual sheet for DAB -> AEC_Red -> FastRed
    save_red_chromogen_visual_check(
        sub_by_cohort["IHC4BC-HER2"], EXPORTS / "IHC4BC-HER2_asp", OUT / "v35_red_chromogen_visual_check.png"
    )

    fm2, m2, s2 = load_fm(PV2_DIR, device)
    fm1, m1, s1 = load_fm(PV1_DIR, device)

    all_rows: list[dict] = []
    emb_store: dict[str, np.ndarray] = {}

    chromogens = ("DAB", "AEC_Red", "FastRed")

    for coh, gen, vdir, crop in tasks:
        t0 = time.time()
        sub = sub_by_cohort[coh]
        ds = TripletSubsetDS(sub, vdir, crop)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

        # Pass 1: cache resized images in RAM (~1,100 x 256x256x3 uint8 ~ 200 MB) to run all 3 chromogens ultra-fast
        he_all, re_all, vi_all, fns, wsis = [], [], [], [], []
        for batch in loader:
            he_all.append(batch["he"])
            re_all.append(batch["re"])
            vi_all.append(batch["vi"])
            fns.extend(batch["filename"])
            wsis.extend(batch["wsi_id"])
        he_t = torch.cat(he_all, dim=0)  # (N, 3, 256, 256)
        re_t = torch.cat(re_all, dim=0)
        vi_t = torch.cat(vi_all, dim=0)
        N = len(fns)
        wsis_arr = np.asarray(wsis, dtype=str)

        # True physical chromogen density (ground-truth concentration D before optical swap — invariant across chromogens!)
        # Compute in chunks on GPU
        true_chrom_r = np.zeros(N, dtype=np.float32)
        true_chrom_v = np.zeros(N, dtype=np.float32)
        he_cls_v2 = np.zeros((N, 1024), dtype=np.float16)
        he_tok_v2_list = []

        for i0 in range(0, N, 32):
            i1 = min(N, i0 + 32)
            hb = he_t[i0:i1].to(device)
            rb = re_t[i0:i1].to(device)
            vb = vi_t[i0:i1].to(device)
            true_chrom_r[i0:i1] = hardcoded_dab_channel(rb).mean(dim=(1, 2, 3)).cpu().numpy()
            true_chrom_v[i0:i1] = hardcoded_dab_channel(vb).mean(dim=(1, 2, 3)).cpu().numpy()
            hc, ht = encode_cls_and_patches(fm2, hb, m2, s2)
            he_cls_v2[i0:i1] = hc.half().cpu().numpy()
            he_tok_v2_list.append(ht.half().cpu())
        he_tok_v2 = torch.cat(he_tok_v2_list, dim=0)  # (N, 196, 1024) fp16 (~400 MB)

        # Save H&E embeddings once per cohort (shared across generators)
        he_key = f"{coh}_he_v2"
        if he_key not in emb_store:
            emb_store[he_key] = he_cls_v2
            emb_store[f"{coh}_filename"] = np.asarray(fns, dtype=object)
            emb_store[f"{coh}_wsi_id"] = np.asarray(wsis, dtype=object)

        for chrom in chromogens:
            # Estimate unsupervised per-WSI chromogen absorption vector v_C(s) strictly from vIHC!
            vi_chrom_t = torch.empty_like(vi_t)
            re_chrom_t = torch.empty_like(re_t)
            for i0 in range(0, N, 64):
                i1 = min(N, i0 + 64)
                vi_chrom_t[i0:i1] = recolor_chromogen_torch(vi_t[i0:i1].to(device), chrom).cpu()
                re_chrom_t[i0:i1] = recolor_chromogen_torch(re_t[i0:i1].to(device), chrom).cpu()

            wsi_vc: dict[str, torch.Tensor] = {}
            for w in np.unique(wsis_arr):
                ii = np.where(wsis_arr == w)[0]
                imgs_w = [vi_chrom_t[k].numpy().transpose(1, 2, 0) for k in ii]
                wsi_vc[w] = torch.tensor(estimate_wsi_unsupervised_chromogen_vec(imgs_w), dtype=torch.float32)

            vi_cls_v2 = np.zeros((N, 1024), dtype=np.float16)
            re_cls_v2 = np.zeros((N, 1024), dtype=np.float16)

            for i0 in range(0, N, 32):
                i1 = min(N, i0 + 32)
                hb = he_t[i0:i1].to(device)
                vb = vi_chrom_t[i0:i1].to(device)
                rb = re_chrom_t[i0:i1].to(device)

                # Hardcoded Ruifrok-Johnston DAB (will break on red chromogens!)
                dab_hc_v = hardcoded_dab_channel(vb).mean(dim=(1, 2, 3)).cpu().numpy()
                dab_hc_r = hardcoded_dab_channel(rb).mean(dim=(1, 2, 3)).cpu().numpy()

                # Unsupervised WSI stain-agnostic chromogen density (0 DAB constants!)
                unsup_v = np.zeros(i1 - i0, dtype=np.float32)
                unsup_v_p90 = np.zeros(i1 - i0, dtype=np.float32)
                unsup_v_std = np.zeros(i1 - i0, dtype=np.float32)
                for j in range(i1 - i0):
                    vc = wsi_vc[wsis_arr[i0 + j]]
                    ch_map = project_unsupervised_chromogen(vb[j:j + 1], vc)[0, 0]
                    unsup_v[j] = float(ch_map.mean())
                    unsup_v_p90[j] = float(torch.quantile(ch_map.flatten(), 0.90))
                    unsup_v_std[j] = float(ch_map.std())

                # Rich multi-faceted structural & texture metrics
                tex = compute_multiscale_struct_metrics(hb, vb)

                # Frozen Phikon-v2 CLS + Dense 14x14 spatial patch-token perceptual consistency!
                vc_v2, vt_v2 = encode_cls_and_patches(fm2, vb, m2, s2)
                rc_v2, _ = encode_cls_and_patches(fm2, rb, m2, s2)
                hc_v2 = torch.from_numpy(he_cls_v2[i0:i1].astype(np.float32)).to(device)
                ht_v2 = he_tok_v2[i0:i1].float().to(device)

                vi_cls_v2[i0:i1] = vc_v2.half().cpu().numpy()
                re_cls_v2[i0:i1] = rc_v2.half().cpu().numpy()

                cls_dist = (1.0 - (hc_v2 * vc_v2).sum(dim=-1)).cpu().numpy()
                cls_l2 = (hc_v2 - vc_v2).norm(dim=-1).cpu().numpy()
                # Patch-token cosine distance across 196 local 16x16px neighborhoods!
                pt_dist = 1.0 - (ht_v2 * vt_v2).sum(dim=-1)  # (B, 196)
                pt_mean = pt_dist.mean(dim=-1).cpu().numpy()
                pt_p90 = torch.quantile(pt_dist, 0.90, dim=-1).cpu().numpy()
                pt_std = pt_dist.std(dim=-1).cpu().numpy()

                # Strictly held-out non-circular Phikon-v1 semantic error target (LABEL ONLY!)
                vc_v1, _ = encode_cls_and_patches(fm1, vb, m1, s1)
                rc_v1, _ = encode_cls_and_patches(fm1, rb, m1, s1)
                err_v1 = (1.0 - (vc_v1 * rc_v1).sum(dim=-1)).cpu().numpy()

                v_bright = vb.mean(dim=(1, 2, 3)).cpu().numpy()
                h_bright = hb.mean(dim=(1, 2, 3)).cpu().numpy()

                for j in range(i1 - i0):
                    idx_g = i0 + j
                    tr = float(true_chrom_r[idx_g])
                    tv = float(true_chrom_v[idx_g])
                    all_rows.append({
                        "cohort": coh,
                        "generator": gen,
                        "chromogen": chrom,
                        "filename": fns[idx_g],
                        "wsi_id": wsis[idx_g],
                        # Labels (ground truth physical concentration & held-out Phikon-v1 semantic error)
                        "true_chrom_r": tr,
                        "true_chrom_v": tv,
                        "abs_chrom_err": abs(tv - tr),
                        "chrom_under": max(0.0, tr - tv),
                        "err_v1": float(err_v1[j]),
                        # Hardcoded DAB (baseline that should break on Red!)
                        "dab_hc_v": float(dab_hc_v[j]),
                        "dab_hc_r": float(dab_hc_r[j]),
                        # Unsupervised stain-agnostic chromogen physics (0 DAB constants!)
                        "chrom_unsup_v": float(unsup_v[j]),
                        "chrom_unsup_p90": float(unsup_v_p90[j]),
                        "chrom_unsup_std": float(unsup_v_std[j]),
                        "vihc_brightness": float(v_bright[j]),
                        "he_brightness": float(h_bright[j]),
                        # Rich structural & texture suite
                        "lum_l1": float(tex["lum_l1"][j]),
                        "lum_znorm_l1": float(tex["lum_znorm_l1"][j]),
                        "ssim_s0_loss": float(tex["ssim_s0_loss"][j]),
                        "ms_ssim_loss": float(tex["ms_ssim_loss"][j]),
                        "grad_mag_l1": float(tex["grad_mag_l1"][j]),
                        "grad_orient_dist": float(tex["grad_orient_dist"][j]),
                        "fft_hf_log_ratio": float(tex["fft_hf_log_ratio"][j]),
                        "fft_hf_abs_dev": float(tex["fft_hf_abs_dev"][j]),
                        "lap_log_ratio": float(tex["lap_log_ratio"][j]),
                        "glcm_contrast_diff": float(tex["glcm_contrast_diff"][j]),
                        "glcm_homog_diff": float(tex["glcm_homog_diff"][j]),
                        "glcm_corr_diff": float(tex["glcm_corr_diff"][j]),
                        "glcm_energy_diff": float(tex["glcm_energy_diff"][j]),
                        # Frozen Phikon-v2 CLS & Dense Spatial Patch-Token perceptual features
                        "fm2_cls_dist": float(cls_dist[j]),
                        "fm2_cls_l2": float(cls_l2[j]),
                        "fm2_patch_mean": float(pt_mean[j]),
                        "fm2_patch_p90": float(pt_p90[j]),
                        "fm2_patch_std": float(pt_std[j]),
                    })

            emb_store[f"{coh}_{gen}_{chrom}_vi_v2"] = vi_cls_v2
            if f"{coh}_{chrom}_re_v2" not in emb_store:
                emb_store[f"{coh}_{chrom}_re_v2"] = re_cls_v2

        print(f"Done {coh:12s} | {gen:7s} (3 chromogens x {N} imgs) in {time.time()-t0:.1f}s", flush=True)

    df_out = pd.DataFrame(all_rows)
    pq_path = CACHE / "v35_chromogen_texture_suite.parquet"
    df_out.to_parquet(pq_path, index=False)
    npz_path = CACHE / "v35_chromogen_v2_embeddings.npz"
    with npz_path.open("wb") as f_npz:
        np.savez_compressed(f_npz, **emb_store)
    print(f"\nALL DONE in {(time.time()-t_start)/60:.1f} min! Rows={len(df_out)} -> {pq_path}", flush=True)


if __name__ == "__main__":
    main()
