"""100% Offline Local RTX 4060 Ti Full Benchmark of 2025 Latent Diffusion SOTA `HistDiST`:
  - Paper: Großkopf et al. (2025), "HistDiST: Histopathological Diffusion-based Stain Transfer" (arXiv:2505.06793)
  - Architecture: Fine-tuned Stable Diffusion v1.5 UNet (8-ch) + frozen SD1.5 VAE + frozen Owkin Phikon-v1
    cross-attention conditioning + Zero-SNR v-prediction + DDIM Inversion + stochastic eta-cosine denoising.
  - Checkpoint: Official `BCI_HER2` pipeline (100% local_files_only=True, 0 network traffic).

Evaluates on EXACT matched splits across ALL THREE breast HER2 cohorts at native 512x512 SD1.5 resolution:
  1. Official BCI-HER2 test (n=977, 0/1+/2+/3+ clinical grades):
       - Standard 5-fold Stratified CV + K=25 morphological slide-proxy GroupKFold across ALL 3 FMs
       - Pixel-space Reinhard LAB & Macenko OD stain-normalization control
  2. IHC4BC-HER2 (n=2,526, ALL 52 WSIs, exact matched index with v4_rebuttal & PSPStain!):
       - All 3 frozen FMs (Phikon-v1, Phikon-v2, Midnight-12k): own AUROC, raw v->r, CORAL, Procrustes, Ridge
       - Pixel-space Reinhard LAB & Macenko OD stain-normalization control
       - Non-circular BAF-Omni-ZeroTrain within-slide risk auditing
  3. External MIST-HER2 (n=954, 61 WSIs, FOV-matched 549->512->256):
       - 3-FM cosine similarity, SSIM, DAB MAE/r/within-slide rho, Laplacian sharpness
       - Non-circular BAF-Omni-ZeroTrain within-slide risk auditing
       - BONUS: K=3 stochastic eta-cosine epistemic uncertainty on a stratified 305-patch (5/WSI) MIST subset!

Saves:
  - Reusable 3-FM `.npz` caches (`embeddings_{IHC4BC-HER2,BCI-test,MIST-HER2}_histdist_bci_{phikonv1,phikonv2,midnight}.npz`)
  - Visual comparison strip (`outputs/histdist_2025_ldm_samples.png`)
  - Complete JSON (`outputs/external_histdist_2025_ldm_benchmark.json`)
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
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMInverseScheduler, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, CLIPTextModel, CLIPTokenizer, ViTModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.eval_external_sota_baselines import (  # noqa: E402
    compute_baf_omni_zerotrain,
    compute_image_metrics,
    read_rgb,
)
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
from v2_新评价模型.src.generators.nucdab_bbdm import rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
MODEL_DIR = ROOT / "预训练权重" / "external_sota" / "HistDiST_BCI_HER2"
PHIKON_DIR = ROOT / "预训练权重" / "phikon"
IDX_V2 = OUT / "index_v2.parquet"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"


class HistDiSTRunner:
    def __init__(self, device: torch.device, steps: int = 20):
        self.device = device
        self.dtype = torch.bfloat16
        self.steps = steps
        self.vae = AutoencoderKL.from_pretrained(str(MODEL_DIR), subfolder="vae", local_files_only=True, torch_dtype=self.dtype).to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(str(MODEL_DIR), subfolder="unet", local_files_only=True, torch_dtype=self.dtype).to(device).eval()
        tok = CLIPTokenizer.from_pretrained(str(MODEL_DIR), subfolder="tokenizer", local_files_only=True)
        txt_enc = CLIPTextModel.from_pretrained(str(MODEL_DIR), subfolder="text_encoder", local_files_only=True, torch_dtype=self.dtype).to(device).eval()
        with torch.no_grad():
            ids = tok(["H&E"], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
            self.he_prompt_1 = txt_enc(ids)[0].to(dtype=self.dtype)
        del txt_enc, tok
        self.phikon = ViTModel.from_pretrained(str(PHIKON_DIR), add_pooling_layer=False, local_files_only=True, torch_dtype=self.dtype).to(device).eval()
        proc = AutoImageProcessor.from_pretrained(str(PHIKON_DIR), local_files_only=True)
        self.p_mu = torch.tensor(proc.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.p_sd = torch.tensor(proc.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        self.inv_sch = DDIMInverseScheduler.from_pretrained(
            str(MODEL_DIR), subfolder="scheduler", local_files_only=True,
            prediction_type="v_prediction", timestep_spacing="trailing", rescale_betas_zero_snr=True,
        )
        self.tr_sch = DDIMScheduler.from_pretrained(
            str(MODEL_DIR), subfolder="scheduler", local_files_only=True,
            prediction_type="v_prediction", timestep_spacing="trailing", rescale_betas_zero_snr=True,
        )

    @torch.no_grad()
    def translate_batch(self, x_01_gpu: torch.Tensor, seed: int = 42) -> torch.Tensor:
        """x_01_gpu: (B, 3, 512, 512) float in [0, 1] -> returns CPU float32 (B, 3, 256, 256) in [0, 1]."""
        B = x_01_gpu.shape[0]
        enc = self.vae.encode((x_01_gpu * 2.0 - 1.0).to(dtype=self.dtype))
        he_image_embeds = enc.latent_dist.mode()
        latents = 0.18215 * he_image_embeds.clone()
        enc_inv = self.he_prompt_1.expand(B, -1, -1)

        # Fast GPU Phikon preprocessing (exact bilinear 224x224 + ImageNet norm!)
        p_in = ((F.interpolate(x_01_gpu.float(), size=(224, 224), mode="bilinear", align_corners=False) - self.p_mu) / self.p_sd).to(dtype=self.dtype)
        phikon_emb = self.phikon(pixel_values=p_in).last_hidden_state.to(dtype=self.dtype)

        self.inv_sch.set_timesteps(self.steps, device=self.device)
        zeros = torch.zeros_like(latents)
        for i in range(self.steps):
            t_cur = self.inv_sch.timesteps[i]
            lat_in = self.inv_sch.scale_model_input(latents, t_cur)
            out = self.unet(torch.cat([lat_in, zeros], dim=1), t_cur, encoder_hidden_states=enc_inv).sample
            t_next = min(int(t_cur) - self.inv_sch.config.num_train_timesteps // self.inv_sch.num_inference_steps,
                         self.inv_sch.config.num_train_timesteps - 1)
            a_next = self.inv_sch.alphas_cumprod[t_next] if t_next >= 0 else self.inv_sch.initial_alpha_cumprod
            a_cur = self.inv_sch.alphas_cumprod[t_cur]
            b_next = 1.0 - a_next
            pred_x0 = (a_next ** 0.5) * latents - (b_next ** 0.5) * out
            pred_eps = (a_next ** 0.5) * out + (b_next ** 0.5) * latents
            latents = ((a_cur ** 0.5) * pred_x0 + ((1.0 - a_cur) ** 0.5) * pred_eps).to(dtype=self.dtype)

        latents = (latents - latents.mean(dim=(2, 3), keepdim=True)) / (latents.std(dim=(2, 3), keepdim=True) + 1e-6)
        return self.denoise_from_inverted(latents, he_image_embeds, phikon_emb, seed=seed)

    @torch.no_grad()
    def denoise_from_inverted(self, latents_inv: torch.Tensor, he_image_embeds: torch.Tensor, phikon_emb: torch.Tensor, seed: int = 42) -> torch.Tensor:
        g = torch.Generator(device=self.device).manual_seed(seed)
        self.tr_sch.set_timesteps(self.steps, device=self.device)
        lat_tr = latents_inv.clone()
        for i in range(self.steps):
            t_n = self.tr_sch.timesteps[i]
            lat_in = self.tr_sch.scale_model_input(lat_tr, t_n)
            noise_pred = self.unet(torch.cat([lat_in, he_image_embeds], dim=1), t_n, encoder_hidden_states=phikon_emb).sample
            x_frac = float(i) / max(1, self.steps - 1)
            eta = max(0.0, min(1.0, 0.6 - 0.4 * math.cos(math.pi * x_frac)))
            lat_tr = self.tr_sch.step(noise_pred, t_n, lat_tr, eta=eta, generator=g).prev_sample.to(dtype=self.dtype)

        dec = self.vae.decode(lat_tr / 0.18215).sample
        out = ((dec.float() * 0.5) + 0.5).clamp(0.0, 1.0)
        if out.shape[-1] != 256:
            out = F.interpolate(out, size=(256, 256), mode="area")
        return out.cpu()


@torch.no_grad()
def run_cohort(runner: HistDiSTRunner, paths: list[Path], crop: int | None, run_sz: int, bs: int, label: str) -> torch.Tensor:
    out_chunks = []
    n = len(paths)
    t0 = time.time()
    for i0 in range(0, n, bs):
        bpaths = paths[i0:min(n, i0 + bs)]
        imgs = [read_rgb(p, crop=crop, size=run_sz) for p in bpaths]
        xb = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs], 0).to(runner.device, non_blocking=True)
        out_chunks.append(runner.translate_batch(xb, seed=4200 + i0))
        done = min(n, i0 + bs)
        if (i0 // bs + 1) % 15 == 0 or done == n:
            dt = time.time() - t0
            print(f"  [{label}] {done}/{n} ({dt:.1f}s, {dt/done:.2f}s/img)", flush=True)
    return torch.cat(out_chunks, 0)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(IDX_V2)

    # 1. BCI-HER2 test (n=977)
    z_bci_ref = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    bci_fns = [str(f) for f in z_bci_ref["filename"]]
    bci_y = z_bci_ref["score_int"].astype(int)
    bci_he_paths, bci_gt_paths = [], []
    for fn in bci_fns:
        p_he = BCI_DIR / "HE" / "test" / fn
        if not p_he.exists():
            p_he = next((BCI_DIR / "HE").rglob(fn))
        bci_he_paths.append(p_he)
        bci_gt_paths.append(Path(str(p_he).replace("\\HE\\", "\\IHC\\")))
    bci_he_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in bci_he_paths], 0)
    bci_gt_cpu = torch.stack([torch.from_numpy(read_rgb(p, None, 256)).permute(2, 0, 1).float() / 255.0 for p in bci_gt_paths], 0)
    bci_real_u8 = [(bci_gt_cpu[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(bci_fns))]

    # 2. MIST-HER2 external (n=954, 61 WSIs)
    z_mist_ref = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    mist_fns = [str(f) for f in z_mist_ref["filename"]]
    mist_wsi = z_mist_ref["wsi_id"].astype(str)
    idx_m = idx[idx["cohort"] == "MIST-HER2"].set_index("filename")
    mist_he_paths = [Path(str(idx_m.loc[fn, "he_abs_path"])) for fn in mist_fns]
    mist_gt_paths = [Path(str(idx_m.loc[fn, "ihc_abs_path"])) for fn in mist_fns]
    mist_he_cpu = torch.stack([torch.from_numpy(read_rgb(p, 549, 256)).permute(2, 0, 1).float() / 255.0 for p in mist_he_paths], 0)
    mist_gt_cpu = torch.stack([torch.from_numpy(read_rgb(p, 549, 256)).permute(2, 0, 1).float() / 255.0 for p in mist_gt_paths], 0)

    # 3. IHC4BC-HER2 exact matched (n=2,526, 52 WSIs)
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

    print("=== Initializing HistDiST BCI_HER2 (2025 SD1.5+Phikon LDM, steps=20, bf16) ===", flush=True)
    runner = HistDiSTRunner(device=device, steps=20)

    # BCI & MIST have >=512px source images -> run at native 512px (bs=8);
    # IHC4BC tiles are native 256x256 -> run at 256px (bs=16, exact native resolution without bicubic blur, 3.5x faster!)
    print("\n=== 1/4: HistDiST Inference on BCI-HER2 (n=977, 512px) ===", flush=True)
    pred_bci = run_cohort(runner, bci_he_paths, crop=None, run_sz=512, bs=8, label="BCI-977")

    print("\n=== 2/4: HistDiST Inference on MIST-HER2 (n=954, 549->512px) ===", flush=True)
    pred_mist = run_cohort(runner, mist_he_paths, crop=549, run_sz=512, bs=8, label="MIST-954")

    print("\n=== 3/4: HistDiST Inference on IHC4BC-HER2 (n=2,526, native 256px) ===", flush=True)
    pred_ihc = run_cohort(runner, ihc_he_paths, crop=None, run_sz=256, bs=16, label="IHC4BC-2526")

    # 4/4: Stochastic eta-cosine epistemic uncertainty (K=3 forward draws from shared DDIM inversion!) on MIST-HER2 (6 patches/WSI = ~366 patches!)
    print("\n=== 4/4: HistDiST Stochastic Eta-Cosine Epistemic Uncertainty (K=3 draws on MIST-HER2) ===", flush=True)
    unc_indices = []
    for w in np.unique(mist_wsi):
        w_idx = np.where(mist_wsi == w)[0][:6]
        unc_indices.extend(w_idx.tolist())
    unc_indices = sorted(unc_indices)
    dab_stds, pix_stds = [], []
    for i0 in range(0, len(unc_indices), 8):
        sub_idx = unc_indices[i0:min(len(unc_indices), i0 + 8)]
        imgs = [read_rgb(mist_he_paths[j], crop=549, size=512) for j in sub_idx]
        xb = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in imgs], 0).to(device)
        with torch.no_grad():
            B = xb.shape[0]
            enc = runner.vae.encode((xb * 2.0 - 1.0).to(dtype=runner.dtype))
            he_emb = enc.latent_dist.mode()
            lat = 0.18215 * he_emb.clone()
            enc_inv = runner.he_prompt_1.expand(B, -1, -1)
            p_in = ((F.interpolate(xb.float(), size=(224, 224), mode="bilinear", align_corners=False) - runner.p_mu) / runner.p_sd).to(dtype=runner.dtype)
            phk_emb = runner.phikon(pixel_values=p_in).last_hidden_state.to(dtype=runner.dtype)
            runner.inv_sch.set_timesteps(runner.steps, device=device)
            zeros = torch.zeros_like(lat)
            for i in range(runner.steps):
                t_cur = runner.inv_sch.timesteps[i]
                out = runner.unet(torch.cat([runner.inv_sch.scale_model_input(lat, t_cur), zeros], dim=1), t_cur, encoder_hidden_states=enc_inv).sample
                t_next = min(int(t_cur) - runner.inv_sch.config.num_train_timesteps // runner.inv_sch.num_inference_steps, runner.inv_sch.config.num_train_timesteps - 1)
                a_next = runner.inv_sch.alphas_cumprod[t_next] if t_next >= 0 else runner.inv_sch.initial_alpha_cumprod
                a_cur = runner.inv_sch.alphas_cumprod[t_cur]
                b_next = 1.0 - a_next
                pred_x0 = (a_next ** 0.5) * lat - (b_next ** 0.5) * out
                pred_eps = (a_next ** 0.5) * out + (b_next ** 0.5) * lat
                lat = ((a_cur ** 0.5) * pred_x0 + ((1.0 - a_cur) ** 0.5) * pred_eps).to(dtype=runner.dtype)
            lat = (lat - lat.mean(dim=(2, 3), keepdim=True)) / (lat.std(dim=(2, 3), keepdim=True) + 1e-6)
            draws = [runner.denoise_from_inverted(lat, he_emb, phk_emb, seed=9000 + i0 * 10 + k) for k in range(3)]
        st = torch.stack(draws, 0)
        d_st = torch.stack([rgb_to_hed_torch(d)[:, 2] for d in draws], 0)
        dab_stds.extend(d_st.std(0, unbiased=False).mean(dim=(1, 2)).numpy().tolist())
        pix_stds.extend(st.std(0, unbiased=False).mean(dim=(1, 2, 3)).numpy().tolist())
    dab_stds = np.asarray(dab_stds, np.float32)
    pix_stds = np.asarray(pix_stds, np.float32)

    del runner
    torch.cuda.empty_cache()

    # Save visual sample grid (4 BCI + 4 IHC4BC + 4 MIST: [H&E | Real IHC | HistDiST 2025 LDM])
    canvas = Image.new("RGB", (256 * 6, 256 * 6), (255, 255, 255))
    blocks = [
        (bci_he_cpu, bci_gt_cpu, pred_bci, [0, 1, 2, 10]),
        (ihc_he_cpu, ihc_gt_cpu, pred_ihc, [25, 420, 1180, 2150]),
        (mist_he_cpu, mist_gt_cpu, pred_mist, [5, 80, 240, 510]),
    ]
    for bi, (th, tg, tp, idxs) in enumerate(blocks):
        for si, idx_s in enumerate(idxs):
            r = bi * 2 + (si // 2)
            c_off = (si % 2) * 3
            for ci, tens in enumerate([th[idx_s], tg[idx_s], tp[idx_s]]):
                im = (tens.numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                canvas.paste(Image.fromarray(im), ((c_off + ci) * 256, r * 256))
    canvas.save(OUT / "histdist_2025_ldm_samples.png")

    # Image metrics
    img_metrics = {
        "bci": {k: v for k, v in compute_image_metrics(pred_bci, bci_gt_cpu, np.array(["bci"] * len(bci_fns))).items() if not k.startswith("_")},
        "ihc4bc": {k: v for k, v in compute_image_metrics(pred_ihc, ihc_gt_cpu, ihc_wsi).items() if not k.startswith("_")},
        "mist": {k: v for k, v in compute_image_metrics(pred_mist, mist_gt_cpu, mist_wsi).items() if not k.startswith("_")},
    }
    print("Image metrics:", json.dumps(img_metrics, indent=2), flush=True)

    # Pixel stain normalization tensors (Reinhard LAB & Macenko OD)
    ihc_gu8 = [(pred_ihc[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(ihc_fns))]
    ihc_rein = torch.zeros_like(ihc_gt_cpu)
    ihc_mac = torch.zeros_like(ihc_gt_cpu)
    for f in (0, 1):
        tr_idx = np.where(ihc_folds != f)[0]
        te_idx = np.where(ihc_folds == f)[0]
        ref_tr = [ihc_real_u8[i] for i in tr_idx[::3]]
        rmu, rsd = fit_reinhard_stats(ref_tr)
        mM, mp99 = fit_macenko_basis(ref_tr)
        ihc_rein[te_idx] = apply_reinhard_dataset([ihc_gu8[i] for i in te_idx], rmu, rsd)
        ihc_mac[te_idx] = apply_macenko_dataset([ihc_gu8[i] for i in te_idx], mM, mp99)

    bci_rmu, bci_rsd = fit_reinhard_stats(bci_real_u8[::2])
    bci_mM, bci_mp99 = fit_macenko_basis(bci_real_u8[::2])
    bci_gu8 = [(pred_bci[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8) for i in range(len(bci_fns))]
    bci_rein = apply_reinhard_dataset(bci_gu8, bci_rmu, bci_rsd)
    bci_mac = apply_macenko_dataset(bci_gu8, bci_mM, bci_mp99)

    bci_cl_ids = KMeans(n_clusters=25, random_state=42, n_init=10).fit_predict(l2_norm(z_bci_ref["phikonv2_he"].astype(np.float32)))
    gkf = GroupKFold(n_splits=5)

    # 3-FM Encoding & Manifold Alignment / Pixel-Norm / Cluster-CV Evaluation
    ihc_3fm, bci_3fm, bci_cl_3fm, mist_3fm = {}, {}, {}, {}
    pix_ihc, pix_bci = {}, {}
    embs_ihc, embs_mist = {}, {}

    for fm_tag, fm_dir, is_mid in FM_SPECS:
        fm, mu, sd = load_fm(fm_dir, is_mid, device)
        z_ihc = np.load(CACHE / f"embeddings_IHC4BC-HER2_nucdab_v4_{fm_tag}.npz", allow_pickle=True)
        ihc_re, ihc_he = z_ihc["real_emb"].astype(np.float32), z_ihc["he_emb"].astype(np.float32)
        bci_re = l2_norm(z_bci_ref[f"{fm_tag}_real"].astype(np.float32))
        z_mist = np.load(CACHE / f"embeddings_MIST-HER2_nucdab_v4_{fm_tag}.npz", allow_pickle=True)
        mist_re, mist_he = z_mist["real_emb"].astype(np.float32), z_mist["he_emb"].astype(np.float32)

        vi_ihc = encode_tensor(fm, pred_ihc, mu, sd, device, bs=32, is_mid=is_mid)
        vi_bci = encode_tensor(fm, pred_bci, mu, sd, device, bs=32, is_mid=is_mid)
        vi_mist = encode_tensor(fm, pred_mist, mu, sd, device, bs=32, is_mid=is_mid)
        embs_ihc[fm_tag] = vi_ihc
        embs_mist[fm_tag] = vi_mist

        np.savez_compressed(CACHE / f"embeddings_IHC4BC-HER2_histdist_bci_{fm_tag}.npz",
                            vihc_emb=vi_ihc, real_emb=ihc_re, he_emb=ihc_he,
                            filename=np.asarray(ihc_fns), wsi_id=ihc_wsi, patient_id=ihc_pat, oof_fold=ihc_folds, label=ihc_y)
        np.savez_compressed(CACHE / f"embeddings_BCI-test_histdist_bci_{fm_tag}.npz",
                            vihc_emb=vi_bci, real_emb=bci_re, filename=np.asarray(bci_fns), score_int=bci_y)
        np.savez_compressed(CACHE / f"embeddings_MIST-HER2_histdist_bci_{fm_tag}.npz",
                            vihc_emb=vi_mist, real_emb=mist_re, he_emb=mist_he, filename=np.asarray(mist_fns), wsi_id=mist_wsi)

        rec = ihc4bc_manifold_remediation(vi_ihc, ihc_re, ihc_he, ihc_folds, ihc_y, ihc_pat)
        ihc_3fm[fm_tag] = rec
        brec = eval_bci_boot(bci_re, vi_bci, bci_y, n_boot=2000)
        bci_3fm[fm_tag] = brec
        mist_3fm[fm_tag] = {
            "cos_vihc_real": round(float((vi_mist * mist_re).sum(1).mean()), 4),
            "cos_he_vihc": round(float((vi_mist * mist_he).sum(1).mean()), 4),
        }

        # BCI K=25 cluster CV
        p_own_c = np.zeros(len(bci_y), int)
        p_v2r_c = np.zeros(len(bci_y), int)
        for tr, te in gkf.split(bci_re, bci_y, groups=bci_cl_ids):
            sr = StandardScaler().fit(bci_re[tr])
            cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(bci_re[tr]), bci_y[tr])
            p_v2r_c[te] = cr.predict(sr.transform(vi_bci[te]))
            sg = StandardScaler().fit(vi_bci[tr])
            cg = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sg.transform(vi_bci[tr]), bci_y[tr])
            p_own_c[te] = cg.predict(sg.transform(vi_bci[te]))
        bci_cl_3fm[fm_tag] = {
            "cluster_cv_own_qwk": round(float(cohen_kappa_score(bci_y, p_own_c, weights="quadratic")), 4),
            "cluster_cv_v2r_qwk": round(float(cohen_kappa_score(bci_y, p_v2r_c, weights="quadratic")), 4),
        }

        # Pixel norm IHC4BC & BCI
        pout = {"raw_v2r_auroc": round(rec["unaligned"]["auroc"], 4), "feat_procrustes_auroc": round(rec["procrustes"]["auroc"], 4)}
        for nnm, tn in [("reinhard", ihc_rein), ("macenko", ihc_mac)]:
            en = encode_tensor(fm, tn, mu, sd, device, bs=32, is_mid=is_mid)
            pn = np.zeros(len(ihc_y), np.float32)
            for f in (0, 1):
                tr, te = ihc_folds != f, ihc_folds == f
                sr = StandardScaler().fit(ihc_re[tr])
                cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(ihc_re[tr]), ihc_y[tr])
                pn[te] = cr.predict_proba(sr.transform(en[te]))[:, 1]
            sl = pd.DataFrame({"p": ihc_pat, "y": ihc_y, "pn": pn}).groupby("p").mean()
            pout[f"pixel_{nnm}_v2r_auroc"] = round(float(roc_auc_score(sl["y"].to_numpy().astype(int), sl["pn"])), 4)
        pix_ihc[fm_tag] = pout

        bpout = {"raw_own_qwk": brec["vihc_own"]["qwk_ordinal"], "raw_v2r_qwk": brec["vihc_through_real"]["qwk_ordinal"]}
        for nnm, tn in [("reinhard", bci_rein), ("macenko", bci_mac)]:
            en = encode_tensor(fm, tn, mu, sd, device, bs=32, is_mid=is_mid)
            nb = eval_bci_boot(bci_re, en, bci_y, n_boot=1000)
            bpout[f"pixel_{nnm}_v2r_qwk"] = nb["vihc_through_real"]["qwk_ordinal"]
        pix_bci[fm_tag] = bpout

        print(
            f"  [HistDiST {fm_tag:8s}] IHC4BC own={rec['vihc_own']['auroc']:.3f} v->r={rec['unaligned']['auroc']:.3f} "
            f"(Rein={pout['pixel_reinhard_v2r_auroc']:.3f}, Mac={pout['pixel_macenko_v2r_auroc']:.3f}, Proc={rec['procrustes']['auroc']:.3f}) | "
            f"BCI own={brec['vihc_own']['qwk_ordinal']:.3f} v->r={brec['vihc_through_real']['qwk_ordinal']:.3f} "
            f"(ClCV={bci_cl_3fm[fm_tag]['cluster_cv_own_qwk']:.3f}->{bci_cl_3fm[fm_tag]['cluster_cv_v2r_qwk']:.3f}, "
            f"Rein={bpout['pixel_reinhard_v2r_qwk']:.3f}, Mac={bpout['pixel_macenko_v2r_qwk']:.3f}) | "
            f"MIST cos={mist_3fm[fm_tag]['cos_vihc_real']:.3f}",
            flush=True,
        )
        del fm
        torch.cuda.empty_cache()

    # Non-circular BAF-Omni-ZeroTrain + HistDiST K=3 epistemic uncertainty audit!
    z_ihc_v1 = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv1.npz", allow_pickle=True)
    z_ihc_v2 = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    z_ihc_md = np.load(CACHE / "embeddings_IHC4BC-HER2_nucdab_v4_midnight.npz", allow_pickle=True)
    z_mst_v1 = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv1.npz", allow_pickle=True)
    z_mst_v2 = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_phikonv2.npz", allow_pickle=True)
    z_mst_md = np.load(CACHE / "embeddings_MIST-HER2_nucdab_v4_midnight.npz", allow_pickle=True)

    err_ihc = 1.0 - (embs_ihc["phikonv1"] * z_ihc_v1["real_emb"].astype(np.float32)).sum(1)
    audit_ihc = compute_baf_omni_zerotrain(
        ihc_he_cpu, pred_ihc,
        z_ihc_v2["he_emb"].astype(np.float32), embs_ihc["phikonv2"],
        z_ihc_md["he_emb"].astype(np.float32), embs_ihc["midnight"],
        err_ihc, ihc_wsi,
    )
    err_mst = 1.0 - (embs_mist["phikonv1"] * z_mst_v1["real_emb"].astype(np.float32)).sum(1)
    audit_mst = compute_baf_omni_zerotrain(
        mist_he_cpu, pred_mist,
        z_mst_v2["he_emb"].astype(np.float32), embs_mist["phikonv2"],
        z_mst_md["he_emb"].astype(np.float32), embs_mist["midnight"],
        err_mst, mist_wsi,
    )

    # Uncertainty audit on MIST subset
    err_mst_sub = err_mst[unc_indices]
    wsi_sub = mist_wsi[unc_indices]
    # Note: eval_head_b_metrics uses min 10 patches/WSI; compute direct within-WSI de-meaned Spearman for 6 patches/WSI!
    from scipy.stats import spearmanr
    def w_rho_k(scores, errs, wids):
        rs = []
        for w in np.unique(wids):
            m = wids == w
            if m.sum() >= 5 and np.std(scores[m]) > 1e-8 and np.std(errs[m]) > 1e-8:
                r = spearmanr(scores[m], errs[m])[0]
                if np.isfinite(r):
                    rs.append(float(r))
        return round(float(np.mean(rs)), 4) if rs else 0.0

    unc_audit = {
        "n_patches": int(len(unc_indices)),
        "dab_std_within_wsi_rho_err_v1": w_rho_k(dab_stds, err_mst_sub, wsi_sub),
        "pix_std_within_wsi_rho_err_v1": w_rho_k(pix_stds, err_mst_sub, wsi_sub),
    }
    print("HistDiST Audit IHC4BC:", audit_ihc, "| MIST:", audit_mst, "| K=3 Unc:", unc_audit, flush=True)

    report = {
        "model": "HistDiST-BCI_HER2 (2025 SD1.5 + Phikon LDM, Zero-SNR v-prediction, DDIM 20+20 steps)",
        "image_metrics": img_metrics,
        "ihc4bc_matched_2526_3fm": ihc_3fm,
        "bci_test_977_3fm": bci_3fm,
        "bci_cluster_cv_3fm": bci_cl_3fm,
        "mist_her2_954_3fm": mist_3fm,
        "pixel_stain_norm_ihc4bc": pix_ihc,
        "pixel_stain_norm_bci": pix_bci,
        "baf_omni_zerotrain_audit": {"ihc4bc": audit_ihc, "mist": audit_mst},
        "histdist_epistemic_uncertainty_mist": unc_audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT / "external_histdist_2025_ldm_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE HISTDIST 2025 LDM BENCHMARK in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
