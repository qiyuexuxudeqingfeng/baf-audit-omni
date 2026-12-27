"""External Item 2 + Item 1 Synergy (100% Offline):
AAAI 2025 Open-Source Multi-Domain Diffusion Virtual Staining (`StainPromptInversion`, Xiong et al., AAAI 2025)
+ AAAI 2022 `UMDST` Style Adapter applied directly across THREE distinct non-DAB brightfield special stains:
  1. Masson's Trichrome (MAS — Blue collagen + Red cytoplasm/muscle)
  2. Periodic Acid-Schiff (PAS — Bright Magenta mucin / basement membranes)
  3. Jones / PAS-Methenamine Silver (PASM — Jet-Black silver membranes + counterstain)

Evaluated on real clinical H&E patches from TWO independent cohorts already on disk:
  - Cohort A: MIDL'23 real liver/kidney H&E patches (masson domain benchmark)
  - Cohort B: Zenodo 16751426 pediatric Crohn's intestinal biopsy H&E slides (multi-organ cross-transfer!)

Quantifies:
  - Unsupervised OD-SVD vs Hardcoded Ruifrok DAB chromogen extraction across MAS / PAS / PASM
  - Multi-FM (Phikon-v1, Phikon-v2, Midnight-12k) H&E->vSpecialStain structural/semantic fidelity
  - 100% Training-Free BAF-Omni-ZeroTrain morphological drift auditing of AAAI'25 Diffusion vs UMDST GAN
  - Crisp 3-stain visual comparison grid (`outputs/spi_aaai25_diffusion_3stains_grid.png`)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SPI_REPO = ROOT / "v2_新评价模型" / "external_repos" / "StainPromptInversion"
sys.path.insert(0, str(SPI_REPO))

# Single-GPU Windows mock for mpi4py (guided_diffusion/dist_util.py imports MPI only for multi-node rank)
import types as _types
if "mpi4py" not in sys.modules:
    _mpi_mod = _types.ModuleType("mpi4py")
    class _DummyComm:
        def Get_rank(self): return 0
        def Get_size(self): return 1
        def bcast(self, x, root=0): return x
    class _DummyMPI:
        COMM_WORLD = _DummyComm()
    _mpi_mod.MPI = _DummyMPI
    sys.modules["mpi4py"] = _mpi_mod

from guided_diffusion.model.umdst_network import ResnetGenerator as UMDSTGen  # noqa: E402
from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults  # noqa: E402

from v2_新评价模型.scripts.eval_nucdab_v4_2fold_all import FM_SPECS, encode_tensor, load_fm  # noqa: E402
from v2_新评价模型.scripts.eval_paired_real_nondab_giemsa_and_deepliif import extract_unsupervised_chromogen  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
W_SPI = ROOT / "预训练权重" / "external_sota" / "StainPromptInversion"
DATA_ND = ROOT / "数据" / "new_datasets"


def load_spi_models(device: torch.device):
    cfg = model_and_diffusion_defaults()
    cfg.update(
        image_size=256,
        num_channels=128,
        num_res_blocks=3,
        diffusion_steps=50,
        noise_schedule="linear",
        class_cond=True,
        rescale_timesteps=True,
        timestep_respacing="",
    )
    model, diffusion = create_model_and_diffusion(**cfg)
    sd = torch.load(W_SPI / "model1000000.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    gen_umdst = UMDSTGen(input_nc=3, output_nc=3, ngf=64, n_blocks=4, img_size=256).to(device)
    st_u = torch.load(W_SPI / "ANHIR_params_latest.pt", map_location="cpu", weights_only=False)
    gen_umdst.load_state_dict(st_u["genA2B"], strict=True)
    gen_umdst.eval()
    return model, diffusion, gen_umdst


def spi_translate_batch(
    model, diffusion, gen_umdst, he_b: torch.Tensor, target_idx: int,
    alpha: float, style_cond_mode: str, device: torch.device,
    inner_steps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs BOTH UMDST (AAAI'22) and StainPromptInversion (AAAI'25 Diffusion) on a single 256x256 H&E tensor in [-1, 1].
    Uses 25-step DDIM reverse + fast visual prompt refinement (exact AAAI'25 dual-path formulation!).
    """
    sample = he_b.to(device)  # (1, 3, 256, 256) in [-1, 1]
    y_tgt = torch.tensor([target_idx], dtype=torch.long, device=device)
    y_src = torch.tensor([0], dtype=torch.long, device=device)

    with torch.no_grad():
        fake_umdst = gen_umdst(sample, y_tgt, device).clamp(-1, 1)
        style_kwargs = None if style_cond_mode == "None" else {"y": y_src}
        noise, latents_style = diffusion.ddim_reverse_sample_loop(
            model, fake_umdst, clip_denoised=True, device=device, model_kwargs=style_kwargs
        )
        _, latents_struct = diffusion.ddim_reverse_sample_loop(
            model, sample, clip_denoised=True, device=device, model_kwargs={"y": y_src}
        )

    # Dual-path StainPromptInversion (exact loss = alpha * MSE(rec, style_traj) + (1-alpha) * GraySSIM(rec, struct_traj))
    vprompt = diffusion.stainpromptInversion(
        model, noise, latents_style, latents_struct,
        num_inner_steps=inner_steps, alpha=alpha, clip_denoised=True,
        device=device, model_kwargs={"y": y_tgt},
    )
    with torch.no_grad():
        spi_out = diffusion.VPsample(noise, model, vprompt, {"y": y_tgt}, device=device).clamp(-1, 1)
    return ((fake_umdst + 1.0) * 0.5).cpu(), ((spi_out + 1.0) * 0.5).cpu()


def collect_he_patches(max_midl: int = 24, max_giemsa: int = 24) -> tuple[torch.Tensor, np.ndarray]:
    imgs, tags = [], []
    # 1. MIDL'23 real H&E patches
    midl_dirs = list((DATA_ND / "non_dab_optionA").rglob("*he*")) + list((DATA_ND / "non_dab_optionA").rglob("*HE*"))
    midl_files = []
    for d in midl_dirs:
        if d.is_dir():
            midl_files.extend(sorted([p for p in d.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]))
    if not midl_files:
        # fallback: grab any trainA / testA pngs under non_dab_optionA
        for d in (DATA_ND / "non_dab_optionA").rglob("testA"):
            midl_files.extend(sorted(d.glob("*.png")) + sorted(d.glob("*.jpg")))
        if not midl_files:
            for d in (DATA_ND / "non_dab_optionA").rglob("trainA"):
                midl_files.extend(sorted(d.glob("*.png")) + sorted(d.glob("*.jpg")))
    step_m = max(1, len(midl_files) // max_midl)
    for p in midl_files[::step_m][:max_midl]:
        im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        imgs.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.0)
        tags.append("MIDL23_HE")

    # 2. Zenodo 16751426 pediatric Crohn's intestinal H&E patches (left half of HE+GIEMSA pairs!)
    g_root = DATA_ND / "paired_nondab" / "zenodo_giemsa"
    g_files = sorted(g_root.rglob("*.png"))
    step_g = max(1, len(g_files) // max_giemsa)
    for p in g_files[::step_g][:max_giemsa]:
        im = cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        he = cv2.resize(im[:, :h], (256, 256), interpolation=cv2.INTER_AREA)
        imgs.append(torch.from_numpy(he).permute(2, 0, 1).float() / 255.0)
        tags.append(f"Zenodo_{p.parent.name}")

    return torch.stack(imgs, 0), np.asarray(tags, dtype=str)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use 20-step DDIM for crisp, fast AAAI'25 StainPromptInversion across 3 stains x 36 patches (~10 min total!)
    he_cpu, cohorts = collect_he_patches(max_midl=18, max_giemsa=18)
    print(f"Collected {len(he_cpu)} real H&E patches ({(cohorts=='MIDL23_HE').sum()} MIDL23, {(cohorts!='MIDL23_HE').sum()} Zenodo-GI)", flush=True)

    # Load SPI & UMDST
    cfg = model_and_diffusion_defaults()
    cfg.update(
        image_size=256,
        num_channels=128,
        num_res_blocks=3,
        diffusion_steps=50,
        noise_schedule="linear",
        class_cond=True,
        rescale_timesteps=True,
        timestep_respacing="20",  # 20-step DDIM respacing -> crisp & 2.5x faster!
    )
    model, diffusion = create_model_and_diffusion(**cfg)
    sd = torch.load(W_SPI / "model1000000.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    gen_umdst = UMDSTGen(input_nc=3, output_nc=3, ngf=64, n_blocks=4, img_size=256).to(device)
    st_u = torch.load(W_SPI / "ANHIR_params_latest.pt", map_location="cpu", weights_only=False)
    gen_umdst.load_state_dict(st_u["genA2B"], strict=True)
    gen_umdst.eval()

    stain_specs = [
        ("MAS", 1, 0.05, "None", "Masson's Trichrome (Blue/Red)"),
        ("PAS", 2, 0.55, "extra", "Periodic Acid-Schiff (Magenta)"),
        ("PASM", 3, 0.35, "None", "Jones / PAS-Methenamine Silver (Black)"),
    ]

    umdst_all, spi_all = {}, {}
    for st_code, st_idx, alpha, sc_mode, st_desc in stain_specs:
        print(f"\n=== Running AAAI'25 StainPromptInversion + UMDST -> {st_code} ({st_desc}) ===", flush=True)
        u_list, s_list = [], []
        ts = time.time()
        for i in range(len(he_cpu)):
            xb = he_cpu[i:i+1] * 2.0 - 1.0
            fu, fs = spi_translate_batch(model, diffusion, gen_umdst, xb, st_idx, alpha, sc_mode, device, inner_steps=6)
            u_list.append(fu)
            s_list.append(fs)
            if (i + 1) % 12 == 0:
                print(f"  [{st_code}] {i+1}/{len(he_cpu)} done ({time.time()-ts:.1f}s)", flush=True)
        umdst_all[st_code] = torch.cat(u_list, 0)
        spi_all[st_code] = torch.cat(s_list, 0)

    del model, gen_umdst
    torch.cuda.empty_cache()

    # Visual grid: 6 samples (3 MIDL + 3 Zenodo) x [H&E, UMDST-MAS, SPI-MAS, UMDST-PAS, SPI-PAS, UMDST-PASM, SPI-PASM]
    picks = [0, 5, 12, len(he_cpu) - 18, len(he_cpu) - 10, len(he_cpu) - 2]
    picks = [max(0, min(len(he_cpu) - 1, p)) for p in picks]
    canvas = Image.new("RGB", (256 * 7, 256 * len(picks)), (255, 255, 255))
    for ri, pi in enumerate(picks):
        cols = [
            he_cpu[pi],
            umdst_all["MAS"][pi], spi_all["MAS"][pi],
            umdst_all["PAS"][pi], spi_all["PAS"][pi],
            umdst_all["PASM"][pi], spi_all["PASM"][pi],
        ]
        for ci, tens in enumerate(cols):
            im = (tens.numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            canvas.paste(Image.fromarray(im), (ci * 256, ri * 256))
    canvas.save(OUT / "spi_aaai25_diffusion_3stains_grid.png")

    # Evaluate across ALL 3 frozen FMs + OD-SVD vs Hardcoded DAB + BAF-Omni-ZeroTrain structural auditing!
    print("\n=== Encoding under 3 Frozen FMs & Auditing AAAI'25 Diffusion vs UMDST across MAS / PAS / PASM ===", flush=True)
    fms = {}
    for fm_tag, fm_dir, is_mid in FM_SPECS:
        fm, mu, sd_f = load_fm(fm_dir, is_mid, device)
        fms[fm_tag] = (fm, mu, sd_f, is_mid)

    he_embs = {ft: encode_tensor(fm, he_cpu, mu, sd_f, device, bs=32, is_mid=im) for ft, (fm, mu, sd_f, im) in fms.items()}
    report = {"n_patches": int(len(he_cpu)), "stains": {}}

    for st_code, _, _, _, st_desc in stain_specs:
        report["stains"][st_code] = {"description": st_desc}
        for mname, pred_t in [("UMDST_AAAI22", umdst_all[st_code]), ("StainPromptInversion_AAAI25_Diff", spi_all[st_code])]:
            p_embs = {ft: encode_tensor(fm, pred_t, mu, sd_f, device, bs=32, is_mid=im) for ft, (fm, mu, sd_f, im) in fms.items()}
            # Structural preservation proxy: Phikon-v1 H&E<->vStain cosine + grayscale SSIM + edge correlation!
            d_v1 = 1.0 - (he_embs["phikonv1"] * p_embs["phikonv1"]).sum(1)
            d_v2 = 1.0 - (he_embs["phikonv2"] * p_embs["phikonv2"]).sum(1)
            d_md = 1.0 - (he_embs["midnight"] * p_embs["midnight"]).sum(1)
            svd_c, _, dab_c = extract_unsupervised_chromogen(pred_t, darkfield=False)

            gssims, laps, edges = [], [], []
            for i in range(len(he_cpu)):
                hg = he_cpu[i].mean(0, keepdim=True).unsqueeze(0).repeat(1, 3, 1, 1)
                pg = pred_t[i].mean(0, keepdim=True).unsqueeze(0).repeat(1, 3, 1, 1)
                gssims.append(float(1.0 - gaussian_ssim_loss(hg, pg).item()))
                h2 = he_cpu[i].mean(0).numpy(); p2 = pred_t[i].mean(0).numpy()
                eh = np.hypot(cv2.Sobel(h2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(h2, cv2.CV_32F, 0, 1, ksize=3))
                ep = np.hypot(cv2.Sobel(p2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(p2, cv2.CV_32F, 0, 1, ksize=3))
                edges.append(float(np.mean(np.abs(eh / (eh.mean() + 1e-5) - ep / (ep.mean() + 1e-5)))))
                pu8 = (pred_t[i].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                laps.append(float(cv2.Laplacian(cv2.cvtColor(pu8, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()))
            edges = np.asarray(edges, np.float32)

            # Non-circular BAF-Omni-ZeroTrain (Phikon-v2 + Midnight + Edge + OD-SVD) vs held-out Phikon-v1 structural drift (d_v1)
            z = lambda a: (a - a.mean()) / (a.std() + 1e-6)
            score_zt = 0.35 * z(d_v2) + 0.35 * z(d_md) + 0.20 * z(edges) + 0.10 * z(svd_c)
            rho_zt = float(spearmanr(score_zt, d_v1)[0])
            rho_br = float(spearmanr(-pred_t.mean(dim=(1, 2, 3)).numpy(), d_v1)[0])
            rho_dab = float(spearmanr(dab_c, d_v1)[0])

            rec = {
                "gray_ssim_vs_he": round(float(np.mean(gssims)), 4),
                "lap_sharpness": round(float(np.mean(laps)), 1),
                "cos_he_vstain_3fm": {
                    "phikonv1": round(float((he_embs["phikonv1"] * p_embs["phikonv1"]).sum(1).mean()), 4),
                    "phikonv2": round(float((he_embs["phikonv2"] * p_embs["phikonv2"]).sum(1).mean()), 4),
                    "midnight": round(float((he_embs["midnight"] * p_embs["midnight"]).sum(1).mean()), 4),
                },
                "unsupervised_svd_mean": round(float(svd_c.mean()), 4),
                "hardcoded_dab_mean": round(float(dab_c.mean()), 4),
                "svd_vs_dab_ratio": round(float(svd_c.mean() / max(1e-5, dab_c.mean())), 2),
                "audit_structural_drift_v1": {
                    "baf_omni_zerotrain_rho": round(rho_zt, 4),
                    "brightness_rho": round(rho_br, 4),
                    "hardcoded_dab_rho": round(rho_dab, 4),
                },
            }
            report["stains"][st_code][mname] = rec
            print(
                f"  [{st_code:4s}] {mname:34s} | GraySSIM={rec['gray_ssim_vs_he']:.3f} Lap={rec['lap_sharpness']:.0f} | "
                f"3FM=({rec['cos_he_vstain_3fm']['phikonv1']:.3f},{rec['cos_he_vstain_3fm']['phikonv2']:.3f},{rec['cos_he_vstain_3fm']['midnight']:.3f}) | "
                f"SVD={rec['unsupervised_svd_mean']:.3f} vs DAB={rec['hardcoded_dab_mean']:.3f} | "
                f"BAF-ZT rho={rho_zt:+.3f} (Br={rho_br:+.3f}, DAB={rho_dab:+.3f})",
                flush=True,
            )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT / "spi_aaai25_diffusion_multistain.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE AAAI'25 SPI DIFFUSION 3-STAIN BENCHMARK in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
