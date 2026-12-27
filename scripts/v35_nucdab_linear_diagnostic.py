"""v3.5 Pillar 4: Focused Apples-to-Apples Linear NucDAB-BBDM Diagnostic (A0 vs A1 vs A4_linear).

Fixes the two issues found before restart:
  1. Keeps schedule='linear', var_scale=1.0 (avoiding cosine+low_var collapse at low-compute budget)
     while enabling EMA=0.995 + Nuclear Mask Weighting (alpha_nuc=3.0) + Hinge Stroma DAB
     Suppression (w_bg_dab=0.4) + Target-Protein Stain-Depth Calibration (w_pix_dab=0.6,
     w_depth_dab=0.6) + Float32 SSIM & Sobel Gradient (w_ssim=0.15, w_grad=0.15).
  2. Fixes 16 GB VRAM spillover during evaluation: batch_size=12 and CPU-offloads Phikon-v2
     during training & sampling (moving to CUDA only for encoding).

Evaluates all 3 variants (reusing saved A0_base_v2 & A1_stab_ema_cos checkpoints + newly
trained A4_linear_nucdab) on the EXACT same IHC4BC-ER held-out WSIs & external MIST-ER WSIs,
documenting BOTH bio-constraint gains AND realistic consumer-GPU compute-budget limitations!

Outputs:
  - v2_新评价模型/outputs/v35_nucdab_linear_diagnostic.json
  - v2_新评价模型/outputs/v35_nucdab_linear_diagnostic_grid.png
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
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.colab.train_bbdm_v2 import BBDMPairDataset  # noqa: E402
from v2_新评价模型.scripts.v3_nucdab_bbdm_ablation import (  # noqa: E402
    CenterCropPairDS,
    load_mist_er_subset,
    make_visual_grid,
    make_wsi_stratified_subset,
    train_variant,
)
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import (  # noqa: E402
    build_nucdab_diffusion,
    extract_nuclear_mask_from_he,
    rgb_to_hed_torch,
)

OUT = ROOT / "v2_新评价模型" / "outputs"
IDX_V2 = OUT / "index_v2.parquet"

DIAG_VARIANTS = [
    {
        "tag": "A0_base_v2",
        "schedule": "linear", "var_scale": 1.0, "use_ema": False,
        "alpha_nuc": 0.0, "w_bg_dab": 0.0, "w_pix_dab": 0.0, "w_depth_dab": 0.0,
        "w_ssim": 0.0, "w_grad": 0.0,
        "eval_etas": [(20, 1.0), (30, 0.0)],
    },
    {
        "tag": "A1_stab_ema_cos",
        "schedule": "cosine", "var_scale": 0.35, "use_ema": True,
        "alpha_nuc": 0.0, "w_bg_dab": 0.0, "w_pix_dab": 0.0, "w_depth_dab": 0.0,
        "w_ssim": 0.0, "w_grad": 0.0,
        "eval_etas": [(20, 1.0), (30, 0.0)],
    },
    {
        "tag": "A4_linear_nucdab",
        "schedule": "linear", "var_scale": 1.0, "use_ema": True,
        "alpha_nuc": 3.0, "w_bg_dab": 0.4, "w_pix_dab": 0.6, "w_depth_dab": 0.6,
        "w_ssim": 0.15, "w_grad": 0.15,
        "eval_etas": [(20, 1.0), (30, 0.5), (30, 0.0)],
    },
]


@torch.no_grad()
def evaluate_vram_safe(
    diff,
    loader: DataLoader,
    fm2, fm2_mean, fm2_std,
    device: torch.device,
    steps: int,
    eta: float,
    k_draws: int = 1,
    save_first_n: int = 3,
) -> tuple[dict, list[np.ndarray]]:
    """Memory-safe two-pass evaluation (sample with fm2 on CPU -> encode with diff on CPU)."""
    diff.to(device)
    diff.model.eval()
    fm2.to("cpu")
    torch.cuda.empty_cache()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    preds_all, gts_all, hes_all = [], [], []
    dab_std_vals = []
    for bi, batch in enumerate(loader):
        he = batch["he"].to(device, non_blocking=True)
        draws = []
        for k in range(k_draws):
            gen = torch.Generator(device=device).manual_seed(42000 + bi * 10 + k)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p = diff.sample(he, steps=steps, eta=eta, generator=gen)
            draws.append(p.float())
        stack = torch.stack(draws, dim=0)
        pred = stack.mean(dim=0).clamp(0.0, 1.0)
        if k_draws > 1:
            d_st = torch.stack([rgb_to_hed_torch(d)[:, 2:3] for d in draws], dim=0).std(dim=0, unbiased=False)
            dab_std_vals.extend(d_st.mean(dim=(1, 2, 3)).cpu().numpy().tolist())
        preds_all.append(pred.cpu())
        gts_all.append(batch["ihc"])
        hes_all.append(batch["he"])

    # Move diffusion off GPU, move Phikon-v2 onto GPU -> zero VRAM spillover!
    diff.to("cpu")
    torch.cuda.empty_cache()
    fm2.to(device)

    P = torch.cat(preds_all, dim=0)
    G = torch.cat(gts_all, dim=0)
    H = torch.cat(hes_all, dim=0)
    N = len(P)

    nuc_p, nuc_g, w_err, bg_d, ssim_v, lp_v, lg_v, cos_v = [], [], [], [], [], [], [], []
    preview_imgs = []
    for i0 in range(0, N, 24):
        i1 = min(N, i0 + 24)
        pb = P[i0:i1].to(device)
        gb = G[i0:i1].to(device)
        hb = H[i0:i1].to(device)
        roi, bg = extract_nuclear_mask_from_he(hb, mode="nuclear")
        dp = rgb_to_hed_torch(pb)[:, 2:3]
        dg = rgb_to_hed_torch(gb)[:, 2:3]
        den = (roi + 0.05).sum(dim=(1, 2, 3)).clamp_min(1e-4)
        nuc_p.extend(((dp * (roi + 0.05)).sum(dim=(1, 2, 3)) / den).cpu().numpy().tolist())
        nuc_g.extend(((dg * (roi + 0.05)).sum(dim=(1, 2, 3)) / den).cpu().numpy().tolist())
        w_err.extend((dp.mean(dim=(1, 2, 3)) - dg.mean(dim=(1, 2, 3))).abs().cpu().numpy().tolist())
        bg_d.extend(((bg * F.relu(dp - dg)).sum(dim=(1, 2, 3)) / bg.sum(dim=(1, 2, 3)).clamp_min(1.0)).cpu().numpy().tolist())

        p224 = F.interpolate(pb, size=(224, 224), mode="bilinear", align_corners=False)
        g224 = F.interpolate(gb, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ep = F.normalize(fm2(pixel_values=(p224 - fm2_mean) / fm2_std).last_hidden_state[:, 0, :].float(), dim=-1)
            eg = F.normalize(fm2(pixel_values=(g224 - fm2_mean) / fm2_std).last_hidden_state[:, 0, :].float(), dim=-1)
        cos_v.extend((ep * eg).sum(dim=-1).cpu().numpy().tolist())

        p_np = pb.cpu().numpy()
        g_np = gb.cpu().numpy()
        for j in range(i1 - i0):
            ssim_v.append(1.0 - float(gaussian_ssim_loss(pb[j:j + 1], gb[j:j + 1])))
            lp_v.append(float(cv2.Laplacian((p_np[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
            lg_v.append(float(cv2.Laplacian((g_np[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
            if len(preview_imgs) < save_first_n:
                preview_imgs.append((np.clip(p_np[j].transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8))

    fm2.to("cpu")
    torch.cuda.empty_cache()

    np_a, ng_a, we_a = np.asarray(nuc_p), np.asarray(nuc_g), np.asarray(w_err)
    met = {
        "steps": steps, "eta": eta, "k_draws": k_draws, "n_patches": int(N),
        "nuc_dab_pearson": float(pearsonr(np_a, ng_a).statistic) if np_a.std() > 1e-8 else 0.0,
        "nuc_dab_spearman": float(spearmanr(np_a, ng_a).statistic) if np_a.std() > 1e-8 else 0.0,
        "whole_dab_mae": float(we_a.mean()),
        "bg_false_dab_mean": float(np.mean(bg_d)),
        "ssim_mean": float(np.mean(ssim_v)),
        "phikonv2_cos_vr": float(np.mean(cos_v)),
        "lap_pred_mean": float(np.mean(lp_v)),
        "lap_gt_mean": float(np.mean(lg_v)),
        "lap_ratio_vs_gt": float(np.mean(lp_v) / max(np.mean(lg_v), 1e-4)),
        "dab_std_mean": float(np.mean(dab_std_vals)) if dab_std_vals else 0.0,
    }
    if dab_std_vals:
        met["unc_vs_dab_err_spearman"] = float(spearmanr(dab_std_vals, we_a).statistic)
    return met, preview_imgs


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    df_v2 = pd.read_parquet(IDX_V2)
    df_er = df_v2[df_v2["cohort"] == "IHC4BC-ER"].copy()
    tr_df, ev_df = make_wsi_stratified_subset(df_er, fold=0)
    mist_df = load_mist_er_subset(n_per_wsi=3)

    pv2_dir = ROOT / "预训练权重" / "phikon-v2"
    proc = AutoImageProcessor.from_pretrained(str(pv2_dir), local_files_only=True)
    fm2 = AutoModel.from_pretrained(str(pv2_dir), local_files_only=True, dtype=torch.bfloat16).eval()
    fm2_mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    fm2_std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

    ev_loader = DataLoader(BBDMPairDataset(ev_df, None, 256, augment=False), batch_size=28, shuffle=False, num_workers=2, pin_memory=True)
    mist_loader = DataLoader(CenterCropPairDS(mist_df, crop=549), batch_size=28, shuffle=False, num_workers=2, pin_memory=True)

    he_ref, gt_ref = [], []
    for ds_sub in (BBDMPairDataset(ev_df.head(3), None, 256, False), CenterCropPairDS(mist_df.head(3), 549)):
        for i in range(3):
            item = ds_sub[i]
            he_ref.append((item["he"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8))
            gt_ref.append((item["ihc"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8))

    # Train A4_linear_nucdab FIRST (A0 & A1 skip immediately), then evaluate all 3 cleanly!
    ckpt_map = {}
    for vcfg in DIAG_VARIANTS:
        ckpt_map[vcfg["tag"]] = train_variant(vcfg, tr_df, ev_df, device, epochs=20, batch_size=8)

    all_res = {"variants": {}}
    grid_cols = {}
    for vcfg in DIAG_VARIANTS:
        ckpt_p = ckpt_map[vcfg["tag"]]
        diff = build_nucdab_diffusion(schedule=vcfg["schedule"], var_scale=vcfg["var_scale"])
        st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        diff.model.load_state_dict(st["model"])

        vres = {"val_loss": float(st["val_loss"]), "best_epoch": int(st["epoch"]), "ihc4bc_eval": [], "mist_ext_eval": []}
        pre_in_best = pre_ex_best = None
        for steps, eta in vcfg["eval_etas"]:
            k_d = 4 if eta > 0.0 else 1
            m_in, pi = evaluate_vram_safe(diff, ev_loader, fm2, fm2_mean, fm2_std, device, steps, eta, k_d, save_first_n=3)
            m_ex, pe = evaluate_vram_safe(diff, mist_loader, fm2, fm2_mean, fm2_std, device, steps, eta, k_d, save_first_n=3)
            vres["ihc4bc_eval"].append(m_in)
            vres["mist_ext_eval"].append(m_ex)
            print(
                f"  [DIAG {vcfg['tag']:16s} s={steps:2d} eta={eta:.1f} K={k_d}] "
                f"IN: nuc_r={m_in['nuc_dab_pearson']:+.3f} bg={m_in['bg_false_dab_mean']:.4f} SSIM={m_in['ssim_mean']:.3f} cos={m_in['phikonv2_cos_vr']:.3f} lap={m_in['lap_pred_mean']:.1f} | "
                f"MIST: nuc_r={m_ex['nuc_dab_pearson']:+.3f} bg={m_ex['bg_false_dab_mean']:.4f} cos={m_ex['phikonv2_cos_vr']:.3f} lap={m_ex['lap_pred_mean']:.1f}",
                flush=True,
            )
            if steps == 20 and eta == 1.0:
                pre_in_best, pre_ex_best = pi, pe
        grid_cols[vcfg["tag"]] = pre_in_best + pre_ex_best
        all_res["variants"][vcfg["tag"]] = vres
        del diff
        torch.cuda.empty_cache()

    make_visual_grid(he_ref, gt_ref, grid_cols, OUT / "v35_nucdab_linear_diagnostic_grid.png")
    out_p = OUT / "v35_nucdab_linear_diagnostic.json"
    out_p.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DIAG DONE in {(time.time()-t_all)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
