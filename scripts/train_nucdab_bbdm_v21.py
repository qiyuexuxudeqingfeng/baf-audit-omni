"""NucDAB-BBDM v2.1: Sharp Bio-Constrained Brownian-Bridge Diffusion (m_t-Gated NucDAB + DDGAN PatchGAN).

Fixes the exact flat-blob failure observed at ep 5 of v2.0:
  1. Removes unphased radial FFT loss (which rewarded flat-blob edges / noise indiscriminately).
  2. Per-sample timestep gating (`m_t >= 0.5`): applies x0_hat bio/structural losses ONLY on
     clean-enough bridge states where cell membranes are identifiable (never forcing noisy
     high-t states to dump flat brown blobs to satisfy DAB-mean loss!).
  3. Rebalanced bio-physical weights (`alpha_nuc=1.5, w_bg_dab=0.20, w_pix_dab=0.25,
     w_depth_dab=0.25, w_ssim=0.25, w_grad=0.25`) + H&E-edge structural anchor (`w_he_edge=0.15`)
     to lock membrane & nuclear contours cleanly onto the input H&E architecture.
  4. Optional lightweight conditional PatchGAN discriminator (`--use-gan`, LSGAN loss on x0_hat
     gated at `m_t >= 0.5`, ~5% overhead) inspired by DDGAN (Xiao et al., ICLR 2022) to synthesize
     photorealistic cell-by-cell DAB membrane/nuclear textures while retaining Brownian-bridge
     calibrated stochasticity (K=4 uncertainty)!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.colab.train_bbdm_v2 import BBDMPairDataset  # noqa: E402
from v2_新评价模型.scripts.train_nucdab_bbdm_v2 import (  # noqa: E402
    attach_tissue_and_dab_stats,
    save_eval_preview,
    set_seed,
)
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss, sobel_gradient_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import (  # noqa: E402
    ModelEMA,
    build_nucdab_diffusion,
    extract_nuclear_mask_from_he,
    rgb_to_hed_torch,
)

OUT = ROOT / "v2_新评价模型" / "outputs"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"


class CondPatchDisc(nn.Module):
    """Lightweight conditional spectral-norm PatchGAN discriminator (in: [x, H&E] = 6 ch)."""

    def __init__(self, in_ch: int = 6, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, ndf, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1)),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1)),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ndf * 4, ndf * 4, 4, stride=1, padding=1)),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ndf * 4, 1, 4, stride=1, padding=1)),
        )

    def forward(self, img01: torch.Tensor, he01: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img01 * 2.0 - 1.0, he01 * 2.0 - 1.0], dim=1)
        return self.net(x)


def he_edge_consistency_loss(pred01: torch.Tensor, he01: torch.Tensor) -> torch.Tensor:
    """Polarity-invariant Sobel edge alignment between input H&E & predicted IHC (prevents flat blobs!)."""
    w = torch.tensor([0.299, 0.587, 0.114], device=pred01.device, dtype=torch.float32).view(1, 3, 1, 1)
    lp = (pred01.float() * w).sum(1, keepdim=True)
    lh = (he01.float() * w).sum(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=pred01.device, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-2, -1)
    gpx, gpy = F.conv2d(lp, kx, padding=1), F.conv2d(lp, ky, padding=1)
    ghx, ghy = F.conv2d(lh, kx, padding=1), F.conv2d(lh, ky, padding=1)
    mp = torch.sqrt(gpx ** 2 + gpy ** 2 + 1e-6)
    mh = torch.sqrt(ghx ** 2 + ghy ** 2 + 1e-6)
    cos_abs = ((gpx * ghx + gpy * ghy) / (mp * mh + 1e-6)).abs()
    # Weight strongly along true H&E cellular boundaries
    w_edge = mh / mh.mean(dim=(2, 3), keepdim=True).clamp_min(1e-4)
    return (w_edge * (1.0 - cos_abs)).mean()


def nucdab_v21_loss(
    diff,
    x0: torch.Tensor,
    y: torch.Tensor,
    *,
    roi_mode: str = "membrane",
    alpha_nuc: float = 1.5,
    w_bg_dab: float = 0.20,
    w_pix_dab: float = 0.25,
    w_depth_dab: float = 0.25,
    w_ssim: float = 0.25,
    w_grad: float = 0.25,
    w_he_edge: float = 0.12,
    t_gate: float = 0.50,
    return_x0_hat: bool = False,
):
    b = x0.shape[0]
    t = torch.randint(1, diff.T, (b,), device=x0.device)
    x0_m = diff._to_model(x0)
    y_m = diff._to_model(y)
    x_t_m, _, m_t, _ = diff._q_sample_model(x0_m, y_m, t)

    target = x_t_m - x0_m
    pred = diff.model(x_t_m, t, y_m)

    with torch.amp.autocast("cuda", enabled=False):
        pred_f = pred.float()
        tgt_f = target.float()
        x0_f = x0.float()
        y_f = y.float()
        m_1d = m_t.float().view(-1)  # (B,)

        roi, bg = extract_nuclear_mask_from_he(y_f, mode=roi_mode)
        w_spatial = 1.0 + alpha_nuc * roi
        w_spatial_norm = w_spatial / w_spatial.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)

        # Primary bridge matching objective on ALL timesteps t in [1, T-1]
        l_base = (w_spatial_norm * (pred_f - tgt_f).abs()).mean()

        x0_hat_m = (x_t_m.float() - pred_f).clamp(-1.0, 1.0)
        x0_hat = ((x0_hat_m + 1.0) * 0.5).clamp(1e-4, 1.0)

        # CRITICAL: Per-sample clean-timestep gate (m_t >= t_gate)!
        # Noisy high-t samples only optimize bridge L1 — never painting flat DAB blobs!
        clean_mask = m_1d >= t_gate
        total = l_base
        logs = {"l_base": float(l_base.detach()), "l_bg": 0.0, "l_pdab": 0.0, "l_depth": 0.0, "l_ssim": 0.0, "l_grad": 0.0, "l_edge": 0.0}

        if clean_mask.any():
            xh = x0_hat[clean_mask]
            xg = x0_f[clean_mask]
            yh = y_f[clean_mask]
            rh = roi[clean_mask]
            bgh = bg[clean_mask]
            wsn = w_spatial_norm[clean_mask]
            # Smooth weight scaling up as m_t -> 1.0
            mw = m_1d[clean_mask].pow(2).view(-1, 1, 1, 1)

            dab_hat = rgb_to_hed_torch(xh)[:, 2:3]
            dab_gt = rgb_to_hed_torch(xg)[:, 2:3]

            l_bg = (mw * bgh * F.relu(dab_hat - dab_gt)).mean() * 10.0
            l_pdab = (mw * wsn * (dab_hat - dab_gt).abs()).mean() * 10.0
            roi_w = rh + 0.05
            den = roi_w.sum(dim=(1, 2, 3)).clamp_min(1e-4)
            mh = (dab_hat * roi_w).sum(dim=(1, 2, 3)) / den
            mg = (dab_gt * roi_w).sum(dim=(1, 2, 3)) / den
            l_depth = (mw.view(-1) * (mh - mg).abs()).mean() * 10.0

            l_ssim = gaussian_ssim_loss(xh, xg)
            l_grad = sobel_gradient_loss(xh, xg)
            l_edge = he_edge_consistency_loss(xh, yh)

            # Weight auxiliary block softly by fraction of clean samples in batch
            frac = float(clean_mask.float().mean())
            aux = frac * (
                w_bg_dab * l_bg
                + w_pix_dab * l_pdab
                + w_depth_dab * l_depth
                + w_ssim * l_ssim
                + w_grad * l_grad
                + w_he_edge * l_edge
            )
            total = total + aux
            logs.update({
                "l_bg": float(l_bg.detach()),
                "l_pdab": float(l_pdab.detach()),
                "l_depth": float(l_depth.detach()),
                "l_ssim": float(l_ssim.detach()),
                "l_grad": float(l_grad.detach()),
                "l_edge": float(l_edge.detach()),
            })
        logs["total"] = float(total.detach())

    if return_x0_hat:
        return total, logs, x0_hat, clean_mask
    return total, logs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="IHC4BC-HER2", choices=["IHC4BC-HER2", "IHC4BC-ER"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--var-scale", type=float, default=0.5)
    ap.add_argument("--min-tissue", type=float, default=0.0)
    ap.add_argument("--dab-balance", action="store_true")
    ap.add_argument("--use-gan", action="store_true", help="Enable DDGAN-style PatchGAN on clean-gated x0_hat")
    ap.add_argument("--w-gan", type=float, default=0.03)
    ap.add_argument("--subset-frac", type=float, default=1.0, help="Optional WSI-stratified train subset for rapid visual verification")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    set_seed(42 + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    roi_mode = "membrane" if "HER2" in args.cohort else "nuclear"
    run_name = args.tag or f"nucdab_v21_{args.cohort}_fold{args.fold}"
    run_dir = CKPT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IDX_V2)
    df = df[df["cohort"] == args.cohort].copy()
    tr_df = df[df["oof_fold"] != args.fold].reset_index(drop=True)
    ev_df = df[df["oof_fold"] == args.fold].reset_index(drop=True)
    assert not (set(tr_df["wsi_id"].astype(str)) & set(ev_df["wsi_id"].astype(str))), "WSI LEAKAGE!"

    tr_df = attach_tissue_and_dab_stats(tr_df, args.cohort)
    ev_df = attach_tissue_and_dab_stats(ev_df, args.cohort)
    if args.min_tissue > 0.0:
        tr_df = tr_df[tr_df["tissue_frac"] >= args.min_tissue].reset_index(drop=True)
    if args.subset_frac < 0.999:
        rng_s = np.random.default_rng(42)
        parts = []
        for _, g in tr_df.groupby("wsi_id", sort=True):
            k = max(20, min(len(g), int(round(len(g) * args.subset_frac))))
            parts.append(g.iloc[np.sort(rng_s.choice(len(g), k, replace=False))])
        tr_df = pd.concat(parts, ignore_index=True)

    print(
        f"=== NucDAB-BBDM v2.1: {run_name} | roi={roi_mode} | gan={args.use_gan}(w={args.w_gan}) "
        f"| tr={len(tr_df)} | ev={len(ev_df)} | ep={args.epochs} bs={args.batch_size}x{args.grad_accum} ===",
        flush=True,
    )

    sampler = None
    if args.dab_balance:
        dab = tr_df["real_dab_hed"].to_numpy(dtype=np.float64)
        tf = tr_df["tissue_frac"].to_numpy(dtype=np.float64)
        med = max(float(np.median(dab)), 1e-4)
        w_s = np.clip((0.4 + 0.6 * tf) * (0.6 + 0.4 * np.sqrt(dab / med)), 0.4, 3.0)
        sampler = WeightedRandomSampler(torch.from_numpy(w_s).double(), num_samples=len(tr_df), replacement=True)

    tr_loader = DataLoader(
        BBDMPairDataset(tr_df, None, 256, augment=True),
        batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True,
    )
    rng = np.random.default_rng(42)
    ev_parts = []
    for _, g in ev_df.groupby("wsi_id", sort=True):
        k = min(max(12, 400 // max(1, ev_df["wsi_id"].nunique())), len(g))
        ev_parts.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    ev_val_df = pd.concat(ev_parts, ignore_index=True)
    ev_loader = DataLoader(BBDMPairDataset(ev_val_df, None, 256, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    ev_vis_df = (
        ev_df[ev_df["tissue_frac"] >= 0.50]
        .sort_values("real_dab_hed", ascending=False)
        .drop_duplicates("wsi_id")
        .head(6)
        .reset_index(drop=True)
    )
    if len(ev_vis_df) < 6:
        ev_vis_df = ev_df.drop_duplicates("wsi_id").head(6).reset_index(drop=True)

    diff = build_nucdab_diffusion(schedule="linear", var_scale=args.var_scale, grad_ckpt=False).to(device)
    ema = ModelEMA(diff.model, decay=0.995)  # 0.995 warms up cleanly by epoch 2!
    opt_g = torch.optim.AdamW(diff.model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, len(tr_loader) // args.grad_accum)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps_per_ep * args.epochs, eta_min=2e-6)

    disc = opt_d = None
    if args.use_gan:
        disc = CondPatchDisc(in_ch=6, ndf=64).to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.999))

    start_ep = 0
    best_val = float("inf")
    last_p = run_dir / "last.pt"
    best_p = run_dir / "best.pt"
    log_p = run_dir / "train_log.jsonl"

    if args.resume and last_p.exists():
        st = torch.load(last_p, map_location=device, weights_only=False)
        diff.model.load_state_dict(st["model"])
        ema.ema.load_state_dict(st["ema"])
        opt_g.load_state_dict(st["opt_g"])
        sched_g.load_state_dict(st["sched_g"])
        if disc is not None and "disc" in st:
            disc.load_state_dict(st["disc"])
            opt_d.load_state_dict(st["opt_d"])
        start_ep = int(st["epoch"]) + 1
        best_val = float(st["best_val"])
        print(f"  [RESUME] ep={start_ep}, best_val={best_val:.5f}", flush=True)

    loss_kw = {
        "roi_mode": roi_mode,
        "alpha_nuc": 2.0 if roi_mode == "nuclear" else 1.5,
        "w_bg_dab": 0.20,
        "w_pix_dab": 0.25,
        "w_depth_dab": 0.25,
        "w_ssim": 0.25,
        "w_grad": 0.25,
        "w_he_edge": 0.12,
        "t_gate": 0.50,
    }

    t_all = time.time()
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        diff.model.train()
        if disc is not None:
            disc.train()
        opt_g.zero_grad(set_to_none=True)
        tr_sums: dict[str, float] = {"l_gan": 0.0, "l_disc": 0.0}
        n_b = 0

        for bi, batch in enumerate(tr_loader):
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_g, logs, x0_hat, clean_mask = nucdab_v21_loss(diff, ihc, he, return_x0_hat=True, **loss_kw)
                if disc is not None and clean_mask.any():
                    xh = x0_hat[clean_mask]
                    yh = he[clean_mask]
                    pred_fake_g = disc(xh.to(torch.bfloat16 if use_bf16 else torch.float32), yh)
                    l_gan = F.mse_loss(pred_fake_g.float(), torch.ones_like(pred_fake_g, dtype=torch.float32))
                    frac = float(clean_mask.float().mean())
                    loss_g = loss_g + frac * args.w_gan * l_gan
                    logs["l_gan"] = float(l_gan.detach())
                else:
                    logs["l_gan"] = 0.0
                (loss_g / args.grad_accum).backward()

            if ((bi + 1) % args.grad_accum == 0) or (bi + 1 == len(tr_loader)):
                torch.nn.utils.clip_grad_norm_(diff.model.parameters(), 1.0)
                opt_g.step()
                sched_g.step()
                opt_g.zero_grad(set_to_none=True)
                ema.update(diff.model)

            # Update lightweight conditional PatchGAN discriminator on clean-gated pairs
            if disc is not None and clean_mask.any():
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    xh_det = x0_hat[clean_mask].detach()
                    xg = ihc[clean_mask]
                    yh = he[clean_mask]
                    pr = disc(xg, yh)
                    pf = disc(xh_det, yh)
                    l_d = 0.5 * (
                        F.mse_loss(pr.float(), torch.ones_like(pr, dtype=torch.float32))
                        + F.mse_loss(pf.float(), torch.zeros_like(pf, dtype=torch.float32))
                    )
                l_d.backward()
                opt_d.step()
                logs["l_disc"] = float(l_d.detach())
            else:
                logs["l_disc"] = 0.0

            for k, v in logs.items():
                tr_sums[k] = tr_sums.get(k, 0.0) + v
            n_b += 1

        orig_m = diff.model
        diff.model = ema.ema
        diff.model.eval()
        val_sum = 0.0
        n_v = 0
        with torch.no_grad():
            for batch in ev_loader:
                he = batch["he"].to(device, non_blocking=True)
                ihc = batch["ihc"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vl, _ = nucdab_v21_loss(diff, ihc, he, **loss_kw)
                val_sum += float(vl)
                n_v += 1
        val_loss = val_sum / max(1, n_v)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": ema.ema.state_dict(), "args": vars(args), "loss_kw": loss_kw, "val_loss": best_val, "epoch": ep}, best_p)

        prev_stats = None
        if (ep + 1) in (1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 40) or (ep + 1 == args.epochs):
            prev_stats = save_eval_preview(diff, ev_vis_df, device, run_dir / f"preview_ep{ep+1:02d}.png", steps=35, roi_mode=roi_mode)
        diff.model = orig_m

        ckpt_d = {
            "epoch": ep, "model": diff.model.state_dict(), "ema": ema.ema.state_dict(),
            "opt_g": opt_g.state_dict(), "sched_g": sched_g.state_dict(), "best_val": best_val, "args": vars(args),
        }
        if disc is not None:
            ckpt_d["disc"] = disc.state_dict()
            ckpt_d["opt_d"] = opt_d.state_dict()
        torch.save(ckpt_d, last_p)

        dt = time.time() - t0
        rec = {
            "epoch": ep + 1, "sec": round(dt, 1), "val_total": round(val_loss, 5), "best_val": round(best_val, 5),
            **{f"tr_{k}": round(v / max(1, n_b), 5) for k, v in tr_sums.items()},
        }
        if prev_stats is not None:
            rec["preview"] = prev_stats
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        msg = (
            f"  [ep {ep+1:02d}/{args.epochs}] tr={rec['tr_total']:.4f} (L1={rec['tr_l_base']:.4f} pDAB={rec['tr_l_pdab']:.4f} "
            f"ssim={rec['tr_l_ssim']:.3f} gan={rec['tr_l_gan']:.3f} d={rec['tr_l_disc']:.3f}) | val={val_loss:.4f} best={best_val:.4f} ({dt:.1f}s)"
        )
        if prev_stats is not None:
            msg += f" | PREV gt_lap={prev_stats['gt_lap']} e0(lap={prev_stats['e0']['lap']}, ssim={prev_stats['e0']['ssim']}, mae={prev_stats['e0']['dab_mae']}) e35(lap={prev_stats['e35']['lap']}, ssim={prev_stats['e35']['ssim']}, mae={prev_stats['e35']['dab_mae']})"
        print(msg, flush=True)

    (run_dir / "DONE.txt").write_text(f"best_val={best_val:.5f} epochs={args.epochs} hours={(time.time()-t_all)/3600:.2f}\n", encoding="utf-8")
    print(f"\nDONE {run_name} in {(time.time()-t_all)/3600:.2f}h | best_val={best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()
