"""NucDAB-Bridge-NCE (v4): Sharp Bio-Constrained Brownian-Bridge Diffusion with PatchNCE + PatchGAN.

Solves the fundamental serial-section misalignment dilemma diagnosed at ep 10 of v3:
  - Pixel-space L1/SSIM/grad against slightly misaligned H&E-IHC serial sections converges
    to the blurry conditional mean E[x_0 | y], monotonically collapsing deterministic ODE
    sharpness (ep1 Lap=846 -> ep5=366 -> ep10=162) into smooth grey-brown haze.
  - NucDAB-Bridge-NCE keeps the exact x0-residual Brownian-bridge forward/reverse posterior
    (var_scale=0.05, calibrated K=4 epistemic uncertainty) while replacing misaligned pixel
    regression with:
      1. Multi-layer PatchNCE (H&E <-> x0_hat) tapped from the bridge UNet's own encoder
         (100% standalone, zero external generator coupling) — forbids blurring/shifting
         individual cell membranes & nuclei!
      2. Unconditional spectral-norm PatchGAN (real IHC vs x0_hat, LSGAN) — forces crisp,
         photorealistic brown DAB membrane grain & blue Hematoxylin counterstain!
      3. Shift-invariant bio-physical calibration:
           - ROI mean DAB stain-depth loss (binds brown density to target protein level)
           - Hinge stroma background-DAB suppression (crushes false stroma haze)
           - Pure white-glass lock (prevents scanner-shadow browning)
           - Polarity-invariant H&E edge alignment + light adaptive L1 anchor (w_base=0.20)

Supports `--init-from <v3 best.pt>` to warm-start cleanly from the converged macro-layout.
"""
from __future__ import annotations

import argparse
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
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.colab.train_bbdm_v2 import BBDMPairDataset  # noqa: E402
from v2_新评价模型.scripts.train_nucdab_bbdm_v2 import attach_tissue_and_dab_stats, set_seed  # noqa: E402
from v2_新评价模型.scripts.train_nucdab_bbdm_v21 import he_edge_consistency_loss  # noqa: E402
from v2_新评价模型.scripts.train_nucdab_bbdm_v3_x0res import save_v3_preview  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import (  # noqa: E402
    PatchNCELoss,
    PatchSampleF,
    adaptive_patch_weights,
)
from v2_新评价模型.src.generators.nucdab_bbdm import (  # noqa: E402
    ModelEMA,
    build_nucdab_diffusion,
    extract_nuclear_mask_from_he,
    rgb_to_hed_torch,
)

OUT = ROOT / "v2_新评价模型" / "outputs"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"


class UncondPatchDisc(nn.Module):
    """Unconditional 70x70 spectral-norm PatchGAN discriminator (matches MICCAI'23 ASP/CUT)."""

    def __init__(self, in_ch: int = 3, ndf: int = 64):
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

    def forward(self, img01: torch.Tensor) -> torch.Tensor:
        return self.net(img01 * 2.0 - 1.0)


class LightNCEEncoder(nn.Module):
    """Tiny dedicated 4-stage multi-scale feature encoder for fast, low-VRAM PatchNCE(H&E, x0_hat).

    Uses 4 clean Conv-IN-ReLU levels (64->128->256->256) with zero noise conditioning so
    query=E(x0_hat) and key=E(H&E) share exact spatial semantics without doubling UNet VRAM!
    """

    def __init__(self, base: int = 48):
        super().__init__()
        self.s0 = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(3, base, 3, bias=False), nn.InstanceNorm2d(base, affine=True), nn.ReLU(True))
        self.s1 = nn.Sequential(nn.Conv2d(base, base * 2, 3, stride=2, padding=1, bias=False), nn.InstanceNorm2d(base * 2, affine=True), nn.ReLU(True))
        self.s2 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(True))
        self.s3 = nn.Sequential(nn.Conv2d(base * 4, base * 4, 3, stride=2, padding=1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(True))

    def forward(self, x01: torch.Tensor) -> list[torch.Tensor]:
        x = x01 * 2.0 - 1.0
        f0 = self.s0(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        return [f0, f1, f2, f3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="IHC4BC-HER2", choices=["IHC4BC-HER2", "IHC4BC-ER"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--var-scale", type=float, default=0.05)
    ap.add_argument("--min-tissue", type=float, default=0.0)
    ap.add_argument("--dab-balance", action="store_true")
    ap.add_argument("--er-pos-balance", action="store_true", help="50/50 positive/negative DAB balancing for sparse nuclear ER")
    ap.add_argument("--er-pos-thresh", type=float, default=0.015)
    ap.add_argument("--init-from", default="", help="Optional warm-start best.pt from NucDAB-BBDM v3")
    ap.add_argument("--d-lr-mult", type=float, default=1.2)
    ap.add_argument("--d-every", type=int, default=1, help="Update discriminator every N steps (e.g. 2 prevents D overpowering sparse ER)")
    ap.add_argument("--glass-thresh", type=float, default=0.88)
    ap.add_argument("--lam-gan", type=float, default=0.18)
    ap.add_argument("--lam-nce", type=float, default=0.25)
    ap.add_argument("--lam-base", type=float, default=0.20)
    ap.add_argument("--lam-depth", type=float, default=0.45)
    ap.add_argument("--lam-dab-std", type=float, default=0.0)
    ap.add_argument("--lam-bg", type=float, default=0.30)
    ap.add_argument("--lam-edge", type=float, default=0.15)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    set_seed(42 + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    roi_mode = "membrane" if "HER2" in args.cohort else "nuclear"
    run_name = args.tag or f"nucdab_v4_nce_{args.cohort}_fold{args.fold}"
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

    print(
        f"=== NucDAB-Bridge-NCE v4: {run_name} | roi={roi_mode} | tr={len(tr_df)} | ev={len(ev_df)} "
        f"| ep={args.epochs} | lam_gan={args.lam_gan} lam_nce={args.lam_nce} lam_base={args.lam_base} ===",
        flush=True,
    )

    sampler = None
    if args.er_pos_balance:
        dab = tr_df["real_dab_hed"].to_numpy(dtype=np.float64)
        is_pos = dab >= args.er_pos_thresh
        n_pos = max(1, int(is_pos.sum()))
        n_neg = max(1, int((~is_pos).sum()))
        w_s = np.where(is_pos, 0.5 / n_pos, 0.5 / n_neg)
        sampler = WeightedRandomSampler(torch.from_numpy(w_s).double(), num_samples=len(tr_df), replacement=True)
    elif args.dab_balance:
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
    if args.init_from and Path(args.init_from).exists():
        st_init = torch.load(args.init_from, map_location=device, weights_only=False)
        diff.model.load_state_dict(st_init["model"])
        print(f"  [WARM-START] loaded {args.init_from} (val={st_init.get('val_loss', -1):.4f})", flush=True)

    ema = ModelEMA(diff.model, decay=0.995)
    disc = UncondPatchDisc(in_ch=3, ndf=64).to(device)
    nce_enc = LightNCEEncoder(base=48).to(device)
    net_f = PatchSampleF(in_dims=(48, 96, 192, 192), nc=192).to(device)
    nce_crit = PatchNCELoss(temperature=0.07)

    opt_g = torch.optim.AdamW(
        list(diff.model.parameters()) + list(nce_enc.parameters()) + list(net_f.parameters()),
        lr=args.lr, betas=(0.5, 0.999), weight_decay=1e-2,
    )
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr * args.d_lr_mult, betas=(0.5, 0.999))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=len(tr_loader) * args.epochs, eta_min=5e-6)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, (len(tr_loader) * args.epochs) // max(1, args.d_every)), eta_min=5e-6)

    start_ep = 0
    last_p = run_dir / "last.pt"
    best_p = run_dir / "best.pt"
    log_p = run_dir / "train_log.jsonl"

    if args.resume and last_p.exists():
        st = torch.load(last_p, map_location=device, weights_only=False)
        diff.model.load_state_dict(st["model"])
        ema.ema.load_state_dict(st["ema"])
        disc.load_state_dict(st["disc"])
        nce_enc.load_state_dict(st["nce_enc"])
        net_f.load_state_dict(st["net_f"])
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        sched_g.load_state_dict(st["sched_g"])
        sched_d.load_state_dict(st["sched_d"])
        start_ep = int(st["epoch"]) + 1
        print(f"  [RESUME] ep={start_ep}", flush=True)

    t_all = time.time()
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        diff.model.train(); disc.train(); nce_enc.train(); net_f.train()
        sums = {"gan": 0.0, "disc": 0.0, "nce": 0.0, "base": 0.0, "depth": 0.0, "bg": 0.0, "edge": 0.0}
        n_b = 0

        for batch in tr_loader:
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            bsz = he.shape[0]
            t = torch.randint(1, diff.T, (bsz,), device=device)
            x0_m = diff._to_model(ihc)
            y_m = diff._to_model(he)
            x_t_m, _, m_t, _ = diff._q_sample_model(x0_m, y_m, t)

            # ---- Generator + PatchNCE update ----
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                delta = diff.model(x_t_m, t, y_m)
                x0_hat_m = (y_m + delta).clamp(-1.0, 1.0)
                x0_hat = ((x0_hat_m + 1.0) * 0.5).clamp(1e-4, 1.0)

                # 1. Unconditional real-IHC PatchGAN (razor-sharp DAB grain & membrane realism!)
                pf_g = disc(x0_hat)
                l_gan = F.mse_loss(pf_g.float(), torch.ones_like(pf_g, dtype=torch.float32) * 0.95)

                # 2. Multi-layer PatchNCE (spatial correspondence H&E <-> x0_hat!)
                fq_raw = nce_enc(x0_hat)
                with torch.no_grad():
                    fk_raw = nce_enc(he)
                fq, pids = net_f(fq_raw, num_patches=128, patch_ids=None)
                fk, _ = net_f(fk_raw, num_patches=128, patch_ids=pids)
                l_nce = sum(
                    nce_crit(a.float(), b.float(), pids[i].numel(), bsz)
                    for i, (a, b) in enumerate(zip(fq, fk))
                ) / len(fq)

            # 3. Float32 bio-physical calibration (shift-invariant ROI DAB depth + stroma hinge + white glass + edge!)
            with torch.amp.autocast("cuda", enabled=False):
                xh_f = x0_hat.float()
                xg_f = ihc.float()
                yh_f = he.float()
                roi, bg = extract_nuclear_mask_from_he(yh_f, mode=roi_mode)
                ws = 1.0 + (1.5 if roi_mode == "nuclear" else 1.0) * roi
                wsn = ws / ws.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)

                w_asp = adaptive_patch_weights(xh_f, xg_f, tau=0.2)
                l_base = (wsn * w_asp * (xh_f - xg_f).abs()).mean()

                glass_mask = ((yh_f.mean(1, keepdim=True) > args.glass_thresh) & (roi < 0.05)).float()
                l_glass = (glass_mask * (xh_f - yh_f).abs()).mean() * 4.0

                dh = rgb_to_hed_torch(xh_f)[:, 2:3]
                dg = rgb_to_hed_torch(xg_f)[:, 2:3]
                l_bg = (bg * F.relu(dh - dg)).mean() * 10.0
                rw = roi + 0.05
                den = rw.sum(dim=(1, 2, 3)).clamp_min(1e-4)
                mh = (dh * rw).sum(dim=(1, 2, 3)) / den
                mg = (dg * rw).sum(dim=(1, 2, 3)) / den
                l_depth = (mh - mg).abs().mean() * 10.0
                if args.lam_dab_std > 0.0:
                    vh = (((dh - mh.view(-1, 1, 1, 1)).pow(2) * rw).sum(dim=(1, 2, 3)) / den).clamp_min(1e-8).sqrt()
                    vg = (((dg - mg.view(-1, 1, 1, 1)).pow(2) * rw).sum(dim=(1, 2, 3)) / den).clamp_min(1e-8).sqrt()
                    l_dstd = (vh - vg).abs().mean() * 10.0
                else:
                    l_dstd = xh_f.sum() * 0.0
                l_edge = he_edge_consistency_loss(xh_f, yh_f)

                loss_g = (
                    args.lam_gan * l_gan
                    + args.lam_nce * l_nce
                    + args.lam_base * l_base
                    + l_glass
                    + args.lam_depth * l_depth
                    + args.lam_dab_std * l_dstd
                    + args.lam_bg * l_bg
                    + args.lam_edge * l_edge
                )

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(diff.model.parameters()) + list(nce_enc.parameters()) + list(net_f.parameters()), 2.0)
            opt_g.step()
            sched_g.step()
            ema.update(diff.model)

            # ---- Unconditional PatchGAN Discriminator update (label-smoothed LSGAN) ----
            if (n_b % max(1, args.d_every)) == 0:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pr = disc(ihc)
                    pf = disc(x0_hat.detach())
                    l_d = 0.5 * (
                        F.mse_loss(pr.float(), torch.ones_like(pr, dtype=torch.float32) * 0.95)
                        + F.mse_loss(pf.float(), torch.zeros_like(pf, dtype=torch.float32))
                    )
                l_d.backward()
                opt_d.step()
                sched_d.step()
                last_ld = float(l_d.detach())
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pr = disc(ihc)
                    pf = disc(x0_hat.detach())
                    last_ld = float(0.5 * (
                        F.mse_loss(pr.float(), torch.ones_like(pr, dtype=torch.float32) * 0.95)
                        + F.mse_loss(pf.float(), torch.zeros_like(pf, dtype=torch.float32))
                    ))

            sums["gan"] += float(l_gan.detach())
            sums["disc"] += last_ld
            sums["nce"] += float(l_nce.detach())
            sums["base"] += float(l_base.detach())
            sums["depth"] += float(l_depth.detach())
            sums["bg"] += float(l_bg.detach())
            sums["edge"] += float(l_edge.detach())
            n_b += 1

        # Save latest EMA weights & preview every key epoch
        orig_m = diff.model
        diff.model = ema.ema
        diff.model.eval()
        prev_stats = None
        if (ep + 1) in (1, 2, 3, 4, 6, 8, 10, 12, 16) or (ep + 1 == args.epochs):
            prev_stats = save_v3_preview(diff, ev_vis_df, device, run_dir / f"preview_ep{ep+1:02d}.png", steps=30)
            torch.save({"model": ema.ema.state_dict(), "args": vars(args), "epoch": ep, "param_mode": "x0_res", "preview": prev_stats}, best_p)
        diff.model = orig_m

        torch.save({
            "epoch": ep, "model": diff.model.state_dict(), "ema": ema.ema.state_dict(),
            "disc": disc.state_dict(), "nce_enc": nce_enc.state_dict(), "net_f": net_f.state_dict(),
            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
            "sched_g": sched_g.state_dict(), "sched_d": sched_d.state_dict(), "args": vars(args),
        }, last_p)

        dt = time.time() - t0
        rec = {"epoch": ep + 1, "sec": round(dt, 1), **{k: round(v / max(1, n_b), 4) for k, v in sums.items()}}
        if prev_stats is not None:
            rec["preview"] = prev_stats
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        msg = (
            f"  [ep {ep+1:02d}/{args.epochs}] gan={rec['gan']:.3f} d={rec['disc']:.3f} nce={rec['nce']:.3f} "
            f"base={rec['base']:.4f} depth={rec['depth']:.4f} bg={rec['bg']:.4f} edge={rec['edge']:.3f} ({dt:.1f}s)"
        )
        if prev_stats is not None:
            msg += (
                f" | PREV gt_lap={prev_stats['gt_lap']} stdK4={prev_stats['dab_std_k4']:.4f} "
                f"e0(lap={prev_stats['e0']['lap']}, ssim={prev_stats['e0']['ssim']}, mae={prev_stats['e0']['dab_mae']}) "
                f"e5(lap={prev_stats['e5']['lap']}, ssim={prev_stats['e5']['ssim']}, mae={prev_stats['e5']['dab_mae']})"
            )
        print(msg, flush=True)

    (run_dir / "DONE.txt").write_text(f"epochs={args.epochs} hours={(time.time()-t_all)/3600:.2f}\n", encoding="utf-8")
    print(f"\nDONE {run_name} in {(time.time()-t_all)/3600:.2f}h -> {best_p}", flush=True)


if __name__ == "__main__":
    main()
