"""Local RTX 4060 Ti (bf16) trainer for ASP/CUT and decoupled G_rev (v2).

Strict WSI-grouped cross-fitting enforced directly from v2_新评价模型/outputs/index_v2.parquet.
Supports:
  --mode asp   : CUT + Adaptive Supervised PatchNCE (H&E -> IHC)
  --mode rev   : Decoupled reverse reconstructor (real IHC -> H&E), zero forward coupling
  --smoke      : 5% stratified WSI subset, 2 epochs, exports visual grid for Checkpoint #1
  --resume     : auto-resume from last.pt inside run dir
  --export-oof : after training, export out-of-fold 256px PNGs (or JPEG q95) for evaluation

Examples:
  # Checkpoint #1 smoke test (ASP on IHC4BC-HER2 fold 0)
  python v2_新评价模型/scripts/train_local_asp_and_rev.py --mode asp --cohort IHC4BC-HER2 --fold 0 --smoke

  # Full 2-fold G_rev (runs locally on 4060 Ti, 0 CU)
  python v2_新评价模型/scripts/train_local_asp_and_rev.py --mode rev --cohort IHC4BC-HER2 --fold 0 --epochs 20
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.generators.cut_asp import (  # noqa: E402
    PatchNCELoss,
    adaptive_patch_weights,
    build_asp_models,
    gaussian_ssim_loss,
    sobel_gradient_loss,
)
from v2_新评价模型.src.generators.rev_cycle import ReverseReconstructor  # noqa: E402

INDEX_PATH = ROOT / "v2_新评价模型" / "outputs" / "index_v2.parquet"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_rgb_256(path: str, size: int = 256) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"Failed to read {path}")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[0] != size or im.shape[1] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return im


class IndexPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_size: int = 256, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, he: np.ndarray, ihc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            he = np.flip(he, axis=1)
            ihc = np.flip(ihc, axis=1)
        if random.random() < 0.5:
            he = np.flip(he, axis=0)
            ihc = np.flip(ihc, axis=0)
        k = random.randint(0, 3)
        if k:
            he = np.rot90(he, k)
            ihc = np.rot90(ihc, k)
        # Subtle stain/exposure jitter on input only during training is disabled for G_rev
        return np.ascontiguousarray(he), np.ascontiguousarray(ihc)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        he = read_rgb_256(r["he_abs_path"], self.image_size)
        ihc = read_rgb_256(r["ihc_abs_path"], self.image_size)
        if self.augment:
            he, ihc = self._augment(he, ihc)
        he_t = torch.from_numpy(he).permute(2, 0, 1).float() / 255.0
        ihc_t = torch.from_numpy(ihc).permute(2, 0, 1).float() / 255.0
        return {
            "he": he_t,
            "ihc": ihc_t,
            "filename": str(r["filename"]),
            "cohort": str(r["cohort"]),
            "wsi_id": str(r["wsi_id"]),
        }


def save_preview_grid(src_list, tgt_list, pred_list, out_path: Path) -> None:
    rows = []
    for s, t, p in zip(src_list, tgt_list, pred_list):
        s_u = (np.clip(s.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        t_u = (np.clip(t.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        p_u = (np.clip(p.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        rows.append(np.concatenate([s_u, t_u, p_u], axis=1))
    grid = np.concatenate(rows, axis=0)
    ok, enc = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if ok:
        out_path.write_bytes(enc.tobytes())


def save_img_jpg(arr_chw: np.ndarray, out_path: Path, quality: int = 95) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = (np.clip(arr_chw.transpose(1, 2, 0), 0, 1) * 255.0).round().astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        out_path.write_bytes(enc.tobytes())


def get_split_dfs(cohort: str, fold: int, smoke: bool, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(INDEX_PATH)
    df = df[df["cohort"] == cohort].copy()
    if df.empty:
        raise SystemExit(f"Cohort not found in index: {cohort}")
    if fold < 0:
        raise SystemExit(f"Invalid training fold={fold} for cohort={cohort}")
    train_df = df[df["oof_fold"] != fold].reset_index(drop=True)
    eval_df = df[df["oof_fold"] == fold].reset_index(drop=True)
    # Hard anti-leakage assertion
    inter = set(train_df["wsi_id"].astype(str)) & set(eval_df["wsi_id"].astype(str))
    assert not inter, f"LEAKAGE DETECTED in {cohort} fold {fold}: {inter}"
    if smoke:
        rng = np.random.default_rng(seed)
        tr_idx = rng.choice(len(train_df), size=min(max(64, int(0.05 * len(train_df))), len(train_df)), replace=False)
        ev_idx = rng.choice(len(eval_df), size=min(max(32, int(0.05 * len(eval_df))), len(eval_df)), replace=False)
        train_df = train_df.iloc[np.sort(tr_idx)].reset_index(drop=True)
        eval_df = eval_df.iloc[np.sort(ev_idx)].reset_index(drop=True)
    return train_df, eval_df


def train_asp(args, train_df: pd.DataFrame, eval_df: pd.DataFrame, run_dir: Path, device: torch.device) -> None:
    gen, disc, net_f = build_asp_models(ngf=args.ngf, n_blocks=args.n_blocks, ndf=64, nce_dim=256)
    gen, disc, net_f = gen.to(device), disc.to(device), net_f.to(device)
    nce_crit = PatchNCELoss(temperature=0.07)

    opt_g = torch.optim.Adam(list(gen.parameters()) + list(net_f.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    start_ep = 0
    best_val = float("inf")
    last_ckpt = run_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        gen.load_state_dict(st["gen"])
        disc.load_state_dict(st["disc"])
        net_f.load_state_dict(st["net_f"])
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        start_ep = int(st["epoch"]) + 1
        best_val = float(st.get("best_val", best_val))
        print(f"[ASP] resumed from epoch {start_ep}, best_val={best_val:.4f}", flush=True)

    train_loader = DataLoader(
        IndexPairDataset(train_df, args.image_size, augment=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
    )
    eval_loader = DataLoader(
        IndexPairDataset(eval_df, args.image_size, augment=False),
        batch_size=args.batch_size, shuffle=False, num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
    )

    log_path = run_dir / "train_log.jsonl"
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        gen.train(); disc.train(); net_f.train()
        # Linear LR decay in second half
        decay_start = max(1, args.epochs // 2)
        lr_scale = 1.0 if ep < decay_start else max(0.05, 1.0 - (ep - decay_start) / max(1, args.epochs - decay_start))
        for opt in (opt_g, opt_d):
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_scale

        sum_g = sum_d = sum_nce = sum_l1 = 0.0
        n_steps = 0
        for batch in tqdm(train_loader, desc=f"ASP ep {ep+1}/{args.epochs}", leave=False):
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            if args.swap_io:
                he, ihc = ihc, he
            bsz = he.shape[0]

            # --- Update Discriminator ---
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                with torch.no_grad():
                    fake_det = gen(he)
                pred_real = disc(ihc)
                pred_fake = disc(fake_det)
                loss_d = 0.5 * (
                    F.mse_loss(pred_real, torch.ones_like(pred_real))
                    + F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
                )
            loss_d.backward()
            opt_d.step()

            # --- Update Generator + PatchSampleF ---
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # Multi-layer PatchNCE: query = encoder(FAKE vIHC), key = encoder(SOURCE H&E).
                fake = gen(he)
                pred_fake_g = disc(fake)
                loss_gan = F.mse_loss(pred_fake_g, torch.ones_like(pred_fake_g))

                feat_q_raw = gen.encode_features(fake)
                with torch.no_grad():
                    feat_k_raw = gen.encode_features(he)
                feat_q, patch_ids = net_f(feat_q_raw, num_patches=args.num_patches, patch_ids=None)
                feat_k, _ = net_f(feat_k_raw, num_patches=args.num_patches, patch_ids=patch_ids)
                # Compute PatchNCE in fp32 for sharp softmax stability
                loss_nce = sum(
                    nce_crit(fq.float(), fk.float(), patch_ids[i].numel(), bsz)
                    for i, (fq, fk) in enumerate(zip(feat_q, feat_k))
                ) / len(feat_q)

                # ASP alignment-aware weighted L1 + SSIM + Sobel gradient anchor
                w_asp = adaptive_patch_weights(fake.float(), ihc.float(), tau=args.asp_tau)
                loss_l1 = ((fake.float() - ihc.float()).abs() * w_asp).mean()
                loss_ssim = gaussian_ssim_loss(fake.float(), ihc.float())
                loss_grad = sobel_gradient_loss(fake.float(), ihc.float())
                loss_g = (
                    args.lam_gan * loss_gan.float()
                    + args.lam_nce * loss_nce
                    + args.lam_l1 * loss_l1
                    + args.lam_ssim * loss_ssim
                    + args.lam_grad * loss_grad
                )
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(gen.parameters()) + list(net_f.parameters()), 5.0)
            opt_g.step()

            sum_g += float(loss_g.detach())
            sum_d += float(loss_d.detach())
            sum_nce += float(loss_nce.detach())
            sum_l1 += float(loss_l1.detach())
            n_steps += 1

        # --- Out-of-fold validation ---
        gen.eval()
        val_l1 = val_ssim = 0.0
        n_val = 0
        prev_s, prev_t, prev_p = [], [], []
        with torch.no_grad():
            for bi, batch in enumerate(eval_loader):
                he = batch["he"].to(device, non_blocking=True)
                ihc = batch["ihc"].to(device, non_blocking=True)
                if args.swap_io:
                    he, ihc = ihc, he
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    fake = gen(he)
                val_l1 += float(F.l1_loss(fake.float(), ihc.float()))
                val_ssim += float(gaussian_ssim_loss(fake.float(), ihc.float()))
                n_val += 1
                if bi == 0:
                    m = min(4, he.shape[0])
                    prev_s = list(he[:m].cpu().numpy())
                    prev_t = list(ihc[:m].cpu().numpy())
                    prev_p = list(fake[:m].float().clamp(0, 1).cpu().numpy())
        val_l1 /= max(1, n_val)
        val_ssim /= max(1, n_val)
        val_score = val_l1 + 0.3 * val_ssim
        dt = time.time() - t0
        rec = {
            "epoch": ep, "loss_g": sum_g / max(1, n_steps), "loss_d": sum_d / max(1, n_steps),
            "loss_nce": sum_nce / max(1, n_steps), "loss_l1": sum_l1 / max(1, n_steps),
            "val_l1": val_l1, "val_ssim_loss": val_ssim, "val_score": val_score,
            "lr": args.lr * lr_scale, "sec": round(dt, 1),
        }
        print(f"[ASP ep {ep+1:02d}] G={rec['loss_g']:.3f} D={rec['loss_d']:.3f} "
              f"NCE={rec['loss_nce']:.3f} L1={rec['loss_l1']:.3f} | "
              f"val_L1={val_l1:.4f} val_1-SSIM={val_ssim:.4f} ({dt:.1f}s)", flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if prev_s:
            save_preview_grid(prev_s, prev_t, prev_p, run_dir / f"preview_ep{ep+1:02d}.png")

        state = {
            "epoch": ep, "gen": gen.state_dict(), "disc": disc.state_dict(),
            "net_f": net_f.state_dict(), "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(), "best_val": min(best_val, val_score),
            "args": vars(args),
        }
        torch.save(state, last_ckpt)
        if val_score < best_val:
            best_val = val_score
            torch.save({"gen": gen.state_dict(), "args": vars(args), "val_score": best_val, "epoch": ep},
                       run_dir / "best_gen.pt")

    if args.export_oof:
        export_dir = run_dir / "oof_predictions"
        best = torch.load(run_dir / "best_gen.pt", map_location=device, weights_only=False)
        gen.load_state_dict(best["gen"]); gen.eval()
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="export OOF"):
                he = batch["he"].to(device, non_blocking=True)
                if args.swap_io:
                    he = batch["ihc"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    fake = gen(he).float().clamp(0, 1).cpu().numpy()
                for k, fname in enumerate(batch["filename"]):
                    stem = Path(fname).stem + ".jpg"
                    save_img_jpg(fake[k], export_dir / stem, quality=95)
        print(f"[ASP] exported {len(eval_df)} OOF predictions -> {export_dir}", flush=True)


def train_rev(args, train_df: pd.DataFrame, eval_df: pd.DataFrame, run_dir: Path, device: torch.device) -> None:
    model = ReverseReconstructor(ngf=args.rev_ngf, n_blocks=args.rev_blocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-6)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    start_ep = 0
    best_val = float("inf")
    last_ckpt = run_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        best_val = float(st.get("best_val", best_val))
        print(f"[G_rev] resumed from epoch {start_ep}, best_val={best_val:.4f}", flush=True)

    train_loader = DataLoader(
        IndexPairDataset(train_df, args.image_size, augment=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
    )
    eval_loader = DataLoader(
        IndexPairDataset(eval_df, args.image_size, augment=False),
        batch_size=args.batch_size, shuffle=False, num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
    )

    log_path = run_dir / "train_log.jsonl"
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        model.train()
        tot = l1_s = ssim_s = 0.0
        n_steps = 0
        for batch in tqdm(train_loader, desc=f"G_rev ep {ep+1}/{args.epochs}", leave=False):
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, parts = model.loss(ihc, he)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += parts["total"]
            l1_s += parts["l1"]
            ssim_s += parts["ssim"]
            n_steps += 1
        sched.step()

        model.eval()
        val_l1 = val_ssim = 0.0
        n_val = 0
        prev_s, prev_t, prev_p = [], [], []
        with torch.no_grad():
            for bi, batch in enumerate(eval_loader):
                he = batch["he"].to(device, non_blocking=True)
                ihc = batch["ihc"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model(ihc)
                val_l1 += float(F.l1_loss(pred.float(), he.float()))
                val_ssim += float(gaussian_ssim_loss(pred.float(), he.float()))
                n_val += 1
                if bi == 0:
                    m = min(4, he.shape[0])
                    prev_s = list(ihc[:m].cpu().numpy())
                    prev_t = list(he[:m].cpu().numpy())
                    prev_p = list(pred[:m].float().clamp(0, 1).cpu().numpy())
        val_l1 /= max(1, n_val)
        val_ssim /= max(1, n_val)
        val_score = val_l1 + 0.3 * val_ssim
        dt = time.time() - t0
        rec = {
            "epoch": ep, "train_total": tot / max(1, n_steps),
            "train_l1": l1_s / max(1, n_steps), "train_ssim_loss": ssim_s / max(1, n_steps),
            "val_l1": val_l1, "val_ssim_loss": val_ssim, "val_score": val_score,
            "lr": float(opt.param_groups[0]["lr"]), "sec": round(dt, 1),
        }
        print(f"[G_rev ep {ep+1:02d}] train={rec['train_total']:.4f} "
              f"(L1={rec['train_l1']:.4f}) | val_L1={val_l1:.4f} val_1-SSIM={val_ssim:.4f} ({dt:.1f}s)", flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if prev_s:
            save_preview_grid(prev_s, prev_t, prev_p, run_dir / f"preview_ep{ep+1:02d}.png")

        state = {
            "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "best_val": min(best_val, val_score),
            "args": vars(args),
        }
        torch.save(state, last_ckpt)
        if val_score < best_val:
            best_val = val_score
            torch.save({"model": model.state_dict(), "args": vars(args), "val_score": best_val, "epoch": ep},
                       run_dir / "best_rev.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["asp", "rev"], required=True)
    ap.add_argument("--cohort", default="IHC4BC-HER2")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=9)
    ap.add_argument("--rev-ngf", type=int, default=32)
    ap.add_argument("--rev-blocks", type=int, default=6)
    ap.add_argument("--num-patches", type=int, default=256)
    ap.add_argument("--lam-gan", type=float, default=0.5)
    ap.add_argument("--lam-nce", type=float, default=2.0)
    ap.add_argument("--lam-l1", type=float, default=10.0)
    ap.add_argument("--lam-ssim", type=float, default=2.0)
    ap.add_argument("--lam-grad", type=float, default=1.0)
    ap.add_argument("--asp-tau", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-oof", action="store_true")
    ap.add_argument("--swap-io", action="store_true", help="Swap HE/IHC in ASP mode to train sharp G_rev_ASP (IHC -> HE)")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tag = args.run_name or f"{args.mode}_{args.cohort}_fold{args.fold}" + ("_smoke" if args.smoke else "")
    run_dir = ROOT / "v2_新评价模型" / "checkpoints" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        args.epochs = min(args.epochs, 2)

    train_df, eval_df = get_split_dfs(args.cohort, args.fold, args.smoke, args.seed)
    print(f"=== {tag} | device={device} | train={len(train_df)} ({train_df['wsi_id'].nunique()} WSI) "
          f"| eval={len(eval_df)} ({eval_df['wsi_id'].nunique()} WSI) | epochs={args.epochs} ===", flush=True)

    if args.mode == "asp":
        train_asp(args, train_df, eval_df, run_dir, device)
    else:
        train_rev(args, train_df, eval_df, run_dir, device)


if __name__ == "__main__":
    main()
