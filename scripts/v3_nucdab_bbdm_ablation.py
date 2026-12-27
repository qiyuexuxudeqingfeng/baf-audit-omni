"""Phase 2: Controlled 5-Variant NucDAB-BBDM Diffusion Ablation (A0..A4) + Sampler Pareto Scan.

Trains 5 strictly WSI-grouped variants on an identical 30% WSI-stratified subset of
IHC4BC-ER fold0 (~2,700 train patches / ~320 held-out eval patches from disjoint WSIs;
plus 160 external MIST-ER zero-shot patches!) so every architectural/loss change is
compared apples-to-apples in ~2.5-3 hours on local RTX 4060 Ti (0 CU, 0 traffic):

  - A0 : Baseline v2 BBDM (linear, var_scale=1.0, plain L1, no EMA, eta=1.0, steps=20)
  - A1 : Stabilized BBDM (cosine, var_scale=0.35, EMA=0.995, eta=0.0 & 0.35)
  - A2 : A1 + Nuclear Mask Weighting (alpha_nuc=3.0) + Hinge Stroma DAB Suppression (w_bg_dab=0.4)
  - A3 : A2 + Target-Protein Stain-Depth Calibration (w_pix_dab=0.5, w_depth_dab=0.5)
  - A4 : Full NucDAB-BBDM = A3 + Float32 Structure Loss (w_ssim=0.15, w_grad=0.15)

Outputs:
  - v2_新评价模型/outputs/v3_nucdab_ablation_summary.json
  - v2_新评价模型/outputs/v3_nucdab_ablation_grid.png (side-by-side visual comparison!)
  - v2_新评价模型/checkpoints/v3_ablation_<tag>/best.pt (resumable per variant!)
"""
from __future__ import annotations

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
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.colab.train_bbdm_v2 import BBDMPairDataset  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import gaussian_ssim_loss  # noqa: E402
from v2_新评价模型.src.generators.nucdab_bbdm import (  # noqa: E402
    ModelEMA,
    build_nucdab_diffusion,
    extract_nuclear_mask_from_he,
    nucdab_bbdm_loss,
    rgb_to_hed_torch,
)

OUT = ROOT / "v2_新评价模型" / "outputs"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = OUT / "index_v2.parquet"
IDX_MX = OUT / "index_mist_extra_markers.parquet"


VARIANTS = [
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
        "eval_etas": [(30, 0.0), (30, 0.35), (20, 1.0)],
    },
    {
        "tag": "A2_plus_nucmask",
        "schedule": "cosine", "var_scale": 0.35, "use_ema": True,
        "alpha_nuc": 3.0, "w_bg_dab": 0.4, "w_pix_dab": 0.0, "w_depth_dab": 0.0,
        "w_ssim": 0.0, "w_grad": 0.0,
        "eval_etas": [(30, 0.0), (30, 0.35)],
    },
    {
        "tag": "A3_plus_dabdepth",
        "schedule": "cosine", "var_scale": 0.35, "use_ema": True,
        "alpha_nuc": 3.0, "w_bg_dab": 0.4, "w_pix_dab": 0.5, "w_depth_dab": 0.5,
        "w_ssim": 0.0, "w_grad": 0.0,
        "eval_etas": [(30, 0.0), (30, 0.35)],
    },
    {
        "tag": "A4_full_nucdab",
        "schedule": "cosine", "var_scale": 0.35, "use_ema": True,
        "alpha_nuc": 3.0, "w_bg_dab": 0.4, "w_pix_dab": 0.5, "w_depth_dab": 0.5,
        "w_ssim": 0.15, "w_grad": 0.15,
        "eval_etas": [(30, 0.0), (50, 0.0), (30, 0.35), (30, 1.0)],
    },
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_wsi_stratified_subset(df_c: pd.DataFrame, fold: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic WSI-disjoint 30% train subset + 320-patch held-out eval set."""
    tr_full = df_c[df_c["oof_fold"] != fold].reset_index(drop=True)
    ev_full = df_c[df_c["oof_fold"] == fold].reset_index(drop=True)
    assert not (set(tr_full["wsi_id"].astype(str)) & set(ev_full["wsi_id"].astype(str))), "WSI LEAKAGE!"

    rng = np.random.default_rng(42)
    tr_parts = []
    for _, g in tr_full.groupby("wsi_id"):
        k = max(20, int(round(0.30 * len(g))))
        k = min(k, len(g))
        ii = np.sort(rng.choice(len(g), k, replace=False))
        tr_parts.append(g.iloc[ii])
    tr_sub = pd.concat(tr_parts, ignore_index=True)

    # 12 patches per held-out WSI (~300-360 patches) for crisp, fast evaluation across all 5 variants
    ev_parts = []
    for _, g in ev_full.groupby("wsi_id"):
        k = min(12, len(g))
        ii = np.sort(rng.choice(len(g), k, replace=False))
        ev_parts.append(g.iloc[ii])
    ev_sub = pd.concat(ev_parts, ignore_index=True)
    return tr_sub, ev_sub


def load_mist_er_subset(n_per_wsi: int = 3) -> pd.DataFrame:
    df = pd.read_parquet(IDX_MX)
    df = df[df["cohort"] == "MIST-ER"].reset_index(drop=True)
    rng = np.random.default_rng(42)
    parts = []
    for _, g in df.groupby("wsi_id"):
        k = min(n_per_wsi, len(g))
        parts.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    return pd.concat(parts, ignore_index=True)


class CenterCropPairDS(BBDMPairDataset):
    def __init__(self, df: pd.DataFrame, crop: int = 549):
        super().__init__(df, data_root=None, image_size=256, augment=False)
        self.crop = crop

    def _read_crop(self, p: str) -> np.ndarray:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        c = min(self.crop, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        im = im[y0:y0 + c, x0:x0 + c]
        return cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        he = self._read_crop(str(r["he_abs_path"]))
        ihc = self._read_crop(str(r["ihc_abs_path"]))
        return {
            "he": torch.from_numpy(he).permute(2, 0, 1).float() / 255.0,
            "ihc": torch.from_numpy(ihc).permute(2, 0, 1).float() / 255.0,
            "filename": str(r["filename"]),
            "wsi_id": str(r["wsi_id"]),
        }


@torch.no_grad()
def evaluate_sampler(
    diff,
    loader: DataLoader,
    fm2, fm2_mean, fm2_std,
    device: torch.device,
    steps: int,
    eta: float,
    k_draws: int = 1,
    save_first_n: int = 6,
) -> tuple[dict, list[np.ndarray]]:
    diff.model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    nuc_dab_pred, nuc_dab_gt = [], []
    whole_dab_err = []
    bg_false_dab = []
    ssim_vals, lap_pred_vals, lap_gt_vals = [], [], []
    cos_vr_vals = []
    dab_std_vals = []
    preview_imgs: list[np.ndarray] = []

    for bi, batch in enumerate(loader):
        he = batch["he"].to(device, non_blocking=True)
        ihc = batch["ihc"].to(device, non_blocking=True)
        draws = []
        for k in range(k_draws):
            gen = torch.Generator(device=device).manual_seed(42000 + bi * 10 + k)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p = diff.sample(he, steps=steps, eta=eta, generator=gen)
            draws.append(p.float())
        stack = torch.stack(draws, dim=0)  # (K, B, 3, H, W)
        pred = stack.mean(dim=0).clamp(0.0, 1.0)
        if k_draws > 1:
            d_st = torch.stack([rgb_to_hed_torch(d)[:, 2:3] for d in draws], dim=0).std(dim=0, unbiased=False)
            dab_std_vals.extend(d_st.mean(dim=(1, 2, 3)).cpu().numpy().tolist())

        roi, bg = extract_nuclear_mask_from_he(he, mode="nuclear")
        dab_p = rgb_to_hed_torch(pred)[:, 2:3]
        dab_g = rgb_to_hed_torch(ihc)[:, 2:3]

        denom = (roi + 0.05).sum(dim=(1, 2, 3)).clamp_min(1e-4)
        np_mean = ((dab_p * (roi + 0.05)).sum(dim=(1, 2, 3)) / denom).cpu().numpy()
        ng_mean = ((dab_g * (roi + 0.05)).sum(dim=(1, 2, 3)) / denom).cpu().numpy()
        nuc_dab_pred.extend(np_mean.tolist())
        nuc_dab_gt.extend(ng_mean.tolist())

        whole_dab_err.extend((dab_p.mean(dim=(1, 2, 3)) - dab_g.mean(dim=(1, 2, 3))).abs().cpu().numpy().tolist())
        bg_excess = (bg * F.relu(dab_p - dab_g)).sum(dim=(1, 2, 3)) / bg.sum(dim=(1, 2, 3)).clamp_min(1.0)
        bg_false_dab.extend(bg_excess.cpu().numpy().tolist())

        # Phikon-v2 semantic cosine similarity vs Real IHC
        p224 = F.interpolate(pred, size=(224, 224), mode="bilinear", align_corners=False)
        g224 = F.interpolate(ihc, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ep = F.normalize(fm2(pixel_values=(p224 - fm2_mean) / fm2_std).last_hidden_state[:, 0, :].float(), dim=-1)
            eg = F.normalize(fm2(pixel_values=(g224 - fm2_mean) / fm2_std).last_hidden_state[:, 0, :].float(), dim=-1)
        cos_vr_vals.extend((ep * eg).sum(dim=-1).cpu().numpy().tolist())

        p_np = pred.cpu().numpy()
        g_np = ihc.cpu().numpy()
        for j in range(len(he)):
            ssim_vals.append(1.0 - float(gaussian_ssim_loss(pred[j:j + 1], ihc[j:j + 1])))
            lp = float(cv2.Laplacian((p_np[j].mean(axis=0) * 255).astype(np.uint8), cv2.CV_32F).var())
            lg = float(cv2.Laplacian((g_np[j].mean(axis=0) * 255).astype(np.uint8), cv2.CV_32F).var())
            lap_pred_vals.append(lp)
            lap_gt_vals.append(lg)
            if len(preview_imgs) < save_first_n:
                preview_imgs.append((np.clip(p_np[j].transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8))

    nuc_dab_pred = np.asarray(nuc_dab_pred)
    nuc_dab_gt = np.asarray(nuc_dab_gt)
    whole_dab_err = np.asarray(whole_dab_err)
    met = {
        "steps": steps, "eta": eta, "k_draws": k_draws, "n_patches": int(len(nuc_dab_pred)),
        "nuc_dab_pearson": float(pearsonr(nuc_dab_pred, nuc_dab_gt).statistic),
        "nuc_dab_spearman": float(spearmanr(nuc_dab_pred, nuc_dab_gt).statistic),
        "whole_dab_mae": float(whole_dab_err.mean()),
        "bg_false_dab_mean": float(np.mean(bg_false_dab)),
        "ssim_mean": float(np.mean(ssim_vals)),
        "phikonv2_cos_vr": float(np.mean(cos_vr_vals)),
        "lap_ratio_vs_gt": float(np.mean(lap_pred_vals) / max(np.mean(lap_gt_vals), 1e-4)),
        "dab_std_mean": float(np.mean(dab_std_vals)) if dab_std_vals else 0.0,
    }
    if dab_std_vals:
        met["unc_vs_dab_err_spearman"] = float(spearmanr(dab_std_vals, whole_dab_err).statistic)
    return met, preview_imgs


def train_variant(
    vcfg: dict,
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 8,
) -> Path:
    run_dir = CKPT / f"v3_ablation_{vcfg['tag']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_p = run_dir / "best.pt"
    done_flag = run_dir / "DONE.txt"
    if best_p.exists() and done_flag.exists():
        print(f"[SKIP] {vcfg['tag']} already trained -> {best_p}", flush=True)
        return best_p

    set_seed(42)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    diff = build_nucdab_diffusion(schedule=vcfg["schedule"], var_scale=vcfg["var_scale"]).to(device)
    ema = ModelEMA(diff.model, decay=0.995) if vcfg["use_ema"] else None
    opt = torch.optim.AdamW(diff.model.parameters(), lr=1.2e-4, weight_decay=1e-2)

    tr_loader = DataLoader(
        BBDMPairDataset(tr_df, None, 256, augment=True),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True,
    )
    ev_loader = DataLoader(
        BBDMPairDataset(ev_df, None, 256, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(tr_loader) * epochs), eta_min=1e-6)

    loss_kw = {
        "roi_mode": "nuclear",
        "alpha_nuc": vcfg["alpha_nuc"],
        "w_bg_dab": vcfg["w_bg_dab"],
        "w_pix_dab": vcfg["w_pix_dab"],
        "w_depth_dab": vcfg["w_depth_dab"],
        "w_ssim": vcfg["w_ssim"],
        "w_grad": vcfg["w_grad"],
    }
    best_val = float("inf")
    t_all = time.time()
    print(f"\n=== TRAIN {vcfg['tag']} | n_tr={len(tr_df)} n_ev={len(ev_df)} ep={epochs} ===", flush=True)

    for ep in range(epochs):
        t0 = time.time()
        diff.model.train()
        tr_sum, n_st = 0.0, 0
        for batch in tr_loader:
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = nucdab_bbdm_loss(diff, ihc, he, **loss_kw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diff.model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(diff.model)
            tr_sum += float(loss.detach())
            n_st += 1

        # Eval using EMA weights if enabled
        orig_model = diff.model
        if ema is not None:
            diff.model = ema.ema
        diff.model.eval()
        val_sum, n_v = 0.0, 0
        with torch.no_grad():
            for batch in ev_loader:
                he = batch["he"].to(device, non_blocking=True)
                ihc = batch["ihc"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vl, _ = nucdab_bbdm_loss(diff, ihc, he, **loss_kw)
                val_sum += float(vl)
                n_v += 1
        val_loss = val_sum / max(1, n_v)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": diff.model.state_dict(), "vcfg": vcfg, "val_loss": best_val, "epoch": ep}, best_p)
        diff.model = orig_model

        if (ep + 1) in (1, 5, 10, 15, 20):
            print(f"  [{vcfg['tag']}] ep {ep+1:02d}/{epochs} | tr={tr_sum/n_st:.4f} val={val_loss:.4f} best={best_val:.4f} ({time.time()-t0:.1f}s)", flush=True)

    done_flag.write_text(f"best_val={best_val:.5f} sec={time.time()-t_all:.1f}\n", encoding="utf-8")
    print(f"Finished {vcfg['tag']} in {(time.time()-t_all)/60:.1f} min | best_val={best_val:.4f}", flush=True)
    return best_p


def make_visual_grid(
    he_list: list[np.ndarray],
    gt_list: list[np.ndarray],
    cols_dict: dict[str, list[np.ndarray]],
    out_path: Path,
) -> None:
    """Save clean annotated contact sheet: H&E | Real IHC | A0 | A1 | A2 | A3 | A4."""
    headers = ["H&E (Input)", "Real IHC (GT)"] + list(cols_dict.keys())
    n_rows = len(he_list)
    n_cols = len(headers)
    h, w = 256, 256
    hdr_h = 34
    canvas = np.full((hdr_h + n_rows * h, n_cols * w, 3), 255, dtype=np.uint8)
    for ci, title in enumerate(headers):
        cv2.putText(canvas, title, (ci * w + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    for ri in range(n_rows):
        row_imgs = [he_list[ri], gt_list[ri]] + [cols_dict[k][ri] for k in cols_dict]
        for ci, im in enumerate(row_imgs):
            canvas[hdr_h + ri * h:hdr_h + (ri + 1) * h, ci * w:(ci + 1) * w] = im
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(out_path))
    print(f"Saved visual ablation grid: {out_path}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    df_v2 = pd.read_parquet(IDX_V2)
    df_er = df_v2[df_v2["cohort"] == "IHC4BC-ER"].copy()
    tr_df, ev_df = make_wsi_stratified_subset(df_er, fold=0)
    mist_df = load_mist_er_subset(n_per_wsi=3)
    print(f"Subset ready: IHC4BC-ER train={len(tr_df)} ({tr_df['wsi_id'].nunique()} WSIs) | eval={len(ev_df)} ({ev_df['wsi_id'].nunique()} WSIs) | MIST-ER ext={len(mist_df)}", flush=True)

    # Load frozen Phikon-v2 once for fast semantic evaluation
    pv2_dir = ROOT / "预训练权重" / "phikon-v2"
    proc = AutoImageProcessor.from_pretrained(str(pv2_dir), local_files_only=True)
    fm2 = AutoModel.from_pretrained(str(pv2_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    fm2_mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    fm2_std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

    ev_loader = DataLoader(BBDMPairDataset(ev_df, None, 256, augment=False), batch_size=24, shuffle=False, num_workers=2, pin_memory=True)
    mist_loader = DataLoader(CenterCropPairDS(mist_df, crop=549), batch_size=24, shuffle=False, num_workers=2, pin_memory=True)

    # Extract 6 reference H&E & Real IHC patches for visual comparison (3 IHC4BC-ER + 3 MIST-ER)
    he_ref, gt_ref = [], []
    for ds_sub in (BBDMPairDataset(ev_df.head(3), None, 256, False), CenterCropPairDS(mist_df.head(3), 549)):
        for i in range(3):
            item = ds_sub[i]
            he_ref.append((item["he"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8))
            gt_ref.append((item["ihc"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8))

    all_results = {"train_n": int(len(tr_df)), "eval_ihc4bc_n": int(len(ev_df)), "eval_mist_n": int(len(mist_df)), "variants": {}}
    grid_cols: dict[str, list[np.ndarray]] = {}

    for vcfg in VARIANTS:
        ckpt_p = train_variant(vcfg, tr_df, ev_df, device, epochs=20, batch_size=8)
        diff = build_nucdab_diffusion(schedule=vcfg["schedule"], var_scale=vcfg["var_scale"]).to(device)
        st = torch.load(ckpt_p, map_location=device, weights_only=False)
        diff.model.load_state_dict(st["model"])
        diff.model.eval()

        v_res = {"val_loss": float(st["val_loss"]), "best_epoch": int(st["epoch"]), "ihc4bc_eval": [], "mist_ext_eval": []}
        best_pre_ihc, best_pre_mist = None, None
        for steps, eta in vcfg["eval_etas"]:
            k_d = 4 if eta > 0.0 else 1
            m_in, pre_in = evaluate_sampler(diff, ev_loader, fm2, fm2_mean, fm2_std, device, steps=steps, eta=eta, k_draws=k_d, save_first_n=3)
            m_ex, pre_ex = evaluate_sampler(diff, mist_loader, fm2, fm2_mean, fm2_std, device, steps=steps, eta=eta, k_draws=k_d, save_first_n=3)
            v_res["ihc4bc_eval"].append(m_in)
            v_res["mist_ext_eval"].append(m_ex)
            print(
                f"  [EVAL {vcfg['tag']:16s} s={steps:2d} eta={eta:.2f} K={k_d}] "
                f"IN: nuc_r={m_in['nuc_dab_pearson']:.3f} bgDAB={m_in['bg_false_dab_mean']:.4f} SSIM={m_in['ssim_mean']:.3f} cos={m_in['phikonv2_cos_vr']:.3f} lapR={m_in['lap_ratio_vs_gt']:.2f} | "
                f"MIST: nuc_r={m_ex['nuc_dab_pearson']:.3f} bgDAB={m_ex['bg_false_dab_mean']:.4f} SSIM={m_ex['ssim_mean']:.3f} cos={m_ex['phikonv2_cos_vr']:.3f}",
                flush=True,
            )
            # Use canonical preview setting per variant (A0: s=20,eta=1.0; A1..A4: s=30,eta=0.0)
            if (vcfg["tag"] == "A0_base_v2" and steps == 20 and eta == 1.0) or (vcfg["tag"] != "A0_base_v2" and steps == 30 and eta == 0.0):
                best_pre_ihc, best_pre_mist = pre_in, pre_ex
        if best_pre_ihc is not None and best_pre_mist is not None:
            grid_cols[vcfg["tag"]] = best_pre_ihc + best_pre_mist
        all_results["variants"][vcfg["tag"]] = v_res
        del diff
        torch.cuda.empty_cache()

    make_visual_grid(he_ref, gt_ref, grid_cols, OUT / "v3_nucdab_ablation_grid.png")
    out_p = OUT / "v3_nucdab_ablation_summary.json"
    out_p.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
