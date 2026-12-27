"""v3.5 Pillar 3 (FT-3): Target-Domain Generator Fine-Tuning Experiment on External MIST-HER2.

Directly answers: 'When cross-dataset zero-shot virtual staining underperforms, how much
does few-shot target-center generator fine-tuning (3 WSIs / 8 WSIs) improve visual/DAB
fidelity, frozen FM manifold alignment, AND does our reference-free auditor still catch
residual failures on the fine-tuned generator?'

Protocol (strictly WSI-disjoint, 0 CU, 0 MB network traffic, ~10-12 min on RTX 4060 Ti):
  - Base model: Source-trained ASP (`checkpoints/asp_IHC4BC-HER2_fold0/last.pt`),
                ZERO exposure to MIST-HER2.
  - External cohort: MIST-HER2 (61 WSIs, FOV-matched 549 -> 256 px).
      * Calibration pool: 8 deterministic WSIs (nested: first 3 WSIs -> 8 WSIs).
      * Held-out evaluation set: 53 STRICTLY DISJOINT WSIs (20 stratified patches/WSI = ~1,040 patches)
        for fast, exact apples-to-apples evaluation across N_ft in {0, 3, 8} WSIs!
  - Evaluates for each N_ft in {0, 3, 8}:
      1. Stain & Structural Fidelity: whole DAB MAE, within-WSI DAB Pearson r, SSIM, Laplacian sharpness
      2. Frozen Foundation Model Semantics: Phikon-v2 & Phikon-v1 cos(vIHC, Real IHC)
      3. Manifold Misalignment Check: frozen Real-IHC WSI-level HER2-high/low probe AUROC
         (real IHC vs native H&E vs vIHC->real_probe!)
      4. Reference-Free Auditor Continuity: Cross-FM (Phikon-v2 -> err_v1), Multi-Texture,
         and Unsupervised Stain-Agnostic z_BAF performance on residual failures!

Outputs:
  - v2_新评价模型/outputs/v35_ft3_generator_finetune_summary.json
  - v2_新评价模型/outputs/v35_ft3_generator_finetune_grid.png
"""
from __future__ import annotations

import copy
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
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import (  # noqa: E402
    PatchNCELoss,
    adaptive_patch_weights,
    build_asp_models,
    gaussian_ssim_loss,
    sobel_gradient_loss,
)
from v2_新评价模型.src.generators.nucdab_bbdm import rgb_to_hed_torch  # noqa: E402

OUT = ROOT / "v2_新评价模型" / "outputs"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
CKPT_ASP = ROOT / "v2_新评价模型" / "checkpoints" / "asp_IHC4BC-HER2_fold0" / "last.pt"
IDX_V2 = OUT / "index_v2.parquet"
PV1_DIR = ROOT / "预训练权重" / "phikon"
PV2_DIR = ROOT / "预训练权重" / "phikon-v2"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MistCropPairDS(Dataset):
    def __init__(self, df: pd.DataFrame, crop: int = 549, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.crop = crop
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def _read(self, p: str) -> np.ndarray:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        c = min(self.crop, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        im = im[y0:y0 + c, x0:x0 + c]
        return cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        he = self._read(str(r["he_abs_path"]))
        ihc = self._read(str(r["ihc_abs_path"]))
        if self.augment:
            if random.random() < 0.5:
                he, ihc = np.flip(he, 1), np.flip(ihc, 1)
            if random.random() < 0.5:
                he, ihc = np.flip(he, 0), np.flip(ihc, 0)
            k = random.randint(0, 3)
            if k:
                he, ihc = np.rot90(he, k), np.rot90(ihc, k)
            he, ihc = np.ascontiguousarray(he), np.ascontiguousarray(ihc)
        return {
            "he": torch.from_numpy(he).permute(2, 0, 1).float() / 255.0,
            "ihc": torch.from_numpy(ihc).permute(2, 0, 1).float() / 255.0,
            "filename": str(r["filename"]),
            "wsi_id": str(r["wsi_id"]),
        }


def load_fm(model_dir: Path, device: torch.device):
    proc = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    return model, mean, std


@torch.no_grad()
def encode_fm(model, x01: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    x = F.interpolate(x01.float(), size=(224, 224), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hs = model(pixel_values=x).last_hidden_state.float()
    return F.normalize(hs[:, 0, :], dim=-1), F.normalize(hs[:, 1:, :], dim=-1)


def finetune_asp_on_target(base_state: dict, tr_df: pd.DataFrame, device: torch.device, epochs: int = 12, lr: float = 1e-4):
    """Fine-tune source-pretrained ASP generator on N_ft target-center WSIs."""
    set_seed(42)
    ra = base_state.get("args", {})
    gen, disc, net_f = build_asp_models(ngf=int(ra.get("ngf", 64)), n_blocks=int(ra.get("n_blocks", 9)), ndf=64, nce_dim=256)
    gen.load_state_dict(base_state["gen"])
    disc.load_state_dict(base_state["disc"])
    net_f.load_state_dict(base_state["net_f"])
    gen, disc, net_f = gen.to(device), disc.to(device), net_f.to(device)
    if epochs <= 0 or len(tr_df) == 0:
        gen.eval()
        return gen

    nce_crit = PatchNCELoss(temperature=0.07)
    opt_g = torch.optim.Adam(list(gen.parameters()) + list(net_f.parameters()), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    loader = DataLoader(MistCropPairDS(tr_df, crop=549, augment=True), batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    t0 = time.time()
    for ep in range(epochs):
        gen.train(); disc.train(); net_f.train()
        decay = 1.0 - 0.8 * (ep / max(1, epochs - 1))
        for opt in (opt_g, opt_d):
            for pg in opt.param_groups:
                pg["lr"] = lr * decay
        for batch in loader:
            he = batch["he"].to(device, non_blocking=True)
            ihc = batch["ihc"].to(device, non_blocking=True)
            bsz = he.shape[0]

            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    fake_d = gen(he)
                pr = disc(ihc)
                pf = disc(fake_d)
                ld = 0.5 * (F.mse_loss(pr, torch.ones_like(pr)) + F.mse_loss(pf, torch.zeros_like(pf)))
            ld.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fake = gen(he)
                l_gan = F.mse_loss(disc(fake), torch.ones_like(pf))
                fq_r = gen.encode_features(fake)
                with torch.no_grad():
                    fk_r = gen.encode_features(he)
                fq, pids = net_f(fq_r, num_patches=128, patch_ids=None)
                fk, _ = net_f(fk_r, num_patches=128, patch_ids=pids)
                l_nce = sum(nce_crit(a.float(), b.float(), pids[i].numel(), bsz) for i, (a, b) in enumerate(zip(fq, fk))) / len(fq)
                w_asp = adaptive_patch_weights(fake.float(), ihc.float(), tau=0.2)
                l_l1 = ((fake.float() - ihc.float()).abs() * w_asp).mean()
                l_ss = gaussian_ssim_loss(fake.float(), ihc.float())
                l_gr = sobel_gradient_loss(fake.float(), ihc.float())
                lg = l_gan.float() + 1.0 * l_nce + 10.0 * l_l1 + 2.0 * l_ss + 2.0 * l_gr
            lg.backward()
            torch.nn.utils.clip_grad_norm_(list(gen.parameters()) + list(net_f.parameters()), 5.0)
            opt_g.step()
    print(f"  Fine-tuned ASP on {len(tr_df)} target patches ({epochs} ep) in {time.time()-t0:.1f}s", flush=True)
    del disc, net_f, opt_g, opt_d
    torch.cuda.empty_cache()
    gen.eval()
    return gen


def eval_wsi_manifold_probe(emb_real: np.ndarray, emb_eval: np.ndarray, wsi_ids: np.ndarray, dab_real: np.ndarray) -> float:
    """5-fold WSI-level frozen real-IHC probe AUROC (HER2-high vs HER2-low WSIs by median real DAB)."""
    uniq = np.unique(wsi_ids)
    wr, we, wd = [], [], []
    for w in uniq:
        m = wsi_ids == w
        r = emb_real[m].mean(axis=0)
        v = emb_eval[m].mean(axis=0)
        wr.append(r / (np.linalg.norm(r) + 1e-8))
        we.append(v / (np.linalg.norm(v) + 1e-8))
        wd.append(float(dab_real[m].mean()))
    Wr, We, Wd = np.asarray(wr), np.asarray(we), np.asarray(wd)
    y = (Wd >= np.median(Wd)).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros(len(y))
    for tr, te in skf.split(Wr, y):
        sc = StandardScaler().fit(Wr[tr])
        clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(Wr[tr]), y[tr])
        probs[te] = clf.predict_proba(sc.transform(We[te]))[:, 1]
    return float(roc_auc_score(y, probs))


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_v2 = pd.read_parquet(IDX_V2)
    df_mist = df_v2[df_v2["cohort"] == "MIST-HER2"].copy()

    # Load pure-H&E BAF expectation (mu_he, sigma_total) cached in Phase 1B for MIST-HER2!
    baf_m = pd.read_parquet(CACHE / "baf_aleatoric_MIST-HER2.parquet")[["filename", "mu_he", "sigma_total"]].copy()
    baf_m["filename"] = baf_m["filename"].astype(str)
    df_mist["filename"] = df_mist["filename"].astype(str)
    df_mist = df_mist.merge(baf_m, on="filename", how="inner")

    uniq_w = np.sort(df_mist["wsi_id"].astype(str).unique())
    rng = np.random.default_rng(42)
    perm_w = rng.permutation(uniq_w)
    cal_wsis_8 = list(perm_w[:8])
    cal_wsis_3 = cal_wsis_8[:3]
    eval_wsis = set(perm_w[8:].tolist())

    # Build held-out 53-WSI stratified eval set (20 patches / WSI -> ~1,040 patches, strictly zero overlap!)
    ev_parts = []
    for w in sorted(eval_wsis):
        g = df_mist[df_mist["wsi_id"].astype(str) == w]
        k = min(20, len(g))
        ev_parts.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    ev_df = pd.concat(ev_parts, ignore_index=True)
    assert not (set(cal_wsis_8) & set(ev_df["wsi_id"].astype(str))), "WSI LEAKAGE!"
    print(f"MIST-HER2 FT-3 split: cal3={len(df_mist[df_mist['wsi_id'].isin(cal_wsis_3)])} (3 WSIs) | cal8={len(df_mist[df_mist['wsi_id'].isin(cal_wsis_8)])} (8 WSIs) | held-out eval={len(ev_df)} ({ev_df['wsi_id'].nunique()} WSIs)", flush=True)

    base_state = torch.load(CKPT_ASP, map_location="cpu", weights_only=False)
    ev_loader = DataLoader(MistCropPairDS(ev_df, crop=549, augment=False), batch_size=24, shuffle=False, num_workers=2, pin_memory=True)

    # Pre-load eval images & frozen FMs for fast apples-to-apples comparison
    fm2, m2, s2 = load_fm(PV2_DIR, device)
    fm1, m1, s1 = load_fm(PV1_DIR, device)

    # Pick 4 high-DAB held-out patches for visual before/after strip
    he_ref, gt_ref = [], []
    eval_results = {}
    vis_cols = {}

    for label, cal_wsis, eps in [
        ("FT0_ZeroShot", [], 0),
        ("FT3_3WSIs", cal_wsis_3, 12),
        ("FT8_8WSIs", cal_wsis_8, 12),
    ]:
        print(f"\n=== Running {label} (N_ft_wsis={len(cal_wsis)}, epochs={eps}) ===", flush=True)
        tr_sub = df_mist[df_mist["wsi_id"].astype(str).isin(cal_wsis)].reset_index(drop=True) if cal_wsis else df_mist.iloc[:0]
        # Offload FMs to CPU during ASP fine-tuning to keep 16 GB VRAM clean
        fm1.to("cpu"); fm2.to("cpu"); torch.cuda.empty_cache()
        gen = finetune_asp_on_target(base_state, tr_sub, device, epochs=eps, lr=1e-4)
        fm1.to(device); fm2.to(device)

        e2_he, e2_re, e2_vi = [], [], []
        e1_re, e1_vi = [], []
        dab_r, dab_v, ssim_v, lap_v = [], [], [], []
        pt_p90_v = []
        wsis_l, fns_l = [], []
        pre_imgs = []

        with torch.no_grad():
            for batch in ev_loader:
                he = batch["he"].to(device, non_blocking=True)
                ihc = batch["ihc"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = gen(he).float().clamp(0.0, 1.0)
                dr = rgb_to_hed_torch(ihc)[:, 2:3].mean(dim=(1, 2, 3)).cpu().numpy()
                dv = rgb_to_hed_torch(pred)[:, 2:3].mean(dim=(1, 2, 3)).cpu().numpy()
                dab_r.extend(dr.tolist())
                dab_v.extend(dv.tolist())

                c2h, t2h = encode_fm(fm2, he, m2, s2)
                c2r, _ = encode_fm(fm2, ihc, m2, s2)
                c2v, t2v = encode_fm(fm2, pred, m2, s2)
                c1r, _ = encode_fm(fm1, ihc, m1, s1)
                c1v, _ = encode_fm(fm1, pred, m1, s1)

                e2_he.append(c2h.cpu().numpy())
                e2_re.append(c2r.cpu().numpy())
                e2_vi.append(c2v.cpu().numpy())
                e1_re.append(c1r.cpu().numpy())
                e1_vi.append(c1v.cpu().numpy())
                pt_d = 1.0 - (t2h * t2v).sum(dim=-1)
                pt_p90_v.extend(torch.quantile(pt_d, 0.90, dim=-1).cpu().numpy().tolist())

                p_np = pred.cpu().numpy()
                h_np = he.cpu().numpy()
                g_np = ihc.cpu().numpy()
                for j in range(len(he)):
                    ssim_v.append(1.0 - float(gaussian_ssim_loss(pred[j:j + 1], ihc[j:j + 1])))
                    lap_v.append(float(cv2.Laplacian((p_np[j].mean(0) * 255).astype(np.uint8), cv2.CV_32F).var()))
                    if len(pre_imgs) < 4:
                        pre_imgs.append((p_np[j].transpose(1, 2, 0) * 255).round().astype(np.uint8))
                        if label == "FT0_ZeroShot":
                            he_ref.append((h_np[j].transpose(1, 2, 0) * 255).round().astype(np.uint8))
                            gt_ref.append((g_np[j].transpose(1, 2, 0) * 255).round().astype(np.uint8))
                wsis_l.extend(batch["wsi_id"])
                fns_l.extend(batch["filename"])

        vis_cols[label] = pre_imgs
        E2h = np.concatenate(e2_he, axis=0)
        E2r = np.concatenate(e2_re, axis=0)
        E2v = np.concatenate(e2_vi, axis=0)
        E1r = np.concatenate(e1_re, axis=0)
        E1v = np.concatenate(e1_vi, axis=0)
        dr = np.asarray(dab_r, dtype=np.float32)
        dv = np.asarray(dab_v, dtype=np.float32)
        wsis_a = np.asarray(wsis_l, dtype=str)

        cos_v2_vr = float((E2v * E2r).sum(1).mean())
        cos_v1_vr = float((E1v * E1r).sum(1).mean())
        err_v1 = 1.0 - (E1v * E1r).sum(1)
        dab_under = np.maximum(0.0, dr - dv)

        # Manifold probe AUROC (real IHC, native H&E, vIHC -> frozen real-IHC probe!)
        auc_real = eval_wsi_manifold_probe(E2r, E2r, wsis_a, dr)
        auc_he = eval_wsi_manifold_probe(E2r, E2h, wsis_a, dr)
        auc_v2r = eval_wsi_manifold_probe(E2r, E2v, wsis_a, dr)

        # Reference-Free Auditor Continuity on this generator!
        xfm_score = 1.0 - (E2h * E2v).sum(1)
        pt_p90_a = np.asarray(pt_p90_v, dtype=np.float32)
        mu_he = ev_df["mu_he"].to_numpy(dtype=np.float32)
        sg_he = ev_df["sigma_total"].to_numpy(dtype=np.float32) + 0.01
        z_und = np.zeros(len(ev_df), dtype=np.float32)
        for w in np.unique(wsis_a):
            m = wsis_a == w
            z_und[m] = ((mu_he[m] - mu_he[m].mean()) - (dv[m] - dv[m].mean())) / sg_he[m]

        m_xfm_v1 = eval_head_b_metrics(err_v1, xfm_score, wsis_a)
        m_pt_v1 = eval_head_b_metrics(err_v1, pt_p90_a, wsis_a)
        m_zbaf_und = eval_head_b_metrics(dab_under, z_und, wsis_a)

        rec = {
            "n_ft_wsis": len(cal_wsis),
            "n_ft_patches": len(tr_sub),
            "n_eval_wsis": int(len(np.unique(wsis_a))),
            "n_eval_patches": int(len(dr)),
            "dab_mae": float(np.abs(dv - dr).mean()),
            "dab_pearson_global": float(pearsonr(dv, dr).statistic),
            "dab_spearman_within_wsi": eval_head_b_metrics(dr, dv, wsis_a)["within_wsi_spearman_mean"],
            "ssim_mean": float(np.mean(ssim_v)),
            "lap_var_mean": float(np.mean(lap_v)),
            "phikonv2_cos_vr": cos_v2_vr,
            "phikonv1_cos_vr": cos_v1_vr,
            "manifold_probe_real_auroc": auc_real,
            "manifold_probe_he_auroc": auc_he,
            "manifold_probe_vihc_to_real_auroc": auc_v2r,
            "audit_cross_fm_on_err_v1_rho": m_xfm_v1["within_wsi_spearman_mean"],
            "audit_patchtok_p90_on_err_v1_rho": m_pt_v1["within_wsi_spearman_mean"],
            "audit_zbaf_on_dab_under_rho": m_zbaf_und["within_wsi_spearman_mean"],
            "audit_zbaf_on_dab_under_red20_pct": round(m_zbaf_und["rel_error_reduction_20pct_review"] * 100.0, 2),
        }
        eval_results[label] = rec
        print(
            f"  [FT3 {label:12s}] DAB_MAE={rec['dab_mae']:.4f} r={rec['dab_pearson_global']:.3f} SSIM={rec['ssim_mean']:.3f} "
            f"| pv2_cos={cos_v2_vr:.3f} | Probe(real={auc_real:.3f}, HE={auc_he:.3f}, v->r={auc_v2r:.3f}) "
            f"| Audit: XFM->v1={rec['audit_cross_fm_on_err_v1_rho']:+.3f}, PatchTok->v1={rec['audit_patchtok_p90_on_err_v1_rho']:+.3f}, zBAF->und={rec['audit_zbaf_on_dab_under_rho']:+.3f}",
            flush=True,
        )
        del gen
        torch.cuda.empty_cache()

    # Save visual comparison grid
    headers = ["H&E (MIST)", "Real MIST-HER2", "Zero-Shot ASP (0 WSI)", "Fine-Tuned (3 WSIs)", "Fine-Tuned (8 WSIs)"]
    H, W = 256, 256
    canvas = np.full((34 + 4 * H, len(headers) * W, 3), 255, dtype=np.uint8)
    for ci, htxt in enumerate(headers):
        cv2.putText(canvas, htxt, (ci * W + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 1, cv2.LINE_AA)
    for ri in range(4):
        row_im = [he_ref[ri], gt_ref[ri], vis_cols["FT0_ZeroShot"][ri], vis_cols["FT3_3WSIs"][ri], vis_cols["FT8_8WSIs"][ri]]
        for ci, im in enumerate(row_im):
            canvas[34 + ri * H:34 + (ri + 1) * H, ci * W:(ci + 1) * W] = im
    grid_p = OUT / "v35_ft3_generator_finetune_grid.png"
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(grid_p))

    out_p = OUT / "v35_ft3_generator_finetune_summary.json"
    out_p.write_text(json.dumps({"results": eval_results, "elapsed_sec": time.time() - t_all}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL FT-3 DONE in {(time.time()-t_all)/60:.1f} min -> {out_p} & {grid_p}", flush=True)


if __name__ == "__main__":
    main()
