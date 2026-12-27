"""Evaluate fused Dual-Cycle (Blurry G_rev_ResUNet + Sharp G_rev_ASP) on our
flagship 2nd-biomarker external benchmark: IHC4BC-ER -> MIST-ER (55 external WSIs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import (  # noqa: E402
    CYC_COLS,
    FM_COLS,
    PHYS_COLS,
    add_fm_pca_cols,
    eval_feature_set,
    paired_wsi_bootstrap_delta_rho,
)
from v2_新评价模型.src.generators.cut_asp import ResnetGenerator, gaussian_ssim_loss, sobel_gradient_loss  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
IDX_V2 = pd.read_parquet(OUT / "index_v2.parquet")
IDX_MX = pd.read_parquet(OUT / "index_mist_extra_markers.parquet")


def read_crop_256(p: str, crop: int | None = None) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if crop is not None:
        h, w = im.shape[:2]
        c = min(crop, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        im = im[y0:y0 + c, x0:x0 + c]
    if im.shape[0] != 256 or im.shape[1] != 256:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    return im


class PairRevDS(Dataset):
    def __init__(self, df: pd.DataFrame, vihc_dir: Path, crop: int | None = None):
        self.df = df.reset_index(drop=True)
        self.vihc_dir = vihc_dir
        self.crop = crop

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        he = read_crop_256(str(r["he_abs_path"]), self.crop)
        vi = read_crop_256(str(self.vihc_dir / (Path(str(r["filename"])).stem + ".jpg")), None)
        return {
            "he": torch.from_numpy(he).permute(2, 0, 1).float() / 255.0,
            "vi": torch.from_numpy(vi).permute(2, 0, 1).float() / 255.0,
            "filename": str(r["filename"]),
        }


def load_grev_asp(path: Path, device: torch.device) -> ResnetGenerator:
    st = torch.load(path, map_location=device, weights_only=False)
    a = st.get("args", {})
    m = ResnetGenerator(3, 3, ngf=int(a.get("ngf", 64)), n_blocks=int(a.get("n_blocks", 9))).to(device)
    m.load_state_dict(st["gen"])
    m.eval()
    return m


def compute_cyc(model: torch.nn.Module, df: pd.DataFrame, vdir: Path, device: torch.device, crop: int | None = None) -> pd.DataFrame:
    loader = DataLoader(PairRevDS(df, vdir, crop=crop), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rows = []
    with torch.no_grad():
        for b in tqdm(loader, desc=f"grev_asp {vdir.name}", leave=False):
            he = b["he"].to(device, non_blocking=True)
            vi = b["vi"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                rec = model(vi)
            diff = (rec.float() - he.float()).abs().mean(dim=1)
            l1 = diff.mean(dim=(1, 2)).cpu().numpy()
            p90 = torch.quantile(diff.flatten(1), 0.9, dim=1).cpu().numpy()
            for j, fn in enumerate(b["filename"]):
                rows.append({
                    "filename": fn,
                    "asp_cyc_l1": float(l1[j]),
                    "asp_cyc_p90": float(p90[j]),
                    "asp_cyc_grad": float(sobel_gradient_loss(rec[j:j + 1].float(), he[j:j + 1].float())),
                    "asp_cyc_ssim": float(gaussian_ssim_loss(rec[j:j + 1].float(), he[j:j + 1].float())),
                })
    return pd.DataFrame(rows)


ASP_CYC_COLS = ["asp_cyc_l1", "asp_cyc_p90", "asp_cyc_grad", "asp_cyc_ssim"]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0 = load_grev_asp(CKPT / "grev_asp_IHC4BC-ER_fold0" / "best_gen.pt", device)
    m1 = load_grev_asp(CKPT / "grev_asp_IHC4BC-ER_fold1" / "best_gen.pt", device)

    results = {}
    for gen in ("resunet", "asp"):
        # Compute sharp G_rev_ASP cycle features strictly OOF on IHC4BC-ER & ZS on MIST-ER
        sub_tr = IDX_V2[IDX_V2["cohort"] == "IHC4BC-ER"]
        v_tr = EXPORTS / f"IHC4BC-ER_{gen}"
        c_tr = pd.concat([
            compute_cyc(m0, sub_tr[sub_tr["oof_fold"] == 0], v_tr, device),
            compute_cyc(m1, sub_tr[sub_tr["oof_fold"] == 1], v_tr, device),
        ], ignore_index=True)
        c_tr.to_parquet(CACHE / f"grev_asp_cyc_IHC4BC-ER_{gen}.parquet", index=False)

        sub_te = IDX_MX[IDX_MX["cohort"] == "MIST-ER"]
        v_te = EXPORTS / f"MIST-ER_{gen}_zs"
        c_te = compute_cyc(m0, sub_te, v_te, device, crop=549)
        c_te.to_parquet(CACHE / f"grev_asp_cyc_MIST-ER_{gen}.parquet", index=False)

        df_tr = pd.read_parquet(CACHE / f"features_IHC4BC-ER_{gen}_phikonv2.parquet").merge(c_tr, on="filename", how="inner")
        df_te = pd.read_parquet(CACHE / f"features_MIST-ER_{gen}_phikonv2.parquet").merge(c_te, on="filename", how="inner")
        df_tr, df_te, pca_cols = add_fm_pca_cols(
            df_tr, df_te,
            str(CACHE / f"embeddings_IHC4BC-ER_{gen}_phikonv2.npz"),
            str(CACHE / f"embeddings_MIST-ER_{gen}_phikonv2.npz"),
            n_components=16,
        )

        # Evaluate Dual-Cycle (ResUNet + ASP) vs Blurry-only vs Sharp-only vs baselines
        e_te = df_te["abs_dab_error"].to_numpy()
        w_te = df_te["wsi_id"].astype(str).to_numpy()
        s_br = -df_te["vihc_brightness"].to_numpy()
        s_vd = df_te["vihc_dab_hed"].to_numpy()

        c_blur = FM_COLS + pca_cols + CYC_COLS + PHYS_COLS
        c_sharp = FM_COLS + pca_cols + ASP_CYC_COLS + PHYS_COLS
        c_dual = FM_COLS + pca_cols + CYC_COLS + ASP_CYC_COLS + PHYS_COLS

        p_blur, m_blur = eval_feature_set(df_tr, df_te, c_blur, "abs_dab_error", mode="rank_ortho")
        p_sharp, m_sharp = eval_feature_set(df_tr, df_te, c_sharp, "abs_dab_error", mode="rank_ortho")
        p_dual, m_dual = eval_feature_set(df_tr, df_te, c_dual, "abs_dab_error", mode="rank_ortho")
        p_mse, m_mse = eval_feature_set(df_tr, df_te, c_dual, "abs_dab_error", mode="mse_global")

        results[gen] = {
            "dual_cycle_full": m_dual,
            "blurry_grev_only": m_blur,
            "sharp_grev_only": m_sharp,
            "mse_global_dual_cycle": m_mse,
            "only_sharp_cyc_raw_spearman": eval_head_b_metrics(e_te, df_te["asp_cyc_l1"].to_numpy(), w_te)["within_wsi_spearman_mean"],
            "only_blurry_cyc_raw_spearman": eval_head_b_metrics(e_te, df_te["cyc_l1_mean"].to_numpy(), w_te)["within_wsi_spearman_mean"],
            "dual_vs_blurry": paired_wsi_bootstrap_delta_rho(e_te, p_dual, p_blur, w_te),
            "dual_vs_sharp": paired_wsi_bootstrap_delta_rho(e_te, p_dual, p_sharp, w_te),
            "dual_vs_neg_brightness": paired_wsi_bootstrap_delta_rho(e_te, p_dual, s_br, w_te),
            "dual_vs_raw_vdab": paired_wsi_bootstrap_delta_rho(e_te, p_dual, s_vd, w_te),
            "dual_vs_mse_global": paired_wsi_bootstrap_delta_rho(e_te, p_dual, p_mse, w_te),
        }
        print(
            f"[ER DUAL-CYCLE] {gen:7s} | dual={m_dual['within_wsi_spearman_mean']:+.3f} "
            f"(red20={m_dual['rel_error_reduction_20pct_review']*100:.2f}%) "
            f"| blur={m_blur['within_wsi_spearman_mean']:+.3f} | sharp={m_sharp['within_wsi_spearman_mean']:+.3f} "
            f"| mse={m_mse['within_wsi_spearman_mean']:+.3f} "
            f"| vs -br d={results[gen]['dual_vs_neg_brightness']['delta_rho']:+.3f} {results[gen]['dual_vs_neg_brightness']['ci95']}"
        )

    out_p = OUT / "er_dual_cycle_fusion.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
