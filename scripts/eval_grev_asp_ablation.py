"""Compare blurry L1 G_rev_ResUNet vs sharp PatchNCE G_rev_ASP cycle-consistency
errors strictly out-of-fold on IHC4BC-HER2 and zero-shot on MIST-HER2 / HER2match
across all 4 HER2 generators and all error modes.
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
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import ResnetGenerator, gaussian_ssim_loss, sobel_gradient_loss  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CKPT = ROOT / "v2_新评价模型" / "checkpoints"
INDEX = pd.read_parquet(OUT / "index_v2.parquet")


def read_256(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[0] != 256 or im.shape[1] != 256:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    return im


class PairRevDS(Dataset):
    def __init__(self, df: pd.DataFrame, vihc_dir: Path):
        self.df = df.reset_index(drop=True)
        self.vihc_dir = vihc_dir

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        he = read_256(str(r["he_abs_path"]))
        vi = read_256(str(self.vihc_dir / (Path(str(r["filename"])).stem + ".jpg")))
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


def compute_cycle_df(model: torch.nn.Module, df: pd.DataFrame, vihc_dir: Path, device: torch.device) -> pd.DataFrame:
    loader = DataLoader(PairRevDS(df, vihc_dir), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    rows = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.no_grad():
        for b in tqdm(loader, desc=f"grev_asp {vihc_dir.name}", leave=False):
            he = b["he"].to(device, non_blocking=True)
            vi = b["vi"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                rec = model(vi)
            diff = (rec.float() - he.float()).abs().mean(dim=1)
            l1 = diff.mean(dim=(1, 2)).cpu().numpy()
            p90 = torch.quantile(diff.flatten(1), 0.9, dim=1).cpu().numpy()
            for j, fn in enumerate(b["filename"]):
                g = float(sobel_gradient_loss(rec[j:j + 1].float(), he[j:j + 1].float()))
                s = float(gaussian_ssim_loss(rec[j:j + 1].float(), he[j:j + 1].float()))
                rows.append({"filename": fn, "asp_cyc_l1": float(l1[j]), "asp_cyc_p90": float(p90[j]), "asp_cyc_grad": g, "asp_cyc_ssim": s})
    return pd.DataFrame(rows)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0 = load_grev_asp(CKPT / "grev_asp_IHC4BC-HER2_fold0" / "best_gen.pt", device)
    m1 = load_grev_asp(CKPT / "grev_asp_IHC4BC-HER2_fold1" / "best_gen.pt", device)

    jobs = [
        ("IHC4BC-HER2", "resunet", EXPORTS / "IHC4BC-HER2_resunet", True),
        ("IHC4BC-HER2", "asp", EXPORTS / "IHC4BC-HER2_asp", True),
        ("IHC4BC-HER2", "asp_bci", EXPORTS / "IHC4BC-HER2_asp_bci_zs", True),
        ("IHC4BC-HER2", "asp_mist", EXPORTS / "IHC4BC-HER2_asp_mist_zs", True),
        ("MIST-HER2", "resunet", EXPORTS / "MIST-HER2_resunet_zs", False),
        ("MIST-HER2", "asp", EXPORTS / "MIST-HER2_asp_zs", False),
        ("MIST-HER2", "asp_bci", EXPORTS / "MIST-HER2_asp_bci_zs", False),
        ("HER2match", "resunet", EXPORTS / "HER2match_resunet_zs", False),
        ("HER2match", "asp", EXPORTS / "HER2match_asp_zs", False),
        ("HER2match", "asp_mist", EXPORTS / "HER2match_asp_mist_zs", False),
    ]

    summary = []
    for coh, gen, vdir, oof in jobs:
        feat_p = CACHE / f"features_{coh}_{gen}_phikonv2.parquet"
        if not feat_p.exists() or not vdir.exists():
            continue
        sub = INDEX[INDEX["cohort"] == coh].copy()
        if oof:
            c0 = compute_cycle_df(m0, sub[sub["oof_fold"] == 0], vdir, device)
            c1 = compute_cycle_df(m1, sub[sub["oof_fold"] == 1], vdir, device)
            cyc_asp = pd.concat([c0, c1], ignore_index=True)
        else:
            cyc_asp = compute_cycle_df(m0, sub, vdir, device)
        cyc_asp.to_parquet(CACHE / f"grev_asp_cyc_{coh}_{gen}.parquet", index=False)

        base = pd.read_parquet(feat_p)
        base["filename"] = base["filename"].astype(str)
        m = base.merge(cyc_asp, on="filename", how="inner")
        m["dab_under"] = np.maximum(0.0, m["real_dab_hed"] - m["vihc_dab_hed"])
        m["err_v2"] = 1.0 - m["fm_cos_vihc_real"]
        # Attach phikonv1 semantic error if cached
        p_v1 = CACHE / f"embeddings_{coh}_{gen}_phikonv1.npz"
        if p_v1.exists():
            z1 = np.load(p_v1, allow_pickle=True)
            d1 = pd.DataFrame({"filename": z1["filename"].astype(str), "err_v1": 1.0 - (z1["vihc_emb"].astype(np.float32) * z1["real_emb"].astype(np.float32)).sum(1)})
            m = m.merge(d1, on="filename", how="inner")
        w = m["wsi_id"].astype(str).to_numpy()
        for tgt in ("abs_dab_error", "dab_under", "err_v2", "err_v1"):
            if tgt not in m.columns:
                continue
            e = m[tgt].to_numpy()
            b = paired_wsi_bootstrap_delta_rho(e, m["asp_cyc_l1"].to_numpy(), m["cyc_l1_mean"].to_numpy(), w)
            rec = {
                "cohort": coh, "generator": gen, "target": tgt,
                "rho_grev_asp_l1": b["rho_a"],
                "rho_grev_resunet_l1": b["rho_b"],
                "delta_asp_minus_resunet": b["delta_rho"],
                "ci95": b["ci95"],
                "rho_grev_asp_ssim": eval_head_b_metrics(e, m["asp_cyc_ssim"].to_numpy(), w)["within_wsi_spearman_mean"],
                "rho_grev_asp_grad": eval_head_b_metrics(e, m["asp_cyc_grad"].to_numpy(), w)["within_wsi_spearman_mean"],
            }
            summary.append(rec)
            print(
                f"[G_rev] {coh:11s} | {gen:8s} | {tgt:13s}"
                f" | ASP={rec['rho_grev_asp_l1']:+.3f} vs ResUNet={rec['rho_grev_resunet_l1']:+.3f}"
                f" (d={rec['delta_asp_minus_resunet']:+.3f} [{rec['ci95'][0]:+.3f},{rec['ci95'][1]:+.3f}])"
                f" | ssim={rec['rho_grev_asp_ssim']:+.3f} grad={rec['rho_grev_asp_grad']:+.3f}"
            )

    out_p = OUT / "grev_asp_vs_resunet_ablation.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
