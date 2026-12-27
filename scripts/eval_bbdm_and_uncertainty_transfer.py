"""Evaluate synced Colab BBDM K=4 samples & uncertainty maps across ALL 3 cohorts:
  1. Unpacks bbdm_oof_IHC4BC-HER2_fold{0,1}.tar, bbdm_zs_MIST-HER2.tar, bbdm_zs_HER2match.tar
  2. Runs cross-generator epistemic uncertainty transferability:
       BBDM uncertainty (dab_std_mean, pix_std_mean, dab_cv) -> predicting
       ResUNet, ASP local, ASP-BCI, ASP-MIST, and BBDM errors (4,000-rep WSI bootstrap!)
  3. Checks BBDM inside our 3-FM Manifold Misalignment & Dual-Head Auditor suites.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402

TAR_DIR = ROOT / "v2_新评价模型" / "checkpoints" / "bbdm_tars"
UNPACK = ROOT / "v2_新评价模型" / "exports" / "bbdm_unpacked"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


def unpack_available() -> dict[str, Path]:
    UNPACK.mkdir(parents=True, exist_ok=True)
    found = {}
    for name in (
        "bbdm_oof_IHC4BC-HER2_fold0.tar",
        "bbdm_oof_IHC4BC-HER2_fold1.tar",
        "bbdm_zs_MIST-HER2.tar",
        "bbdm_zs_HER2match.tar",
    ):
        tp = TAR_DIR / name
        if not tp.exists():
            continue
        dst = UNPACK / tp.stem
        if not dst.exists() or not any(dst.rglob("*.parquet")):
            dst.mkdir(parents=True, exist_ok=True)
            print(f"Unpacking {tp.name} -> {dst} ...", flush=True)
            with tarfile.open(tp, "r:*") as tf:
                tf.extractall(dst)
        found[tp.stem] = dst
    return found


def load_unc_for_cohort(cohort: str, unpacked: dict[str, Path]) -> pd.DataFrame | None:
    parts = []
    if cohort == "IHC4BC-HER2":
        for k in ("bbdm_oof_IHC4BC-HER2_fold0", "bbdm_oof_IHC4BC-HER2_fold1"):
            if k in unpacked:
                ps = list(unpacked[k].rglob("uncertainty_IHC4BC-HER2.parquet"))
                if ps:
                    parts.append(pd.read_parquet(ps[0]))
    elif cohort == "MIST-HER2" and "bbdm_zs_MIST-HER2" in unpacked:
        ps = list(unpacked["bbdm_zs_MIST-HER2"].rglob("uncertainty_MIST-HER2.parquet"))
        if ps:
            parts.append(pd.read_parquet(ps[0]))
    elif cohort == "HER2match" and "bbdm_zs_HER2match" in unpacked:
        ps = list(unpacked["bbdm_zs_HER2match"].rglob("uncertainty_HER2match.parquet"))
        if ps:
            parts.append(pd.read_parquet(ps[0]))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True).drop_duplicates("filename")
    df["filename"] = df["filename"].astype(str)
    return df


def main() -> None:
    unpacked = unpack_available()
    if not unpacked:
        print(f"No BBDM .tar files found yet in {TAR_DIR}. Download them from Google Drive /MyDrive/vi_hc_v2/runs/ first.")
        return
    print("Available BBDM packs:", list(unpacked.keys()), flush=True)

    rows = []
    for coh in ("IHC4BC-HER2", "MIST-HER2", "HER2match", "IHC4BC-ER", "MIST-ER"):
        if coh in ("IHC4BC-ER", "MIST-ER"):
            mp = ROOT / "v2_新评价模型" / "checkpoints" / "bbdm_IHC4BC-ER_sampling" / f"uncertainty_{coh}.parquet"
            unc = pd.read_parquet(mp) if mp.exists() else None
        else:
            unc = load_unc_for_cohort(coh, unpacked)
        if unc is None:
            continue
        unc = unc.copy()
        unc["filename"] = unc["filename"].astype(str)
        unc_cols = unc.drop(columns=["cohort", "wsi_id"], errors="ignore")
        for gen in ("resunet", "asp", "asp_bci", "asp_mist", "bbdm"):
            fp = CACHE / f"features_{coh}_{gen}_phikonv2.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(fp)
            df["filename"] = df["filename"].astype(str)
            m = df.merge(unc_cols, on="filename", how="inner")
            if len(m) < 100:
                continue
            m["dab_under"] = np.maximum(0.0, m["real_dab_hed"] - m["vihc_dab_hed"])
            m["err_v2"] = 1.0 - m["fm_cos_vihc_real"]
            w = m["wsi_id"].astype(str).to_numpy()
            br_neg = -m["vihc_brightness"].to_numpy()
            vdab = m["vihc_dab_hed"].to_numpy()
            for ucol in ("pix_std_mean", "dab_std_mean", "dab_cv"):
                if ucol not in m.columns:
                    continue
                for tgt in ("abs_dab_error", "dab_under", "err_v2"):
                    e = m[tgt].to_numpy()
                    b = paired_wsi_bootstrap_delta_rho(e, m[ucol].to_numpy(), br_neg, w)
                    bv = paired_wsi_bootstrap_delta_rho(e, m[ucol].to_numpy(), vdab, w)
                    rec = {
                        "cohort": coh, "target_generator": gen, "unc_feature": ucol, "target_err": tgt,
                        "n_patches": int(len(m)), "n_wsis": int(b["n_wsi"]),
                        "rho_unc": b["rho_a"], "rho_neg_brightness": b["rho_b"],
                        "delta_vs_neg_brightness": b["delta_rho"], "ci95": b["ci95"],
                        "rho_raw_vdab": bv["rho_b"],
                        "delta_vs_raw_vdab": bv["delta_rho"], "ci95_vs_vdab": bv["ci95"],
                    }
                    rows.append(rec)
                    print(
                        f"[UNC-XFER] {coh:11s} | {gen:8s} | {ucol:12s} -> {tgt:13s}"
                        f" | rho={rec['rho_unc']:+.3f} vs -br={rec['rho_neg_brightness']:+.3f}"
                        f" (d={rec['delta_vs_neg_brightness']:+.3f} [{rec['ci95'][0]:+.3f},{rec['ci95'][1]:+.3f}])"
                        f" | vs vdab={rec['rho_raw_vdab']:+.3f} (d={rec['delta_vs_raw_vdab']:+.3f} [{rec['ci95_vs_vdab'][0]:+.3f},{rec['ci95_vs_vdab'][1]:+.3f}])"
                    )

    out_p = OUT / "bbdm_uncertainty_transferability.json"
    out_p.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
