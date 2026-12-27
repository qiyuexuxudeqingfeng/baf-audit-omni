"""Phase 3B: Extend Evaluation from 2 Biomarkers (HER2, ER) to ALL 4 Clinical Breast-Cancer
Biomarkers (HER2, ER, PR, Ki67) at 0 CU and 0 MB network traffic!

Uses already-downloaded local datasets & official MICCAI 2023 checkpoints:
  - MIST-PR   (5,139 pairs, 56 WSIs, FOV-matched 549 -> 256 px) + mist_pr_lambda_linear_G.pth
  - MIST-Ki67 (5,361 pairs, 56 WSIs, FOV-matched 549 -> 256 px) + mist_ki67_lambda_linear_G.pth

Integrity protocol:
  - Explicitly discloses MIST official split overlap (PR 55/56, Ki67 56/56) for the official
    pretrained ASP generators.
  - All AUDITORS (Cross-FM Phikon-v1/v2/Midnight, decoupled G_rev trained on IHC4BC-ER,
    and ER-trained Multi-Mode Ranker) have ZERO training exposure to MIST, PR, or Ki67
    (strictly double zero-shot: cross-center AND cross-biomarker!).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.export_external_asp_and_rev import export_df  # noqa: E402
from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import bh_fdr  # noqa: E402
from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import (  # noqa: E402
    eval_feature_set,
    paired_wsi_bootstrap_delta_rho,
)
from v2_新评价模型.src.generators.asp_official import load_official_asp  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
IDX_MX = ROOT / "v2_新评价模型" / "outputs" / "index_mist_extra_markers.parquet"
ASP_OFF = ROOT / "预训练权重" / "asp_official"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"
REV_ER0 = ROOT / "v2_新评价模型" / "checkpoints" / "rev_IHC4BC-ER_fold0" / "best_rev.pt"
PV1 = ROOT / "预训练权重" / "phikon"
PV2 = ROOT / "预训练权重" / "phikon-v2"


def run_cmd(cmd: list[str], label: str) -> None:
    print(f">>> {label}", flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {label}")


def export_and_extract() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mx = pd.read_parquet(IDX_MX)

    specs = [
        ("MIST-PR", "asp_mist_pr", ASP_OFF / "mist_pr_lambda_linear_G.pth", EXPORTS / "MIST-PR_asp_mist_pr_zs"),
        ("MIST-Ki67", "asp_mist_ki67", ASP_OFF / "mist_ki67_lambda_linear_G.pth", EXPORTS / "MIST-Ki67_asp_mist_ki67_zs"),
    ]
    for coh, gen, ckpt, out_dir in specs:
        sub = mx[mx["cohort"] == coh].reset_index(drop=True)
        if not (out_dir.exists() and len(list(out_dir.glob("*.jpg"))) >= len(sub)):
            print(f"=== Exporting {coh} ({len(sub)} imgs) with {ckpt.name} ===", flush=True)
            model = load_official_asp(ckpt, device)
            export_df(model, sub, out_dir, device, batch_size=32, center_crop=549, use_amp=False)
            del model
            torch.cuda.empty_cache()
        else:
            print(f"[SKIP export] {out_dir.name} ({len(list(out_dir.glob('*.jpg')))} jpgs)", flush=True)

        # 3-FM + decoupled IHC4BC-ER G_rev extraction (idempotent)
        if not (CACHE / f"features_{coh}_{gen}_phikonv2.parquet").exists():
            run_cmd([
                PY, "v2_新评价模型/src/features/extract_phikon_and_cycle.py",
                "--cohort", coh, "--generator", gen, "--vihc-dir", str(out_dir),
                "--rev-ckpt", str(REV_ER0), "--fm-model", str(PV2), "--fm-tag", "phikonv2",
                "--index-parquet", str(IDX_MX), "--center-crop", "549",
            ], f"pv2 {coh}/{gen}")
        if not (CACHE / f"embeddings_{coh}_{gen}_phikonv1.npz").exists():
            run_cmd([
                PY, "v2_新评价模型/src/features/extract_phikon_and_cycle.py",
                "--cohort", coh, "--generator", gen, "--vihc-dir", str(out_dir),
                "--fm-model", str(PV1), "--fm-tag", "phikonv1",
                "--index-parquet", str(IDX_MX), "--center-crop", "549",
            ], f"pv1 {coh}/{gen}")
        if not (CACHE / f"embeddings_{coh}_{gen}_midnight.npz").exists():
            run_cmd([
                PY, "v2_新评价模型/src/features/extract_midnight.py",
                "--cohort", coh, "--generator", gen, "--vihc-dir", str(out_dir),
                "--index-parquet", str(IDX_MX), "--center-crop", "549", "--batch-size", "16",
            ], f"midnight {coh}/{gen}")


def evaluate_pr_ki67() -> dict:
    cross_fm_rows = []
    transfer_rows = []

    # Load source IHC4BC-ER ASP features/embeddings for double-zero-shot cross-marker auditor transfer!
    tr_df = pd.read_parquet(CACHE / "features_IHC4BC-ER_asp_phikonv2.parquet").copy()
    tr_df["filename"] = tr_df["filename"].astype(str)
    tr_df["dab_under"] = np.maximum(0.0, tr_df["real_dab_hed"] - tr_df["vihc_dab_hed"])
    z1_tr = np.load(CACHE / "embeddings_IHC4BC-ER_asp_phikonv1.npz", allow_pickle=True)
    m1_tr = pd.DataFrame({
        "filename": z1_tr["filename"].astype(str),
        "err_v1": 1.0 - (z1_tr["vihc_emb"].astype(np.float32) * z1_tr["real_emb"].astype(np.float32)).sum(1),
    })
    tr_df = tr_df.merge(m1_tr, on="filename", how="inner")
    z2_tr = np.load(CACHE / "embeddings_IHC4BC-ER_asp_phikonv2.npz", allow_pickle=True)
    fmap_tr = {str(f): i for i, f in enumerate(z2_tr["filename"].astype(str))}
    i_tr = np.array([fmap_tr[f] for f in tr_df["filename"]])
    res_tr = z2_tr["vihc_emb"][i_tr].astype(np.float32) - z2_tr["he_emb"][i_tr].astype(np.float32)
    pca = PCA(n_components=16, random_state=42).fit(res_tr)
    p_tr = pca.transform(res_tr)
    for k in range(16):
        tr_df[f"fm_pca_{k}"] = p_tr[:, k]

    feat_cols = ["fm_cos_he_vihc", "fm_l2_he_vihc"] + [f"fm_pca_{k}" for k in range(16)] + [
        "cyc_l1_mean", "cyc_l1_p90", "cyc_grad_l1", "cyc_ssim_loss",
        "vihc_lap_var", "vihc_dab_p90", "vihc_dab_std", "tissue_frac",
    ]

    for coh, gen in (("MIST-PR", "asp_mist_pr"), ("MIST-Ki67", "asp_mist_ki67")):
        df = pd.read_parquet(CACHE / f"features_{coh}_{gen}_phikonv2.parquet").copy()
        df["filename"] = df["filename"].astype(str)
        df["dab_under"] = np.maximum(0.0, df["real_dab_hed"] - df["vihc_dab_hed"])

        # 1. 6 Cross-FM non-circular cells per new biomarker (12 new cells total!)
        embs = {}
        for fm in ("phikonv1", "phikonv2", "midnight"):
            z = np.load(CACHE / f"embeddings_{coh}_{gen}_{fm}.npz", allow_pickle=True)
            fmap = {str(f): i for i, f in enumerate(z["filename"].astype(str))}
            ii = np.array([fmap[f] for f in df["filename"]])
            he = z["he_emb"][ii].astype(np.float32)
            vi = z["vihc_emb"][ii].astype(np.float32)
            re = z["real_emb"][ii].astype(np.float32)
            embs[fm] = {"drift_hv": 1.0 - (he * vi).sum(1), "err_vr": 1.0 - (vi * re).sum(1)}

        df["err_v1"] = embs["phikonv1"]["err_vr"]
        w = df["wsi_id"].astype(str).to_numpy()
        br_neg = -df["vihc_brightness"].to_numpy()
        vdab = df["vihc_dab_hed"].to_numpy()
        cyc = df["cyc_l1_mean"].to_numpy()

        for aud in ("phikonv1", "phikonv2", "midnight"):
            for tgt in ("phikonv1", "phikonv2", "midnight"):
                if aud == tgt:
                    continue
                e = embs[tgt]["err_vr"]
                s = embs[aud]["drift_hv"]
                b_br = paired_wsi_bootstrap_delta_rho(e, s, br_neg, w)
                b_vd = paired_wsi_bootstrap_delta_rho(e, s, vdab, w)
                m_cyc = eval_head_b_metrics(e, cyc, w)
                rec = {
                    "cohort": coh, "generator": gen, "auditor_fm": aud, "target_fm": tgt,
                    "n_patches": int(len(df)), "n_wsis": int(b_br["n_wsi"]),
                    "rho_cross_fm": b_br["rho_a"], "rho_neg_brightness": b_br["rho_b"],
                    "rho_raw_vdab": b_vd["rho_b"], "rho_grev_er": m_cyc["within_wsi_spearman_mean"],
                    "delta_vs_neg_brightness": b_br, "delta_vs_raw_vdab": b_vd,
                }
                cross_fm_rows.append(rec)
                print(
                    f"[4MK-XFM] {coh:9s} | {aud:8s}->{tgt:8s} | rho={b_br['rho_a']:+.3f} vs -br={b_br['rho_b']:+.3f} "
                    f"(d={b_br['delta_rho']:+.3f} [{b_br['ci95'][0]:+.3f},{b_br['ci95'][1]:+.3f}]) | cyc_er={m_cyc['within_wsi_spearman_mean']:+.3f}",
                    flush=True,
                )

        # 2. Double zero-shot transfer: IHC4BC-ER Dual-Head Auditor -> MIST-PR / MIST-Ki67!
        z2_te = np.load(CACHE / f"embeddings_{coh}_{gen}_phikonv2.npz", allow_pickle=True)
        fmap_te = {str(f): i for i, f in enumerate(z2_te["filename"].astype(str))}
        i_te = np.array([fmap_te[f] for f in df["filename"]])
        res_te = z2_te["vihc_emb"][i_te].astype(np.float32) - z2_te["he_emb"][i_te].astype(np.float32)
        p_te = pca.transform(res_te)
        for k in range(16):
            df[f"fm_pca_{k}"] = p_te[:, k]

        for tgt in ("abs_dab_error", "dab_under", "err_v1"):
            p_full, m_full = eval_feature_set(tr_df, df, feat_cols, target_col=tgt, mode="rank_ortho", epochs=80)
            p_mse, m_mse = eval_feature_set(tr_df, df, feat_cols, target_col=tgt, mode="mse_global", epochs=80)
            e = df[tgt].to_numpy()
            m_bn = eval_head_b_metrics(e, br_neg, w)
            m_bp = eval_head_b_metrics(e, -br_neg, w)
            best_br = br_neg if m_bn["within_wsi_spearman_mean"] >= m_bp["within_wsi_spearman_mean"] else -br_neg
            b_br = paired_wsi_bootstrap_delta_rho(e, p_full, best_br, w)
            b_vd = paired_wsi_bootstrap_delta_rho(e, p_full, vdab, w)
            b_ms = paired_wsi_bootstrap_delta_rho(e, p_full, p_mse, w)
            trec = {
                "transfer": f"IHC4BC-ER->{coh}", "generator": gen, "target_mode": tgt,
                "n_wsis": int(b_br["n_wsi"]),
                "dual_head_rho": m_full["within_wsi_spearman_mean"],
                "dual_head_red20_pct": round(m_full["rel_error_reduction_20pct_review"] * 100, 2),
                "mse_rho": m_mse["within_wsi_spearman_mean"],
                "best_br_rho": b_br["rho_b"], "raw_vdab_rho": b_vd["rho_b"],
                "vs_best_brightness": b_br, "vs_raw_vdab": b_vd, "vs_mse": b_ms,
            }
            transfer_rows.append(trec)
            print(
                f"[4MK-XFER] ER->{coh:9s} | {tgt:13s} | DH={trec['dual_head_rho']:+.3f} (Red20={trec['dual_head_red20_pct']:+.1f}%) "
                f"| vsBr={b_br['rho_b']:+.3f} (d={b_br['delta_rho']:+.3f}, p={b_br['p_boot_two_sided']:.4f}) "
                f"| vsVDAB={b_vd['rho_b']:+.3f} (p={b_vd['p_boot_two_sided']:.4f}) | vsMSE={b_ms['rho_b']:+.3f} (p={b_ms['p_boot_two_sided']:.4f})",
                flush=True,
            )

    # BH-FDR on the 12 new cross-FM cells
    p_br = np.array([r["delta_vs_neg_brightness"]["p_boot_two_sided"] for r in cross_fm_rows])
    q_br = bh_fdr(p_br)
    for i, r in enumerate(cross_fm_rows):
        r["q_fdr_vs_neg_br"] = float(q_br[i])

    out = {
        "note": "PR & Ki67 extend the study to all 4 routine breast-cancer IHC biomarkers (HER2, ER, PR, Ki67). Official MIST split overlap is disclosed for generators; all auditors are strictly zero-shot (zero MIST/PR/Ki67 training).",
        "cross_fm_12_cells": cross_fm_rows,
        "sig_fdr05_vs_neg_br": int(((q_br < 0.05) & (np.array([r["delta_vs_neg_brightness"]["delta_rho"] for r in cross_fm_rows]) > 0)).sum()),
        "double_zeroshot_er_auditor_transfer": transfer_rows,
    }
    out_p = OUT / "v3_pr_ki67_4biomarker_extension.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p} | New Cross-FM sig q<0.05 vs -br: {out['sig_fdr05_vs_neg_br']}/12", flush=True)
    return out


def main() -> None:
    export_and_extract()
    evaluate_pr_ki67()


if __name__ == "__main__":
    main()
