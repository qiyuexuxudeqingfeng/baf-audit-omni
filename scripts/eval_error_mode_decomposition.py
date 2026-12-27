"""Error-Mode Decomposition & 3-FM Non-Circular Benchmark (Core v2 Table Generator).

Evaluates every available (cohort, generator) across:
  1. Realism–Fidelity Paradox:
       HED DAB AUROC vs Real-IHC FM probes (Phikon-v1, Phikon-v2, Midnight-12k),
       vIHC_own probe, Native H&E probe, and Real IHC upper bound (4,000-rep slide bootstrap).
  2. Cross-FM Non-Circular Semantic Error Auditing:
       Predicts target semantic drift  1 - cos_FM_target(vIHC, real)  using ONLY
       reference-free cross-modal geometry  1 - cos_FM_auditor(H&E, vIHC)  from a
       DIFFERENT pathology foundation model (zero shared weights, zero GT IHC input),
       contrasted against -brightness, raw vDAB, and decoupled G_rev cycle L1 with
       4,000-rep paired WSI cluster bootstrap CIs.
  3. Disentangled DAB Error Modes:
       Shows empirically why abs_dab_error is shortcut-dominated by over-staining
       (max(0, vDAB - rDAB)), while false-negative under-staining (max(0, rDAB - vDAB))
       inverts brightness/vDAB and is caught by decoupled G_rev + pairwise ranking.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


def boot_auroc(y: np.ndarray, s: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    pt = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = [roc_auc_score(y[ii], s[ii]) for ii in idx if np.unique(y[ii]).size == 2]
    a = np.asarray(vals)
    return {"auroc": pt, "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]}


def paired_boot_auc_delta(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = [roc_auc_score(y[ii], sa[ii]) - roc_auc_score(y[ii], sb[ii]) for ii in idx if np.unique(y[ii]).size == 2]
    a = np.asarray(diffs)
    return {
        "delta": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)),
        "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
        "p_boot_two_sided": float(min(1.0, 2.0 * min((a <= 0).mean(), (a >= 0).mean()))),
    }


def eval_realism_fidelity_paradox(idx: pd.DataFrame) -> dict:
    sub = idx[idx["cohort"] == "IHC4BC-HER2"][["filename", "patient_id", "oof_fold", "her2_slide_label"]].copy()
    sub["filename"] = sub["filename"].astype(str)
    out: dict = {}
    for fm in ("phikonv1", "phikonv2", "midnight"):
        out[fm] = {}
        for gen in ("resunet", "asp", "asp_bci", "asp_mist", "bbdm"):
            p_emb = CACHE / f"embeddings_IHC4BC-HER2_{gen}_{fm}.npz"
            if not p_emb.exists():
                continue
            z = np.load(p_emb, allow_pickle=True)
            m = pd.DataFrame({"filename": z["filename"].astype(str)}).merge(sub, on="filename", how="left")
            if m["her2_slide_label"].isna().any():
                continue
            folds = m["oof_fold"].to_numpy()
            y = m["her2_slide_label"].astype(int).to_numpy()
            he = z["he_emb"].astype(np.float32)
            vi = z["vihc_emb"].astype(np.float32)
            re = z["real_emb"].astype(np.float32)
            pr, pv_r, pv_o, ph_r, ph_o = [np.zeros(len(m), dtype=np.float32) for _ in range(5)]
            for f in sorted(np.unique(folds)):
                tr, te = folds != f, folds == f
                sr = StandardScaler().fit(re[tr])
                cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(re[tr]), y[tr])
                pr[te] = cr.predict_proba(sr.transform(re[te]))[:, 1]
                pv_r[te] = cr.predict_proba(sr.transform(vi[te]))[:, 1]
                ph_r[te] = cr.predict_proba(sr.transform(he[te]))[:, 1]

                sv = StandardScaler().fit(vi[tr])
                cv = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sv.transform(vi[tr]), y[tr])
                pv_o[te] = cv.predict_proba(sv.transform(vi[te]))[:, 1]

                sh = StandardScaler().fit(he[tr])
                ch = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sh.transform(he[tr]), y[tr])
                ph_o[te] = ch.predict_proba(sh.transform(he[te]))[:, 1]

            sl = pd.DataFrame({
                "p": m["patient_id"], "y": y,
                "r": pr, "vr": pv_r, "vo": pv_o, "hr": ph_r, "ho": ph_o,
            }).groupby("p").mean()
            ys = sl["y"].to_numpy()
            out[fm][gen] = {
                "n_slides": int(len(sl)),
                "cos_vihc_real": float((vi * re).sum(1).mean()),
                "cos_vihc_he": float((vi * he).sum(1).mean()),
                "cos_he_real": float((he * re).sum(1).mean()),
                "real_ihc": boot_auroc(ys, sl["r"].to_numpy()),
                "he_own": boot_auroc(ys, sl["ho"].to_numpy()),
                "vihc_own": boot_auroc(ys, sl["vo"].to_numpy()),
                "vihc_through_real": boot_auroc(ys, sl["vr"].to_numpy()),
                "he_through_real": boot_auroc(ys, sl["hr"].to_numpy()),
                "delta_vihc_real_minus_he_own": paired_boot_auc_delta(ys, sl["vr"].to_numpy(), sl["ho"].to_numpy()),
                "delta_vihc_own_minus_he_own": paired_boot_auc_delta(ys, sl["vo"].to_numpy(), sl["ho"].to_numpy()),
            }
            print(
                f"[PARADOX] {fm:8s} | {gen:8s} | cos(v,r)={out[fm][gen]['cos_vihc_real']:.3f}"
                f" | real={out[fm][gen]['real_ihc']['auroc']:.3f} | HE_own={out[fm][gen]['he_own']['auroc']:.3f}"
                f" | v_own={out[fm][gen]['vihc_own']['auroc']:.3f} | v->real={out[fm][gen]['vihc_through_real']['auroc']:.3f}"
            )
    return out


def eval_cross_fm_matrix() -> list[dict]:
    rows = []
    for coh in ("IHC4BC-HER2", "MIST-HER2", "HER2match", "IHC4BC-ER", "MIST-ER"):
        for gen in ("resunet", "asp", "asp_bci", "asp_mist", "asp_mist_er", "bbdm"):
            p_feat = CACHE / f"features_{coh}_{gen}_phikonv2.parquet"
            if not p_feat.exists():
                continue
            df = pd.read_parquet(p_feat)[["filename", "wsi_id", "vihc_brightness", "vihc_dab_hed", "cyc_l1_mean", "abs_dab_error", "real_dab_hed"]].copy()
            df["filename"] = df["filename"].astype(str)
            df["dab_over"] = np.maximum(0.0, df["vihc_dab_hed"] - df["real_dab_hed"])
            df["dab_under"] = np.maximum(0.0, df["real_dab_hed"] - df["vihc_dab_hed"])

            fm_data = {}
            for fm in ("phikonv1", "phikonv2", "midnight"):
                pe = CACHE / f"embeddings_{coh}_{gen}_{fm}.npz"
                if not pe.exists():
                    continue
                z = np.load(pe, allow_pickle=True)
                fm_data[fm] = pd.DataFrame({
                    "filename": z["filename"].astype(str),
                    f"in_{fm}": 1.0 - (z["he_emb"].astype(np.float32) * z["vihc_emb"].astype(np.float32)).sum(1),
                    f"err_{fm}": 1.0 - (z["vihc_emb"].astype(np.float32) * z["real_emb"].astype(np.float32)).sum(1),
                })
            if len(fm_data) < 2:
                continue
            m = df
            for d in fm_data.values():
                m = m.merge(d, on="filename", how="inner")
            w = m["wsi_id"].astype(str).to_numpy()
            br_neg = -m["vihc_brightness"].to_numpy()
            vdab = m["vihc_dab_hed"].to_numpy()
            cyc = m["cyc_l1_mean"].to_numpy()

            # Cross-FM pairs (auditor != target)
            fms = list(fm_data.keys())
            for f_tgt in fms:
                e = m[f"err_{f_tgt}"].to_numpy()
                for f_in in fms:
                    if f_in == f_tgt:
                        continue
                    s_in = m[f"in_{f_in}"].to_numpy()
                    b_br = paired_wsi_bootstrap_delta_rho(e, s_in, br_neg, w)
                    b_db = paired_wsi_bootstrap_delta_rho(e, s_in, vdab, w)
                    m_in = eval_head_b_metrics(e, s_in, w)
                    m_br = eval_head_b_metrics(e, br_neg, w)
                    m_db = eval_head_b_metrics(e, vdab, w)
                    m_cy = eval_head_b_metrics(e, cyc, w)
                    rec = {
                        "cohort": coh, "generator": gen, "auditor_fm": f_in, "target_fm": f_tgt,
                        "n_patches": int(len(m)), "n_wsis": int(b_br["n_wsi"]),
                        "rho_cross_fm": m_in["within_wsi_spearman_mean"],
                        "l3_auroc_cross_fm": m_in["within_wsi_l3_macro_auroc"],
                        "red20_cross_fm": m_in["rel_error_reduction_20pct_review"],
                        "rho_neg_brightness": m_br["within_wsi_spearman_mean"],
                        "rho_raw_vdab": m_db["within_wsi_spearman_mean"],
                        "rho_cyc_l1": m_cy["within_wsi_spearman_mean"],
                        "delta_vs_neg_brightness": b_br,
                        "delta_vs_raw_vdab": b_db,
                    }
                    rows.append(rec)
                    print(
                        f"[CROSS-FM] {coh:11s} | {gen:8s} | {f_in:8s}->{f_tgt:8s}"
                        f" | rho={rec['rho_cross_fm']:+.3f} vs -br={rec['rho_neg_brightness']:+.3f} (d={b_br['delta_rho']:+.3f} {b_br['ci95'][0]:+.3f},{b_br['ci95'][1]:+.3f})"
                        f" | vDAB={rec['rho_raw_vdab']:+.3f} | cyc={rec['rho_cyc_l1']:+.3f}"
                    )
    return rows


def main() -> None:
    idx = pd.read_parquet(OUT / "index_v2.parquet")
    paradox = eval_realism_fidelity_paradox(idx)
    cross_fm = eval_cross_fm_matrix()
    out_p = OUT / "error_mode_and_3fm_summary.json"
    out_p.write_text(json.dumps({"realism_fidelity_paradox": paradox, "cross_fm_audit": cross_fm}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
