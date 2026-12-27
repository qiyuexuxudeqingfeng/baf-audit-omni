"""v3.5 Pillar 3 (FT-1 & FT-2): Cross-Dataset Few-Shot Fine-Tuning & Calibration Study.

Directly answers: 'When cross-dataset zero-shot transfer degrades, how much does
few-shot target-center fine-tuning / calibration rescue performance?'

Runs strictly leak-free target-center splits across TWO core tasks (0 CU, 0 traffic):
  - FT-1 (Manifold Misalignment Few-Shot Remediation on Official BCI-HER2 test, n=977):
      * Zero clinical labels used for alignment! Only K in {0, 10, 25, 50, 100, 200}
        local paired (vIHC, real IHC) patches from target center to fit lightweight
        Orthogonal Procrustes or Shrinkage Ridge adapter (evaluated strictly on the
        disjoint remaining test patches across 5 stratified splits, 3 FMs x 3 gens!).
      * Quantifies exact clinical QWK & >=2+ AUROC rescue curve from 0.03 upward!
  - FT-2 (Reference-Free Auditor Few-Shot Target-WSI Fine-Tuning Curve):
      * External centers: MIST-HER2 (59 WSIs), HER2match (36 WSIs), MIST-ER (55 WSIs)
        across ResUNet, ASP, BBDM, for BOTH dab_under & non-circular err_v1.
      * Sweeps N_wsi in {0 (Zero-Shot), 1, 2, 5, 10} target calibration WSIs (5 random
        WSI splits; always evaluated strictly on the SAME disjoint held-out target WSIs!).
      * Compares:
          1. Warm-start Fine-Tuned BAF-Ranker (rank_ortho)
          2. Domain-Adapted Ridge (Linear source + target-weighted calibration)
          3. Domain-Adapted GBDT (HistGradientBoostingRegressor on source + target WSIs)
          4. Pure Target-Only Ridge (to measure value of source pretraining!)

Outputs:
  - v2_新评价模型/outputs/v35_cross_dataset_finetune_summary.json
  - v2_新评价模型/outputs/v35_table_ft1_bci_manifold_curve.csv
  - v2_新评价模型/outputs/v35_table_ft2_auditor_wsi_curve.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.scripts.v3_manifold_remediation_and_fdr import (  # noqa: E402
    fit_coral_transform,
    fit_procrustes_transform,
    fit_ridge_adapter,
    l2_norm,
)
from v2_新评价模型.scripts.v3_multimode_baf_auditor import (  # noqa: E402
    compute_recall_at_20pct,
    load_unified_cohort,
)
from v2_新评价模型.src.evaluator.dual_head_auditor import (  # noqa: E402
    WithinWSIRankingNet,
    eval_head_b_metrics,
    pairwise_rank_ortho_loss,
    slide_center_features,
)

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


def prefit_bci_frozen_real_probes(X_real_all: np.ndarray, y_all: np.ndarray) -> tuple[np.ndarray, list[tuple[StandardScaler, LogisticRegression]]]:
    """Fit frozen 5-fold real-IHC ordinal probes ONCE per FM (strictly disjoint fold_id per patch)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_ids = np.zeros(len(y_all), dtype=np.int64)
    models = []
    for fi, (tr, te) in enumerate(skf.split(X_real_all, y_all)):
        fold_ids[te] = fi
        sc = StandardScaler().fit(X_real_all[tr])
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        clf.fit(sc.transform(X_real_all[tr]), y_all[tr])
        models.append((sc, clf))
    return fold_ids, models


def eval_bci_with_cached_probes(
    fold_ids: np.ndarray,
    models: list[tuple[StandardScaler, LogisticRegression]],
    y_all: np.ndarray,
    X_eval_sub: np.ndarray,
    eval_idx: np.ndarray,
) -> tuple[float, float]:
    """Evaluate any aligned embedding strictly out-of-fold under prefit frozen real-IHC probes."""
    y_eval = y_all[eval_idx]
    f_eval = fold_ids[eval_idx]
    p_cls = np.zeros(len(eval_idx), dtype=np.int64)
    p_ge2 = np.zeros(len(eval_idx), dtype=np.float64)
    for fi, (sc, clf) in enumerate(models):
        m = f_eval == fi
        if not m.any():
            continue
        probs = clf.predict_proba(sc.transform(X_eval_sub[m]))
        p_cls[m] = probs.argmax(axis=1)
        p_ge2[m] = probs[:, 2:].sum(axis=1)
    qwk = float(cohen_kappa_score(y_eval, p_cls, weights="quadratic"))
    auc = float(roc_auc_score((y_eval >= 2).astype(int), p_ge2))
    return qwk, auc


def run_ft1_bci_manifold_curve() -> tuple[list[dict], pd.DataFrame]:
    """FT-1: Few-shot target-center unlabeled paired manifold calibration on official BCI-HER2 (n=977)."""
    z = np.load(CACHE / "bci_test_3fm_embeddings.npz", allow_pickle=True)
    y = z["score_int"].astype(int)
    N = len(y)
    ks = [0, 10, 25, 50, 100, 200]
    n_splits = 5

    rows = []
    print("\n=== FT-1: Official BCI-HER2 Few-Shot Target-Center Manifold Remediation (0 clinical labels) ===", flush=True)
    for fm in ("phikonv1", "phikonv2", "midnight"):
        Xr = l2_norm(z[f"{fm}_real"].astype(np.float32))
        Xhe = l2_norm(z[f"{fm}_he"].astype(np.float32))
        # Fit frozen real-IHC probes ONCE + native H&E own-probe ceiling ONCE!
        fold_ids, real_models = prefit_bci_frozen_real_probes(Xr, y)
        _, he_models = prefit_bci_frozen_real_probes(Xhe, y)
        q_re, a_re = eval_bci_with_cached_probes(fold_ids, real_models, y, Xr, np.arange(N))
        q_he, a_he = eval_bci_with_cached_probes(fold_ids, he_models, y, Xhe, np.arange(N))
        print(f"  [REF {fm:8s}] Real IHC QWK={q_re:.3f} (AUC={a_re:.3f}) | Native H&E own-probe QWK={q_he:.3f} (AUC={a_he:.3f})", flush=True)

        for gen in ("resunet", "asp", "asp_mist"):
            Xv = l2_norm(z[f"{fm}_{gen}"].astype(np.float32))
            for K in ks:
                res_by_method = {m: {"qwk": [], "auc": []} for m in ("unaligned", "coral", "procrustes", "ridge_a10", "ridge_a100")}
                for sp in range(n_splits):
                    rng = np.random.default_rng(1000 + sp)
                    cal_pool, eval_idx = [], []
                    for c in (0, 1, 2, 3):
                        ci = np.where(y == c)[0]
                        rng.shuffle(ci)
                        n_c = max(4, int(round(len(ci) * 0.26)))
                        cal_pool.append(ci[:n_c])
                        eval_idx.append(ci[n_c:])
                    cal_pool = np.concatenate(cal_pool)
                    eval_idx = np.sort(np.concatenate(eval_idx))
                    rng.shuffle(cal_pool)

                    if K == 0:
                        q0, a0 = eval_bci_with_cached_probes(fold_ids, real_models, y, Xv[eval_idx], eval_idx)
                        for m in res_by_method:
                            res_by_method[m]["qwk"].append(q0)
                            res_by_method[m]["auc"].append(a0)
                    else:
                        cal_idx = cal_pool[:K]
                        q0, a0 = eval_bci_with_cached_probes(fold_ids, real_models, y, Xv[eval_idx], eval_idx)
                        res_by_method["unaligned"]["qwk"].append(q0)
                        res_by_method["unaligned"]["auc"].append(a0)

                        fn_c = fit_coral_transform(Xv[cal_idx], Xr[cal_idx])
                        qc, ac = eval_bci_with_cached_probes(fold_ids, real_models, y, fn_c(Xv[eval_idx]), eval_idx)
                        res_by_method["coral"]["qwk"].append(qc)
                        res_by_method["coral"]["auc"].append(ac)

                        fn_p = fit_procrustes_transform(Xv[cal_idx], Xr[cal_idx])
                        qp, ap = eval_bci_with_cached_probes(fold_ids, real_models, y, fn_p(Xv[eval_idx]), eval_idx)
                        res_by_method["procrustes"]["qwk"].append(qp)
                        res_by_method["procrustes"]["auc"].append(ap)

                        for alp, key in ((10.0, "ridge_a10"), (100.0, "ridge_a100")):
                            fn_r = fit_ridge_adapter(Xv[cal_idx], Xr[cal_idx], alpha=alp)
                            qr, ar = eval_bci_with_cached_probes(fold_ids, real_models, y, fn_r(Xv[eval_idx]), eval_idx)
                            res_by_method[key]["qwk"].append(qr)
                            res_by_method[key]["auc"].append(ar)

                rec = {
                    "fm": fm, "generator": gen, "K_target_pairs": K,
                    "real_qwk": q_re, "he_qwk": q_he,
                }
                for m, dd in res_by_method.items():
                    rec[f"{m}_qwk_mean"] = float(np.mean(dd["qwk"]))
                    rec[f"{m}_qwk_std"] = float(np.std(dd["qwk"]))
                    rec[f"{m}_auc_mean"] = float(np.mean(dd["auc"]))
                rows.append(rec)
                if K in (0, 25, 100, 200):
                    print(
                        f"  [FT1] {fm:8s} {gen:8s} K={K:3d} | unal={rec['unaligned_qwk_mean']:+.3f} "
                        f"| CORAL={rec['coral_qwk_mean']:+.3f} | Proc={rec['procrustes_qwk_mean']:+.3f} "
                        f"| Ridge10={rec['ridge_a10_qwk_mean']:+.3f} (AUC={rec['ridge_a10_auc_mean']:.3f}) "
                        f"| Ridge100={rec['ridge_a100_qwk_mean']:+.3f}",
                        flush=True,
                    )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "v35_table_ft1_bci_manifold_curve.csv", index=False)
    return rows, df_out


def within_wsi_zscore_target(y: np.ndarray, wsi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y, dtype=np.float32)
    for w in np.unique(wsi):
        m = wsi == w
        v = y[m]
        out[m] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def fit_and_finetune_ranker(
    X_src: np.ndarray, y_src: np.ndarray, b_src: np.ndarray, w_src: np.ndarray,
    X_cal: np.ndarray | None, y_cal: np.ndarray | None, b_cal: np.ndarray | None, w_cal: np.ndarray | None,
    X_te: np.ndarray, w_te: np.ndarray,
    seed: int = 42,
    pretrain_epochs: int = 60,
    ft_epochs: int = 35,
) -> np.ndarray:
    """Train WithinWSIRankingNet on slide-centered source features, optionally warm-start fine-tune on K target WSIs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xs_c = slide_center_features(X_src, w_src)
    Xte_c = slide_center_features(X_te, w_te)
    sc = StandardScaler().fit(Xs_c)
    xs = torch.tensor(sc.transform(Xs_c), dtype=torch.float32)
    ys = torch.tensor(y_src, dtype=torch.float32)
    bs = torch.tensor(b_src, dtype=torch.float32)
    _, ws_id = np.unique(w_src, return_inverse=True)
    ws_t = torch.tensor(ws_id, dtype=torch.long)

    model = WithinWSIRankingNet(X_src.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
    for _ in range(pretrain_epochs):
        model.train()
        opt.zero_grad()
        loss, _, _ = pairwise_rank_ortho_loss(model(xs), ys, bs, ws_t, lambda_ortho=0.5)
        loss.backward()
        opt.step()

    if X_cal is not None and len(X_cal) > 0:
        Xc_c = slide_center_features(X_cal, w_cal)
        xc = torch.tensor(sc.transform(Xc_c), dtype=torch.float32)
        yc = torch.tensor(y_cal, dtype=torch.float32)
        bc = torch.tensor(b_cal, dtype=torch.float32)
        _, wc_id = np.unique(w_cal, return_inverse=True)
        wc_t = torch.tensor(wc_id, dtype=torch.long)
        opt_ft = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        for _ in range(ft_epochs):
            model.train()
            opt_ft.zero_grad()
            l_tgt, _, _ = pairwise_rank_ortho_loss(model(xc), yc, bc, wc_t, lambda_ortho=0.5)
            l_src, _, _ = pairwise_rank_ortho_loss(model(xs), ys, bs, ws_t, lambda_ortho=0.5)
            (0.75 * l_tgt + 0.25 * l_src).backward()
            opt_ft.step()

    model.eval()
    with torch.no_grad():
        return model(torch.tensor(sc.transform(Xte_c), dtype=torch.float32)).numpy()


def run_ft2_auditor_wsi_curve() -> tuple[list[dict], pd.DataFrame]:
    """FT-2: Reference-free auditor few-shot target-WSI fine-tuning (N_wsi = 0, 1, 2, 5, 10)."""
    print("\n=== FT-2: External Target-Center Auditor Few-Shot Fine-Tuning Curve ===", flush=True)
    tasks = [
        ("IHC4BC-HER2", "MIST-HER2", "resunet", "dab_under"),
        ("IHC4BC-HER2", "MIST-HER2", "asp", "dab_under"),
        ("IHC4BC-HER2", "MIST-HER2", "bbdm", "dab_under"),
        ("IHC4BC-HER2", "MIST-HER2", "asp", "err_v1"),
        ("IHC4BC-HER2", "HER2match", "resunet", "dab_under"),
        ("IHC4BC-HER2", "HER2match", "asp", "dab_under"),
        ("IHC4BC-HER2", "HER2match", "bbdm", "dab_under"),
        ("IHC4BC-ER", "MIST-ER", "asp", "dab_under"),
        ("IHC4BC-ER", "MIST-ER", "asp", "err_v1"),
    ]
    n_wsis_grid = [0, 1, 2, 5, 10]
    n_splits = 5
    rows = []

    for src, ext, gen, tgt in tasks:
        tr_df, tr_res = load_unified_cohort(src, gen)
        te_df, te_res = load_unified_cohort(ext, gen)
        pca = PCA(n_components=16, random_state=42).fit(tr_res)
        tp, ep = pca.transform(tr_res), pca.transform(te_res)
        pca_cols = [f"fm_pca_{i}" for i in range(16)]
        for i, c in enumerate(pca_cols):
            tr_df[c] = tp[:, i]
            te_df[c] = ep[:, i]

        feat_cols = (
            ["fm_cos_he_vihc", "fm_l2_he_vihc"] + pca_cols
            + ["cyc_l1_mean", "cyc_l1_p90", "cyc_grad_l1", "cyc_ssim_loss"]
            + ["pix_std_mean", "dab_std_mean", "dab_cv"]
            + ["mu_he", "sigma_aleatoric", "sigma_total", "z_baf_under", "z_baf_abs"]
            + ["vihc_lap_var", "vihc_dab_p90", "vihc_dab_std", "tissue_frac"]
        )

        X_src = tr_df[feat_cols].to_numpy(dtype=np.float32)
        y_src = tr_df[tgt].to_numpy(dtype=np.float32)
        b_src = tr_df["vihc_brightness"].to_numpy(dtype=np.float32)
        w_src = tr_df["wsi_id"].astype(str).to_numpy()
        y_src_z = within_wsi_zscore_target(y_src, w_src)

        X_ext = te_df[feat_cols].to_numpy(dtype=np.float32)
        y_ext = te_df[tgt].to_numpy(dtype=np.float32)
        b_ext = te_df["vihc_brightness"].to_numpy(dtype=np.float32)
        w_ext = te_df["wsi_id"].astype(str).to_numpy()
        uniq_w = np.unique(w_ext)

        # Pre-generate 5 fixed WSI splits: reserve <= half of WSIs for calibration pool, remaining STRICTLY held-out eval!
        max_cal = min(10, len(uniq_w) // 2)
        splits = []
        for sp in range(n_splits):
            rng = np.random.default_rng(2000 + sp)
            perm = rng.permutation(uniq_w)
            cal_pool = perm[:max_cal]
            eval_wsis = set(perm[max_cal:].tolist())
            eval_mask = np.isin(w_ext, list(eval_wsis))
            splits.append((cal_pool, eval_mask))

        # Precompute zero-shot models once (identical across splits, evaluated on each split's eval_mask)
        sc_src = StandardScaler().fit(slide_center_features(X_src, w_src))
        X_ext_sc_all = slide_center_features(X_ext, w_ext)
        zs_rank_all = np.mean([
            fit_and_finetune_ranker(X_src, y_src, b_src, w_src, None, None, None, None, X_ext, w_ext, seed=42 + s)
            for s in range(3)
        ], axis=0)
        zs_ridge_all = Ridge(alpha=50.0).fit(sc_src.transform(slide_center_features(X_src, w_src)), y_src_z).predict(sc_src.transform(X_ext_sc_all))
        zs_gbdt_all = HistGradientBoostingRegressor(max_depth=4, max_iter=150, learning_rate=0.05, l2_regularization=5.0, random_state=42).fit(slide_center_features(X_src, w_src), y_src_z).predict(X_ext_sc_all)

        for Nw in [w for w in n_wsis_grid if w <= max_cal]:
            m_scores = {k: {"rho": [], "red20": [], "rec20": []} for k in ("ranker_ft", "ridge_ft", "gbdt_ft", "ridge_tgt_only")}
            for sp, (cal_pool, eval_mask) in enumerate(splits):
                Xe, ye, we = X_ext[eval_mask], y_ext[eval_mask], w_ext[eval_mask]
                if Nw == 0:
                    preds = {
                        "ranker_ft": zs_rank_all[eval_mask],
                        "ridge_ft": zs_ridge_all[eval_mask],
                        "gbdt_ft": zs_gbdt_all[eval_mask],
                        "ridge_tgt_only": np.zeros(len(ye), dtype=np.float32),
                    }
                else:
                    cal_mask = np.isin(w_ext, list(cal_pool[:Nw]))
                    Xc, yc, bc, wc = X_ext[cal_mask], y_ext[cal_mask], b_ext[cal_mask], w_ext[cal_mask]
                    yc_z = within_wsi_zscore_target(yc, wc)

                    # 1. Warm-start fine-tuned BAF-Ranker (2-seed avg for speed & stability)
                    p_rk = np.mean([
                        fit_and_finetune_ranker(X_src, y_src, b_src, w_src, Xc, yc, bc, wc, Xe, we, seed=42 + s)
                        for s in range(2)
                    ], axis=0)

                    # 2. Source + Target weighted Ridge on slide-centered features
                    X_src_c = slide_center_features(X_src, w_src)
                    Xc_c = slide_center_features(Xc, wc)
                    Xe_c = slide_center_features(Xe, we)
                    X_comb = np.vstack([X_src_c, Xc_c])
                    y_comb = np.concatenate([y_src_z, yc_z])
                    sw = np.concatenate([
                        np.full(len(X_src), 0.35 / len(X_src)),
                        np.full(len(Xc), 0.65 / len(Xc)),
                    ]) * len(X_comb)
                    sc_c = StandardScaler().fit(X_comb)
                    p_ri = Ridge(alpha=50.0).fit(sc_c.transform(X_comb), y_comb, sample_weight=sw).predict(sc_c.transform(Xe_c))

                    # 3. Source + Target weighted GBDT (HistGradientBoostingRegressor)
                    p_gb = HistGradientBoostingRegressor(
                        max_depth=4, max_iter=150, learning_rate=0.05, l2_regularization=5.0, random_state=42 + sp
                    ).fit(X_comb, y_comb, sample_weight=sw).predict(Xe_c)

                    # 4. Pure target-only Ridge (measures value of source pretraining!)
                    sc_t = StandardScaler().fit(Xc_c)
                    p_to = Ridge(alpha=50.0).fit(sc_t.transform(Xc_c), yc_z).predict(sc_t.transform(Xe_c))

                    preds = {"ranker_ft": p_rk, "ridge_ft": p_ri, "gbdt_ft": p_gb, "ridge_tgt_only": p_to}

                for k, sc_pred in preds.items():
                    if Nw == 0 and k == "ridge_tgt_only":
                        m_scores[k]["rho"].append(0.0)
                        m_scores[k]["red20"].append(0.0)
                        m_scores[k]["rec20"].append(0.2)
                    else:
                        mt = eval_head_b_metrics(ye, sc_pred, we)
                        m_scores[k]["rho"].append(mt["within_wsi_spearman_mean"])
                        m_scores[k]["red20"].append(mt["rel_error_reduction_20pct_review"] * 100.0)
                        m_scores[k]["rec20"].append(compute_recall_at_20pct(ye, sc_pred, we))

            rec = {
                "transfer": f"{src}->{ext}", "generator": gen, "target": tgt,
                "N_cal_wsis": Nw, "N_eval_wsis": int(len(uniq_w) - max_cal),
            }
            for k, dd in m_scores.items():
                rec[f"{k}_rho"] = float(np.mean(dd["rho"]))
                rec[f"{k}_rho_std"] = float(np.std(dd["rho"]))
                rec[f"{k}_red20"] = float(np.mean(dd["red20"]))
                rec[f"{k}_rec20"] = float(np.mean(dd["rec20"]))
            rows.append(rec)
            if Nw in (0, 2, 5, 10):
                print(
                    f"  [FT2] {rec['transfer']:21s} {gen:7s} {tgt:9s} N={Nw:2d} | "
                    f"RankFT={rec['ranker_ft_rho']:+.3f} (Red20={rec['ranker_ft_red20']:+.1f}%) | "
                    f"RidgeFT={rec['ridge_ft_rho']:+.3f} | GBDT_FT={rec['gbdt_ft_rho']:+.3f} | TgtOnly={rec['ridge_tgt_only_rho']:+.3f}",
                    flush=True,
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "v35_table_ft2_auditor_wsi_curve.csv", index=False)
    return rows, df_out


def main() -> None:
    t0 = time.time()
    ft1_rows, _ = run_ft1_bci_manifold_curve()
    ft2_rows, _ = run_ft2_auditor_wsi_curve()
    summary = {"ft1_bci_manifold_curve": ft1_rows, "ft2_auditor_wsi_curve": ft2_rows, "elapsed_sec": time.time() - t0}
    out_p = OUT / "v35_cross_dataset_finetune_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL FT-1 & FT-2 DONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
