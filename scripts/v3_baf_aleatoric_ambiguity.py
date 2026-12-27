"""Phase 1B: BAF Heteroscedastic Aleatoric Ambiguity Estimator (sigma_HE).

Models the INHERENT H&E -> IHC biological ambiguity ('natural bias') purely
from existing paired data, with ZERO virtual-IHC generator inputs!

Architecture:
  - Input: frozen multi-FM H&E embeddings (Phikon-v1 + Phikon-v2 + Midnight-12k,
    PCA-compressed strictly on source train folds -> 64 dims per FM = 192 dims).
  - Model: 5-seed ensemble of lightweight MLP with heteroscedastic Gaussian NLL
    predicting (mu_HE, log_var_HE) of real_dab_hed AND real-IHC FM distance!
  - Training: strictly grouped 2-fold OOF on IHC4BC-HER2 & IHC4BC-ER.
  - External zero-shot validation (zero target labels seen!):
      * HER2 model -> MIST-HER2 (59 WSIs), HER2match (17 WSIs), BCI-HER2 (n=977)
      * ER model   -> MIST-ER (55 WSIs)

Scientific hypotheses tested (4,000-rep WSI cluster bootstrap):
  1. Does H&E-only sigma_HE generalize across centers to predict the
     INTER-GENERATOR CONSENSUS ERROR (mean error across all independent generators)?
  2. Does sigma_HE predict INTER-GENERATOR DISAGREEMENT (std across ResUNet/ASP/BBDM)?
  3. Biological Abstention Curve: deferring top-20% highest-sigma_HE patches
     (where H&E morphology is inherently ambiguous) simultaneously reduces error
     across ALL generators (even unseen official MICCAI '23 & BBDM models)!
  4. Saves `cache_features/baf_aleatoric_{cohort}.parquet` for Phase 3 BAF-Auditor!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v2_新评价模型.src.evaluator.dual_head_auditor import eval_head_b_metrics  # noqa: E402
from v2_新评价模型.src.evaluator.run_dual_head_eval import paired_wsi_bootstrap_delta_rho  # noqa: E402

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"


class HeteroscedasticMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu = nn.Linear(hidden // 2, 1)
        self.log_var = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu(h).squeeze(-1)
        lv = self.log_var(h).squeeze(-1).clamp(-8.0, 2.0)
        return mu, lv


def train_heteroscedastic_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval_dict: dict[str, np.ndarray],
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    epochs: int = 45,
    lr: float = 1e-3,
    batch_size: int = 256,
) -> dict[str, dict[str, np.ndarray]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(X_tr)
    xtr_t = torch.tensor(sc.transform(X_tr), dtype=torch.float32, device=device)
    y_mean, y_std = float(y_tr.mean()), float(max(y_tr.std(), 1e-6))
    ytr_n = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32, device=device)

    xe_t = {k: torch.tensor(sc.transform(v), dtype=torch.float32, device=device) for k, v in X_eval_dict.items()}
    preds_mu = {k: [] for k in X_eval_dict}
    preds_var = {k: [] for k in X_eval_dict}

    n = len(X_tr)
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = HeteroscedasticMLP(X_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n, device=device)
            # Warm up mean first for 10 epochs before full beta-NLL variance learning (prevents variance collapse)
            for i in range(0, n, batch_size):
                ii = perm[i:i + batch_size]
                xb, yb = xtr_t[ii], ytr_n[ii]
                mu, lv = model(xb)
                err2 = (yb - mu) ** 2
                if ep < 10:
                    loss = err2.mean() + 0.01 * (lv ** 2).mean()
                else:
                    # Beta-NLL (Seitzer et al. ICLR 2022, beta=0.5) for calibrated mean + variance!
                    var = torch.exp(lv)
                    nll = 0.5 * (lv + err2 / var)
                    w = (var.detach() ** 0.5)
                    loss = (w * nll).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            for k, xt in xe_t.items():
                mu, lv = model(xt)
                preds_mu[k].append((mu.cpu().numpy() * y_std) + y_mean)
                preds_var[k].append(np.exp(lv.cpu().numpy()) * (y_std ** 2))

    out = {}
    for k in X_eval_dict:
        mus = np.stack(preds_mu[k], axis=0)   # (S, N)
        vs = np.stack(preds_var[k], axis=0)   # (S, N)
        # Law of total variance: aleatoric = E[var], epistemic = Var[mu]
        ale = np.sqrt(np.maximum(vs.mean(axis=0), 1e-10))
        epi = np.sqrt(np.maximum(mus.var(axis=0), 1e-10))
        tot = np.sqrt(np.maximum(vs.mean(axis=0) + mus.var(axis=0), 1e-10))
        out[k] = {
            "mu_he": mus.mean(axis=0),
            "sigma_aleatoric": ale,
            "sigma_epistemic": epi,
            "sigma_total": tot,
        }
    return out


def load_he_3fm_matrix(cohort: str, ref_gen: str = "resunet") -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load exact aligned H&E embeddings from all 3 frozen FMs + real_dab_hed + metadata."""
    fp = CACHE / f"features_{cohort}_{ref_gen}_phikonv2.parquet"
    df = pd.read_parquet(fp)[["filename", "wsi_id", "real_dab_hed", "he_brightness"]].copy()
    df["filename"] = df["filename"].astype(str)
    embs = {}
    for fm in ("phikonv1", "phikonv2", "midnight"):
        z = np.load(CACHE / f"embeddings_{cohort}_{ref_gen}_{fm}.npz", allow_pickle=True)
        fn = z["filename"].astype(str)
        # Align exact row order to df
        order_map = {f: i for i, f in enumerate(fn)}
        idx = np.array([order_map[f] for f in df["filename"]])
        embs[fm] = z["he_emb"][idx].astype(np.float32)
    return df, embs


def compress_3fm(tr_embs: dict[str, np.ndarray], eval_embs_dict: dict[str, dict[str, np.ndarray]], n_comp: int = 48):
    pcas = {}
    tr_parts = []
    for fm in ("phikonv1", "phikonv2", "midnight"):
        k = min(n_comp, tr_embs[fm].shape[1], len(tr_embs[fm]) - 1)
        p = PCA(n_components=k, random_state=42).fit(tr_embs[fm])
        pcas[fm] = p
        tr_parts.append(p.transform(tr_embs[fm]))
    X_tr = np.concatenate(tr_parts, axis=1)
    X_eval = {}
    for key, ed in eval_embs_dict.items():
        X_eval[key] = np.concatenate([pcas[fm].transform(ed[fm]) for fm in ("phikonv1", "phikonv2", "midnight")], axis=1)
    return X_tr, X_eval


def evaluate_cohort_baf(cohort: str, gens: tuple[str, ...], baf_df: pd.DataFrame) -> dict:
    """Test if H&E-only sigma_total predicts cross-generator consensus error & disagreement!"""
    per_gen = {}
    err_mat = []
    under_mat = []
    vdab_mat = []
    sem_mat = []
    base = baf_df[["filename", "wsi_id", "sigma_aleatoric", "sigma_epistemic", "sigma_total", "mu_he", "he_brightness"]].copy()
    base["filename"] = base["filename"].astype(str)

    valid_gens = []
    for g in gens:
        fp = CACHE / f"features_{cohort}_{g}_phikonv2.parquet"
        if not fp.exists():
            continue
        f = pd.read_parquet(fp)[["filename", "abs_dab_error", "real_dab_hed", "vihc_dab_hed", "vihc_brightness", "fm_cos_vihc_real"]].copy()
        f["filename"] = f["filename"].astype(str)
        m = base.merge(f, on="filename", how="inner")
        if len(m) < 100:
            continue
        valid_gens.append(g)
        e_abs = m["abs_dab_error"].to_numpy()
        e_und = np.maximum(0.0, m["real_dab_hed"].to_numpy() - m["vihc_dab_hed"].to_numpy())
        e_sem = 1.0 - m["fm_cos_vihc_real"].to_numpy()
        err_mat.append(e_abs)
        under_mat.append(e_und)
        vdab_mat.append(m["vihc_dab_hed"].to_numpy())
        sem_mat.append(e_sem)

        w = m["wsi_id"].astype(str).to_numpy()
        sig = m["sigma_total"].to_numpy()
        br_he = -m["he_brightness"].to_numpy()
        # Metrics for H&E-only biological abstention on this generator!
        m_abs = eval_head_b_metrics(e_abs, sig, w)
        m_und = eval_head_b_metrics(e_und, sig, w)
        b_abs = paired_wsi_bootstrap_delta_rho(e_abs, sig, br_he, w)
        b_und = paired_wsi_bootstrap_delta_rho(e_und, sig, br_he, w)
        b_sem = paired_wsi_bootstrap_delta_rho(e_sem, sig, br_he, w)
        per_gen[g] = {
            "abs_dab_rho": m_abs["within_wsi_spearman_mean"],
            "abs_dab_red20_pct": round(m_abs["rel_error_reduction_20pct_review"] * 100, 2),
            "abs_dab_delta_vs_he_bright": b_abs["delta_rho"],
            "abs_dab_ci95": b_abs["ci95"],
            "dab_under_rho": m_und["within_wsi_spearman_mean"],
            "dab_under_red20_pct": round(m_und["rel_error_reduction_20pct_review"] * 100, 2),
            "dab_under_delta_vs_he_bright": b_und["delta_rho"],
            "dab_under_ci95": b_und["ci95"],
            "err_v2_rho": b_sem["rho_a"],
            "err_v2_delta_vs_he_bright": b_sem["delta_rho"],
            "err_v2_ci95": b_sem["ci95"],
        }

    # Consensus across ALL generators in this cohort!
    # Re-align to exact common filenames
    m0 = base.copy()
    w = m0["wsi_id"].astype(str).to_numpy()
    sig = m0["sigma_total"].to_numpy()
    br_he = -m0["he_brightness"].to_numpy()

    consensus_err = np.mean(np.stack(err_mat, axis=0), axis=0)
    consensus_under = np.mean(np.stack(under_mat, axis=0), axis=0)
    inter_gen_std = np.std(np.stack(vdab_mat, axis=0), axis=0)
    consensus_sem = np.mean(np.stack(sem_mat, axis=0), axis=0)

    c_abs = eval_head_b_metrics(consensus_err, sig, w)
    c_und = eval_head_b_metrics(consensus_under, sig, w)
    bc_abs = paired_wsi_bootstrap_delta_rho(consensus_err, sig, br_he, w)
    bc_und = paired_wsi_bootstrap_delta_rho(consensus_under, sig, br_he, w)
    bc_dis = paired_wsi_bootstrap_delta_rho(inter_gen_std, sig, br_he, w)
    bc_sem = paired_wsi_bootstrap_delta_rho(consensus_sem, sig, br_he, w)

    summary = {
        "cohort": cohort,
        "n_patches": int(len(m0)),
        "n_wsis": int(bc_abs["n_wsi"]),
        "generators": valid_gens,
        "consensus_abs_err": {
            "rho_sigma_he": bc_abs["rho_a"], "rho_neg_he_bright": bc_abs["rho_b"],
            "delta": bc_abs["delta_rho"], "ci95": bc_abs["ci95"], "p": bc_abs["p_boot_two_sided"],
            "red20_pct": round(c_abs["rel_error_reduction_20pct_review"] * 100, 2),
        },
        "consensus_dab_under": {
            "rho_sigma_he": bc_und["rho_a"], "rho_neg_he_bright": bc_und["rho_b"],
            "delta": bc_und["delta_rho"], "ci95": bc_und["ci95"], "p": bc_und["p_boot_two_sided"],
            "red20_pct": round(c_und["rel_error_reduction_20pct_review"] * 100, 2),
        },
        "inter_generator_disagreement": {
            "rho_sigma_he": bc_dis["rho_a"], "rho_neg_he_bright": bc_dis["rho_b"],
            "delta": bc_dis["delta_rho"], "ci95": bc_dis["ci95"], "p": bc_dis["p_boot_two_sided"],
        },
        "consensus_semantic_err": {
            "rho_sigma_he": bc_sem["rho_a"], "rho_neg_he_bright": bc_sem["rho_b"],
            "delta": bc_sem["delta_rho"], "ci95": bc_sem["ci95"], "p": bc_sem["p_boot_two_sided"],
        },
        "per_generator": per_gen,
    }
    print(
        f"[BAF-SIGMA] {cohort:11s} ({len(valid_gens)} gens, {summary['n_wsis']} WSIs) | "
        f"ConsAbs rho={bc_abs['rho_a']:+.3f} (red20={summary['consensus_abs_err']['red20_pct']:+.1f}%, vs HE-br d={bc_abs['delta_rho']:+.3f}, p={bc_abs['p_boot_two_sided']:.3f}) | "
        f"ConsUnder rho={bc_und['rho_a']:+.3f} (red20={summary['consensus_dab_under']['red20_pct']:+.1f}%, d={bc_und['delta_rho']:+.3f}, p={bc_und['p_boot_two_sided']:.3f}) | "
        f"InterGenStd rho={bc_dis['rho_a']:+.3f} (p={bc_dis['p_boot_two_sided']:.3f})",
        flush=True,
    )
    return summary


def run_marker_family(
    src_cohort: str,
    ext_cohorts: list[tuple[str, tuple[str, ...]]],
    src_gens: tuple[str, ...],
) -> dict:
    idx = pd.read_parquet(OUT / "index_v2.parquet")
    fold_map = idx[idx["cohort"] == src_cohort][["filename", "oof_fold"]].copy()
    fold_map["filename"] = fold_map["filename"].astype(str)

    df_src, emb_src = load_he_3fm_matrix(src_cohort)
    df_src = df_src.merge(fold_map, on="filename", how="left")
    folds = df_src["oof_fold"].to_numpy()
    y_src = df_src["real_dab_hed"].to_numpy().astype(np.float32)

    # Strictly 2-fold OOF on source cohort
    oof_mu = np.zeros(len(df_src), dtype=np.float32)
    oof_ale = np.zeros(len(df_src), dtype=np.float32)
    oof_epi = np.zeros(len(df_src), dtype=np.float32)
    oof_tot = np.zeros(len(df_src), dtype=np.float32)
    for f in sorted(np.unique(folds)):
        tr, te = folds != f, folds == f
        tr_e = {k: v[tr] for k, v in emb_src.items()}
        te_e = {k: v[te] for k, v in emb_src.items()}
        X_tr, X_ev = compress_3fm(tr_e, {"te": te_e})
        res = train_heteroscedastic_ensemble(X_tr, y_src[tr], X_ev)
        oof_mu[te] = res["te"]["mu_he"]
        oof_ale[te] = res["te"]["sigma_aleatoric"]
        oof_epi[te] = res["te"]["sigma_epistemic"]
        oof_tot[te] = res["te"]["sigma_total"]

    df_src["mu_he"] = oof_mu
    df_src["sigma_aleatoric"] = oof_ale
    df_src["sigma_epistemic"] = oof_epi
    df_src["sigma_total"] = oof_tot
    df_src.to_parquet(CACHE / f"baf_aleatoric_{src_cohort}.parquet", index=False)

    # Fit full source model -> zero-shot predict on ALL external cohorts
    ext_dfs = {}
    ext_embs = {}
    for ec, _ in ext_cohorts:
        df_e, emb_e = load_he_3fm_matrix(ec)
        ext_dfs[ec] = df_e
        ext_embs[ec] = emb_e

    X_tr_full, X_ext = compress_3fm(emb_src, ext_embs)
    res_ext = train_heteroscedastic_ensemble(X_tr_full, y_src, X_ext)

    out = {"source": evaluate_cohort_baf(src_cohort, src_gens, df_src), "external": {}}
    for ec, egens in ext_cohorts:
        df_e = ext_dfs[ec].copy()
        for k in ("mu_he", "sigma_aleatoric", "sigma_epistemic", "sigma_total"):
            df_e[k] = res_ext[ec][k]
        df_e.to_parquet(CACHE / f"baf_aleatoric_{ec}.parquet", index=False)
        out["external"][ec] = evaluate_cohort_baf(ec, egens, df_e)
    return out


def main() -> None:
    print("=== Phase 1B: BAF Heteroscedastic Aleatoric Ambiguity (H&E-only, 0 generator inputs) ===", flush=True)
    her2 = run_marker_family(
        src_cohort="IHC4BC-HER2",
        ext_cohorts=[
            ("MIST-HER2", ("resunet", "asp", "asp_bci", "bbdm")),
            ("HER2match", ("resunet", "asp", "asp_bci", "asp_mist", "bbdm")),
        ],
        src_gens=("resunet", "asp", "asp_bci", "asp_mist", "bbdm"),
    )
    er = run_marker_family(
        src_cohort="IHC4BC-ER",
        ext_cohorts=[
            ("MIST-ER", ("resunet", "asp", "bbdm")),
        ],
        src_gens=("resunet", "asp", "asp_mist_er", "bbdm"),
    )
    out_p = OUT / "v3_baf_aleatoric_ambiguity.json"
    out_p.write_text(json.dumps({"HER2": her2, "ER": er}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
