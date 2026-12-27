"""Phase 1A: Manifold Misalignment Remediation + Benjamini-Hochberg FDR q-values.

Answers reviewer question:
  'You proved 24/24 vIHC models collapse under frozen real-IHC probes. Can
   zero-test-label feature-space alignment (CORAL / Orthogonal Procrustes /
   Shrinkage Ridge adapter) or Macenko stain normalization rescue it?'

Evaluates strictly out-of-fold on IHC4BC-HER2 (52 WSIs, 3 FMs x 5 generators)
AND strictly zero-shot on official BCI-HER2 test (n=977, 0/1+/2+/3+ QWK, 3 FMs x 3 gens),
caching BCI-HER2 3-FM embeddings to `cache_features/bci_test_3fm_embeddings.npz`
for reuse by Phase 1B/1C.

Also adds exact Benjamini-Hochberg FDR q-values to:
  - table2_cross_fm_matrix.csv (126 cells)
  - table3_dual_head_summary.csv (18 rows)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "v2_新评价模型" / "cache_features"
OUT = ROOT / "v2_新评价模型" / "outputs"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
BCI_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"
SCORE_MAP = {"0": 0, "1+": 1, "2+": 2, "3+": 3}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Standard Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def fit_coral_transform(src_v: np.ndarray, tgt_r: np.ndarray, reg: float = 1e-2):
    """Align marginal mean & shrunk covariance of vIHC embeddings to real IHC (no class labels)."""
    mu_s = src_v.mean(axis=0, keepdims=True)
    mu_t = tgt_r.mean(axis=0, keepdims=True)
    vs = src_v - mu_s
    vt = tgt_r - mu_t
    d = src_v.shape[1]
    # Fast low-rank/SVD-based shrunk CORAL in PCA subspace (top-128 dims) to stay numerically exact for d=3072
    k = min(128, d, len(src_v) - 1)
    # Use joint PCA basis on real IHC to align dominant directions cleanly
    u_t, s_t, vh_t = np.linalg.svd(vt, full_matrices=False)
    basis = vh_t[:k].T  # (d, k)
    zs = vs @ basis
    zt = vt @ basis
    cs = (zs.T @ zs) / max(1, len(zs) - 1) + reg * np.eye(k)
    ct = (zt.T @ zt) / max(1, len(zt) - 1) + reg * np.eye(k)
    es, ws = np.linalg.eigh(cs)
    et, wt = np.linalg.eigh(ct)
    cs_inv_sqrt = (ws * (1.0 / np.sqrt(np.maximum(es, 1e-6)))) @ ws.T
    ct_sqrt = (wt * np.sqrt(np.maximum(et, 1e-6))) @ wt.T
    M = cs_inv_sqrt @ ct_sqrt

    def apply(x: np.ndarray) -> np.ndarray:
        xc = x - mu_s
        z = xc @ basis
        z_aligned = z @ M
        # Replace subspace component while shifting orthogonal residual mean to target mean
        x_aligned = (xc - z @ basis.T) + (z_aligned @ basis.T) + mu_t
        return l2_norm(x_aligned.astype(np.float32))

    return apply


def fit_procrustes_transform(src_v: np.ndarray, tgt_r: np.ndarray):
    """Orthogonal Procrustes rotation on paired source-train (vIHC, real IHC) -> zero class labels!"""
    mu_s = src_v.mean(axis=0, keepdims=True)
    mu_t = tgt_r.mean(axis=0, keepdims=True)
    # Fit rotation in top-128 real+virtual joint subspace for speed & regularization
    vs = src_v - mu_s
    vt = tgt_r - mu_t
    d = src_v.shape[1]
    if d > 1024:
        k = 256
        _, _, vh = np.linalg.svd(np.vstack([vs[::4], vt[::4]]), full_matrices=False)
        basis = vh[:k].T
        R, _ = orthogonal_procrustes(vs @ basis, vt @ basis)

        def apply(x: np.ndarray) -> np.ndarray:
            xc = x - mu_s
            z = xc @ basis
            return l2_norm(((xc - z @ basis.T) + (z @ R) @ basis.T + mu_t).astype(np.float32))
    else:
        R, _ = orthogonal_procrustes(vs, vt)

        def apply(x: np.ndarray) -> np.ndarray:
            return l2_norm(((x - mu_s) @ R + mu_t).astype(np.float32))

    return apply


def fit_ridge_adapter(src_v: np.ndarray, tgt_r: np.ndarray, alpha: float = 100.0):
    """Shrinkage linear adapter vIHC -> real IHC on paired source-train patches (zero class labels)."""
    reg = Ridge(alpha=alpha, random_state=42)
    reg.fit(src_v, tgt_r)

    def apply(x: np.ndarray) -> np.ndarray:
        return l2_norm(reg.predict(x).astype(np.float32))

    return apply


def boot_auroc_pair(y: np.ndarray, s_new: np.ndarray, s_ref: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    a_vals, d_vals = [], []
    for ii in idx:
        if np.unique(y[ii]).size < 2:
            continue
        an = roc_auc_score(y[ii], s_new[ii])
        ar = roc_auc_score(y[ii], s_ref[ii])
        a_vals.append(an)
        d_vals.append(an - ar)
    aa = np.asarray(a_vals)
    dd = np.asarray(d_vals)
    return {
        "auroc": float(roc_auc_score(y, s_new)),
        "ci95": [float(np.percentile(aa, 2.5)), float(np.percentile(aa, 97.5))],
        "delta_vs_unaligned": float(roc_auc_score(y, s_new) - roc_auc_score(y, s_ref)),
        "delta_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
        "p_vs_unaligned": float(min(1.0, 2.0 * min((dd <= 0).mean(), (dd >= 0).mean()))),
    }


def run_ihc4bc_remediation() -> dict:
    idx = pd.read_parquet(OUT / "index_v2.parquet")
    sub = idx[idx["cohort"] == "IHC4BC-HER2"][["filename", "patient_id", "oof_fold", "her2_slide_label"]].copy()
    sub["filename"] = sub["filename"].astype(str)

    results = {}
    for fm in ("phikonv1", "phikonv2", "midnight"):
        results[fm] = {}
        for gen in ("resunet", "asp", "asp_bci", "asp_mist", "bbdm"):
            p = CACHE / f"embeddings_IHC4BC-HER2_{gen}_{fm}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=True)
            m = pd.DataFrame({"filename": z["filename"].astype(str)}).merge(sub, on="filename", how="left")
            folds = m["oof_fold"].to_numpy()
            y = m["her2_slide_label"].astype(int).to_numpy()
            he = z["he_emb"].astype(np.float32)
            vi = z["vihc_emb"].astype(np.float32)
            re = z["real_emb"].astype(np.float32)

            p_raw = np.zeros(len(m), dtype=np.float32)
            p_coral = np.zeros(len(m), dtype=np.float32)
            p_proc = np.zeros(len(m), dtype=np.float32)
            p_ridge = np.zeros(len(m), dtype=np.float32)
            p_own = np.zeros(len(m), dtype=np.float32)
            p_he = np.zeros(len(m), dtype=np.float32)
            cos_raw, cos_coral, cos_proc, cos_ridge = [], [], [], []

            for f in sorted(np.unique(folds)):
                tr, te = folds != f, folds == f
                sr = StandardScaler().fit(re[tr])
                cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(re[tr]), y[tr])
                p_raw[te] = cr.predict_proba(sr.transform(vi[te]))[:, 1]

                sh = StandardScaler().fit(he[tr])
                ch = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sh.transform(he[tr]), y[tr])
                p_he[te] = ch.predict_proba(sh.transform(he[te]))[:, 1]

                sv = StandardScaler().fit(vi[tr])
                cv_m = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sv.transform(vi[tr]), y[tr])
                p_own[te] = cv_m.predict_proba(sv.transform(vi[te]))[:, 1]

                # 3 zero-class-label adapters fit ONLY on source train fold
                fn_coral = fit_coral_transform(vi[tr], re[tr])
                fn_proc = fit_procrustes_transform(vi[tr], re[tr])
                fn_ridge = fit_ridge_adapter(vi[tr], re[tr], alpha=100.0)

                v_c = fn_coral(vi[te])
                v_p = fn_proc(vi[te])
                v_r = fn_ridge(vi[te])

                p_coral[te] = cr.predict_proba(sr.transform(v_c))[:, 1]
                p_proc[te] = cr.predict_proba(sr.transform(v_p))[:, 1]
                p_ridge[te] = cr.predict_proba(sr.transform(v_r))[:, 1]

                cos_raw.append(float((vi[te] * re[te]).sum(1).mean()))
                cos_coral.append(float((v_c * re[te]).sum(1).mean()))
                cos_proc.append(float((v_p * re[te]).sum(1).mean()))
                cos_ridge.append(float((v_r * re[te]).sum(1).mean()))

            sl = pd.DataFrame({
                "p": m["patient_id"], "y": y,
                "raw": p_raw, "coral": p_coral, "proc": p_proc, "ridge": p_ridge, "own": p_own, "he": p_he,
            }).groupby("p").mean()
            ys = sl["y"].to_numpy()
            rec = {
                "cos_raw": float(np.mean(cos_raw)),
                "cos_coral": float(np.mean(cos_coral)),
                "cos_procrustes": float(np.mean(cos_proc)),
                "cos_ridge": float(np.mean(cos_ridge)),
                "he_own_auroc": float(roc_auc_score(ys, sl["he"])),
                "vihc_own_auroc": float(roc_auc_score(ys, sl["own"])),
                "unaligned": boot_auroc_pair(ys, sl["raw"].to_numpy(), sl["raw"].to_numpy()),
                "coral": boot_auroc_pair(ys, sl["coral"].to_numpy(), sl["raw"].to_numpy()),
                "procrustes": boot_auroc_pair(ys, sl["proc"].to_numpy(), sl["raw"].to_numpy()),
                "ridge": boot_auroc_pair(ys, sl["ridge"].to_numpy(), sl["raw"].to_numpy()),
            }
            results[fm][gen] = rec
            print(
                f"[REMED-IHC4BC] {fm:8s} | {gen:8s} | HE={rec['he_own_auroc']:.3f} own={rec['vihc_own_auroc']:.3f} "
                f"| raw={rec['unaligned']['auroc']:.3f} -> CORAL={rec['coral']['auroc']:.3f} (p={rec['coral']['p_vs_unaligned']:.3f}) "
                f"| Proc={rec['procrustes']['auroc']:.3f} (p={rec['procrustes']['p_vs_unaligned']:.3f}) "
                f"| Ridge={rec['ridge']['auroc']:.3f} (p={rec['ridge']['p_vs_unaligned']:.3f})",
                flush=True,
            )
    return results


class SimplePathDS(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        im = cv2.imdecode(np.fromfile(self.paths[i], dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (256, 256):
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(im).permute(2, 0, 1).float() / 255.0


def ensure_bci_3fm_cache() -> dict:
    """Cache BCI-HER2 test 3-FM embeddings once for remediation + BAF aleatoric tests."""
    cache_p = CACHE / "bci_test_3fm_embeddings.npz"
    man = list(BCI_DIR.rglob("manifest.csv"))[0]
    df = pd.read_csv(man)
    base = man.parent
    df = df[df["split"].astype(str) == "test"].reset_index(drop=True)
    df["he_abs"] = df["he_rel"].apply(lambda r: str(base / str(r)))
    df["ihc_abs"] = df["ihc_rel"].apply(lambda r: str(base / str(r)))
    df["score_int"] = df["score_label"].astype(str).map(SCORE_MAP).astype(int)

    if cache_p.exists():
        z = np.load(cache_p, allow_pickle=True)
        return {k: z[k] for k in z.files}

    from transformers import AutoImageProcessor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    he_paths = df["he_abs"].tolist()
    re_paths = df["ihc_abs"].tolist()
    gen_paths = {
        "resunet": [str(EXPORTS / "BCI-test_resunet_zs" / (Path(n).stem + ".jpg")) for n in df["filename"]],
        "asp": [str(EXPORTS / "BCI-test_asp_zs" / (Path(n).stem + ".jpg")) for n in df["filename"]],
        "asp_mist": [str(EXPORTS / "BCI-test_asp_mist_zs" / (Path(n).stem + ".jpg")) for n in df["filename"]],
    }
    payload = {
        "filename": df["filename"].astype(str).to_numpy(),
        "score_int": df["score_int"].to_numpy(),
    }
    fm_specs = [
        ("phikonv1", ROOT / "预训练权重" / "phikon", False),
        ("phikonv2", ROOT / "预训练权重" / "phikon-v2", False),
        ("midnight", ROOT / "预训练权重" / "midnight", True),
    ]
    for fm_tag, fm_dir, is_mid in fm_specs:
        print(f"Caching BCI-HER2 test embeddings for {fm_tag} ...", flush=True)
        fm = AutoModel.from_pretrained(str(fm_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
        if is_mid:
            mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        else:
            proc = AutoImageProcessor.from_pretrained(str(fm_dir), local_files_only=True)
            mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
            std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

        @torch.no_grad()
        def enc(paths: list[str]) -> np.ndarray:
            loader = DataLoader(SimplePathDS(paths), batch_size=16 if is_mid else 32, shuffle=False, num_workers=4, pin_memory=True)
            out = []
            for x in loader:
                x = F.interpolate(x.to(device, non_blocking=True), size=(224, 224), mode="bilinear", align_corners=False)
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hs = fm(pixel_values=x).last_hidden_state
                    e = torch.cat([hs[:, 0, :], hs[:, 1:, :].mean(dim=1)], dim=-1) if is_mid else hs[:, 0, :]
                out.append(F.normalize(e.float(), dim=-1).half().cpu().numpy())
            return np.concatenate(out, axis=0)

        payload[f"{fm_tag}_he"] = enc(he_paths)
        payload[f"{fm_tag}_real"] = enc(re_paths)
        for g, ps in gen_paths.items():
            payload[f"{fm_tag}_{g}"] = enc(ps)
        del fm
        torch.cuda.empty_cache()

    np.savez_compressed(cache_p, **payload)
    print(f"Saved BCI 3-FM cache: {cache_p}", flush=True)
    return payload


def run_bci_remediation() -> dict:
    """Apply adapters FIT STRICTLY ON IHC4BC-HER2 (zero BCI pairs seen!) -> zero-shot BCI-HER2 QWK!"""
    bci = ensure_bci_3fm_cache()
    y = bci["score_int"].astype(int)
    y_pos = (y >= 2).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    out = {}
    for fm in ("phikonv1", "phikonv2", "midnight"):
        out[fm] = {}
        b_re = bci[f"{fm}_real"].astype(np.float32)
        b_he = bci[f"{fm}_he"].astype(np.float32)

        for gen in ("resunet", "asp", "asp_mist"):
            b_vi = bci[f"{fm}_{gen}"].astype(np.float32)
            # Fit zero-shot adapters strictly on IHC4BC-HER2 source cohort (ZERO BCI data!)
            src_z = np.load(CACHE / f"embeddings_IHC4BC-HER2_{gen}_{fm}.npz", allow_pickle=True)
            sv = src_z["vihc_emb"].astype(np.float32)
            sr_emb = src_z["real_emb"].astype(np.float32)

            fn_coral_src = fit_coral_transform(sv, sr_emb)
            fn_proc_src = fit_procrustes_transform(sv, sr_emb)
            fn_ridge_src = fit_ridge_adapter(sv, sr_emb, alpha=100.0)
            # Also unsupervised target-CORAL (aligning BCI vIHC marginal stats to IHC4BC real IHC stats — zero BCI real IHC!)
            fn_coral_unsup = fit_coral_transform(b_vi, sr_emb)

            variants = {
                "unaligned": b_vi,
                "src_coral": fn_coral_src(b_vi),
                "unsup_target_coral": fn_coral_unsup(b_vi),
                "src_procrustes": fn_proc_src(b_vi),
                "src_ridge": fn_ridge_src(b_vi),
            }

            preds = {k: np.zeros(len(y), dtype=int) for k in variants}
            probs = {k: np.zeros((len(y), 4), dtype=np.float32) for k in variants}
            for tr, te in skf.split(b_re, y):
                sc = StandardScaler().fit(b_re[tr])
                clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sc.transform(b_re[tr]), y[tr])
                for k, arr in variants.items():
                    pr = clf.predict_proba(sc.transform(arr[te]))
                    probs[k][te] = pr
                    preds[k][te] = pr.argmax(1)

            rec = {}
            for k, arr in variants.items():
                rec[k] = {
                    "cos_real": float((arr * b_re).sum(1).mean()),
                    "qwk_ordinal": float(cohen_kappa_score(y, preds[k], weights="quadratic")),
                    "binary_2plus_auroc": float(roc_auc_score(y_pos, probs[k][:, 2:].sum(1))),
                    "expected_grade_spearman": float(spearmanr(y, probs[k] @ np.array([0, 1, 2, 3])).statistic),
                }
            out[fm][gen] = rec
            print(
                f"[REMED-BCI-ZS] {fm:8s} | {gen:8s} | QWK: raw={rec['unaligned']['qwk_ordinal']:.3f} "
                f"-> srcCORAL={rec['src_coral']['qwk_ordinal']:.3f} | tgtCORAL={rec['unsup_target_coral']['qwk_ordinal']:.3f} "
                f"| srcProc={rec['src_procrustes']['qwk_ordinal']:.3f} | srcRidge={rec['src_ridge']['qwk_ordinal']:.3f} "
                f"| bin2+: {rec['unaligned']['binary_2plus_auroc']:.3f}->{rec['src_ridge']['binary_2plus_auroc']:.3f}",
                flush=True,
            )
    return out


def compute_bh_fdr_tables() -> dict:
    """Add exact Benjamini-Hochberg FDR q-values to Table 2 (126 Cross-FM) & Table 3 (18 Dual-Head)."""
    em = json.loads((OUT / "error_mode_and_3fm_summary.json").read_text(encoding="utf-8"))
    t2_p = OUT / "table2_cross_fm_matrix.csv"
    df2 = pd.read_csv(t2_p)

    # Extract exact two-sided bootstrap p-values from error_mode_and_3fm_summary.json
    p_br = np.array([float(r["delta_vs_neg_brightness"]["p_boot_two_sided"]) for r in em["cross_fm_audit"]])
    p_vd = np.array([float(r["delta_vs_raw_vdab"]["p_boot_two_sided"]) for r in em["cross_fm_audit"]])
    q_br = bh_fdr(p_br)
    q_vd = bh_fdr(p_vd)
    df2["p_vs_neg_br"] = np.round(p_br, 5)
    df2["q_fdr_vs_neg_br"] = np.round(q_br, 5)
    df2["sig_fdr05_gt0_vs_neg_br"] = (q_br < 0.05) & (df2["delta_vs_neg_br"] > 0)
    df2["p_vs_vdab"] = np.round(p_vd, 5)
    df2["q_fdr_vs_vdab"] = np.round(q_vd, 5)
    df2["sig_fdr05_gt0_vs_vdab"] = (q_vd < 0.05) & (df2["delta_vs_vdab"] > 0)
    df2.to_csv(OUT / "table2_cross_fm_matrix_fdr.csv", index=False)

    t3 = pd.read_csv(OUT / "table3_dual_head_summary.csv")
    t3["q_fdr_vs_br"] = np.round(bh_fdr(t3["p_vs_br"].to_numpy()), 5)
    t3["q_fdr_vs_mse"] = np.round(bh_fdr(t3["p_vs_mse"].to_numpy()), 5)
    t3.to_csv(OUT / "table3_dual_head_summary_fdr.csv", index=False)

    fdr_summary = {
        "cross_fm_n": int(len(df2)),
        "cross_fm_sig_fdr05_gt0_vs_neg_br": int(df2["sig_fdr05_gt0_vs_neg_br"].sum()),
        "cross_fm_sig_fdr05_gt0_vs_vdab": int(df2["sig_fdr05_gt0_vs_vdab"].sum()),
        "cross_fm_sig_fdr01_gt0_vs_neg_br": int(((q_br < 0.01) & (df2["delta_vs_neg_br"] > 0)).sum()),
        "cross_fm_sig_fdr01_gt0_vs_vdab": int(((q_vd < 0.01) & (df2["delta_vs_vdab"] > 0)).sum()),
        "dual_head_n": int(len(t3)),
        "dual_head_sig_fdr05_gt0_vs_br": int(((t3["q_fdr_vs_br"] < 0.05) & (t3["delta_vs_br"] > 0)).sum()),
        "dual_head_sig_fdr05_gt0_vs_mse": int(((t3["q_fdr_vs_mse"] < 0.05) & (t3["delta_vs_mse"] > 0)).sum()),
    }
    print("\n=== BH-FDR SUMMARY ===", json.dumps(fdr_summary, indent=2), flush=True)
    return fdr_summary


def main() -> None:
    print("=== Phase 1A-1: Manifold Misalignment Remediation on IHC4BC-HER2 (OOF) ===", flush=True)
    ihc_res = run_ihc4bc_remediation()
    print("\n=== Phase 1A-2: Zero-Shot Remediation on Official BCI-HER2 Test (n=977) ===", flush=True)
    bci_res = run_bci_remediation()
    print("\n=== Phase 1A-3: Benjamini-Hochberg FDR Multiple-Testing Correction ===", flush=True)
    fdr_res = compute_bh_fdr_tables()

    out_p = OUT / "v3_manifold_remediation_and_fdr.json"
    out_p.write_text(
        json.dumps({"ihc4bc_oof": ihc_res, "bci_zeroshot": bci_res, "bh_fdr": fdr_res}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
