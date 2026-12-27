"""Evaluate newly downloaded bci_her2_256_q95.tar (official 0/1+/2+/3+ clinical grades!)
using ALL HER2 generators (ResUNet, local ASP, official ASP-MIST, and BBDM if present)
and ALL 3 pathology foundation models (Phikon-v1, Phikon-v2, Midnight-12k).

Extracts strictly zero-shot ordinal QWK (quadratic weighted kappa), macro-AUROC,
and binary HER2+ (>=2+ / 3+ vs 0/1+) slide/patch metrics + Manifold Misalignment test!
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from 算法.models.resunet import ResUNet  # noqa: E402
from v2_新评价模型.src.generators.asp_official import load_official_asp  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import ResnetGenerator  # noqa: E402

TAR_PATH = ROOT / "数据" / "new_datasets" / "_zips" / "bci_her2_256_q95.tar"
DATA_DIR = ROOT / "数据" / "new_datasets" / "bci_her2"
EXPORTS = ROOT / "v2_新评价模型" / "exports"
OUT = ROOT / "v2_新评价模型" / "outputs"
SCORE_MAP = {"0": 0, "1+": 1, "2+": 2, "3+": 3}


def ensure_extracted() -> pd.DataFrame:
    man_candidates = list(DATA_DIR.rglob("manifest.csv"))
    if not man_candidates:
        if not TAR_PATH.exists():
            raise SystemExit(f"Missing {TAR_PATH}. Download bci_her2_256_q95.tar from Drive /MyDrive/vi_hc_v2/ first.")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {TAR_PATH} -> {DATA_DIR} ...", flush=True)
        with tarfile.open(TAR_PATH, "r:*") as tf:
            tf.extractall(DATA_DIR)
        man_candidates = list(DATA_DIR.rglob("manifest.csv"))
    assert man_candidates, f"No manifest.csv found inside {DATA_DIR}"
    df = pd.read_csv(man_candidates[0])
    base = man_candidates[0].parent
    df["he_abs"] = df["he_rel"].apply(lambda r: str(base / str(r)))
    df["ihc_abs"] = df["ihc_rel"].apply(lambda r: str(base / str(r)))
    df["score_int"] = df["score_label"].astype(str).map(SCORE_MAP)
    df = df.dropna(subset=["score_int"]).reset_index(drop=True)
    df["score_int"] = df["score_int"].astype(int)
    print(f"BCI-HER2 loaded: {len(df)} pairs | scores={df['score_int'].value_counts().sort_index().to_dict()}", flush=True)
    return df


class SimplePathDS(Dataset):
    def __init__(self, paths: list[str], names: list[str]):
        self.paths, self.names = paths, names

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        im = cv2.imdecode(np.fromfile(self.paths[i], dtype=np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (256, 256):
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        return {"x": torch.from_numpy(im).permute(2, 0, 1).float() / 255.0, "name": self.names[i]}


def export_gen(model, df: pd.DataFrame, out_dir: Path, device: torch.device, use_amp: bool = True) -> None:
    if out_dir.exists() and len(list(out_dir.glob("*.jpg"))) >= len(df):
        print(f"Skip existing export: {out_dir.name}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(SimplePathDS(df["he_abs"].tolist(), df["filename"].astype(str).tolist()), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    amp_ok = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.no_grad():
        for b in tqdm(loader, desc=f"BCI export {out_dir.name}"):
            x = b["x"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                y = model(x)
            arr = y.float().clamp(0, 1).cpu().numpy()
            for j, nm in enumerate(b["name"]):
                u8 = (arr[j].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok:
                    (out_dir / (Path(nm).stem + ".jpg")).write_bytes(enc.tobytes())


def main() -> None:
    df = ensure_extracted()
    # Evaluate on official BCI test split (977 pairs) strictly zero-shot!
    test_df = df[df["split"].astype(str) == "test"].reset_index(drop=True)
    if test_df.empty:
        test_df = df
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Export strictly non-BCI-trained generators on BCI test split!
    m_res = ResUNet(3, 3, 32, True).to(device)
    st_r = torch.load(ROOT / "输出" / "论文实验_IHC4BC" / "生成器.pt", map_location=device, weights_only=False)
    m_res.load_state_dict(st_r["model"] if "model" in st_r else st_r); m_res.eval()
    export_gen(m_res, test_df, EXPORTS / "BCI-test_resunet_zs", device, use_amp=True)

    st_a = torch.load(ROOT / "v2_新评价模型" / "checkpoints" / "asp_IHC4BC-HER2_fold0" / "best_gen.pt", map_location=device, weights_only=False)
    m_asp = ResnetGenerator(3, 3, ngf=int(st_a.get("args", {}).get("ngf", 64)), n_blocks=int(st_a.get("args", {}).get("n_blocks", 9))).to(device)
    m_asp.load_state_dict(st_a["gen"]); m_asp.eval()
    export_gen(m_asp, test_df, EXPORTS / "BCI-test_asp_zs", device, use_amp=True)

    m_am = load_official_asp(ROOT / "预训练权重" / "asp_official" / "mist_her2_lambda_linear_G.pth", device)
    export_gen(m_am, test_df, EXPORTS / "BCI-test_asp_mist_zs", device, use_amp=False)

    # Encode with ALL 3 pathology foundation models (Phikon-v1, Phikon-v2, Midnight-12k) + HED DAB baseline!
    from transformers import AutoImageProcessor, AutoModel
    import torch.nn.functional as F
    from skimage.color import rgb2hed

    def hed_dab_means(paths: list[str]) -> np.ndarray:
        vals = []
        for p in paths:
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if im.shape[:2] != (256, 256):
                im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
            vals.append(float(rgb2hed(im.astype(np.float32) / 255.0)[..., 2].mean()))
        return np.asarray(vals, dtype=np.float32)

    y = test_df["score_int"].to_numpy()
    y_pos = (y >= 2).astype(int)
    he_paths = test_df["he_abs"].tolist()
    re_paths = test_df["ihc_abs"].tolist()
    gen_paths = {
        "resunet_zs": [str(EXPORTS / "BCI-test_resunet_zs" / (Path(n).stem + ".jpg")) for n in test_df["filename"]],
        "asp_zs": [str(EXPORTS / "BCI-test_asp_zs" / (Path(n).stem + ".jpg")) for n in test_df["filename"]],
        "asp_mist_zs": [str(EXPORTS / "BCI-test_asp_mist_zs" / (Path(n).stem + ".jpg")) for n in test_df["filename"]],
    }

    rep = {
        "dataset": "BCI-HER2 official test split (zero-shot generators, patch-level 5-fold CV; WSI IDs unavailable in public BCI)",
        "n": int(len(y)),
        "score_counts": {str(k): int((y == k).sum()) for k in range(4)},
        "hed_dab_baseline": {},
        "fms": {},
    }

    dab_he = hed_dab_means(he_paths)
    dab_re = hed_dab_means(re_paths)
    rep["hed_dab_baseline"]["real_ihc"] = {
        "spearman": float(spearmanr(y, dab_re).statistic),
        "binary_2plus_auroc": float(roc_auc_score(y_pos, dab_re)),
    }
    rep["hed_dab_baseline"]["he_control"] = {
        "spearman": float(spearmanr(y, dab_he).statistic),
        "binary_2plus_auroc": float(roc_auc_score(y_pos, dab_he)),
    }
    for g, ps in gen_paths.items():
        dg = hed_dab_means(ps)
        rep["hed_dab_baseline"][g] = {
            "spearman": float(spearmanr(y, dg).statistic),
            "binary_2plus_auroc": float(roc_auc_score(y_pos, dg)),
        }

    def boot_summary(p_cls, pr4, n_boot: int = 4000, seed: int = 42):
        pt_qwk = float(cohen_kappa_score(y, p_cls, weights="quadratic"))
        pt_mac = float(roc_auc_score(y, pr4, multi_class="ovr", average="macro"))
        pt_bin = float(roc_auc_score(y_pos, pr4[:, 2:].sum(1)))
        exp_g = pr4 @ np.array([0, 1, 2, 3])
        pt_rho = float(spearmanr(y, exp_g).statistic)
        rng = np.random.default_rng(seed)
        n = len(y)
        qwks, bins = [], []
        for _ in range(n_boot):
            ii = rng.integers(0, n, size=n)
            if np.unique(y_pos[ii]).size < 2:
                continue
            qwks.append(cohen_kappa_score(y[ii], p_cls[ii], weights="quadratic"))
            bins.append(roc_auc_score(y_pos[ii], pr4[ii, 2:].sum(1)))
        return {
            "qwk_ordinal": pt_qwk,
            "qwk_ci95": [float(np.percentile(qwks, 2.5)), float(np.percentile(qwks, 97.5))],
            "macro_auroc_4cls": pt_mac,
            "binary_2plus_auroc": pt_bin,
            "bin_ci95": [float(np.percentile(bins, 2.5)), float(np.percentile(bins, 97.5))],
            "expected_grade_spearman": pt_rho,
        }

    fm_specs = [
        ("phikonv1", ROOT / "预训练权重" / "phikon", False),
        ("phikonv2", ROOT / "预训练权重" / "phikon-v2", False),
        ("midnight", ROOT / "预训练权重" / "midnight", True),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fm_tag, fm_dir, is_mid in fm_specs:
        if not fm_dir.exists():
            continue
        print(f"\n=== BCI-HER2 FM: {fm_tag} ===", flush=True)
        if is_mid:
            fm = AutoModel.from_pretrained(str(fm_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
            mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        else:
            proc = AutoImageProcessor.from_pretrained(str(fm_dir), local_files_only=True)
            fm = AutoModel.from_pretrained(str(fm_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
            mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
            std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

        @torch.no_grad()
        def enc_paths(paths: list[str]) -> np.ndarray:
            bs = 16 if is_mid else 32
            loader = DataLoader(SimplePathDS(paths, [str(i) for i in range(len(paths))]), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
            out = []
            for b in loader:
                x = F.interpolate(b["x"].to(device, non_blocking=True), size=(224, 224), mode="bilinear", align_corners=False)
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hs = fm(pixel_values=x).last_hidden_state
                    if is_mid:
                        e = torch.cat([hs[:, 0, :], hs[:, 1:, :].mean(dim=1)], dim=-1)
                    else:
                        e = hs[:, 0, :]
                out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
            return np.concatenate(out, axis=0)

        emb_he = enc_paths(he_paths)
        emb_re = enc_paths(re_paths)
        emb_gens = {g: enc_paths(ps) for g, ps in gen_paths.items()}
        del fm
        torch.cuda.empty_cache()

        pred_re = np.zeros(len(y), dtype=int); prob_re = np.zeros((len(y), 4), dtype=np.float32)
        pred_he_own = np.zeros(len(y), dtype=int); prob_he_own = np.zeros((len(y), 4), dtype=np.float32)
        preds_vr = {g: np.zeros(len(y), dtype=int) for g in emb_gens}
        probs_vr = {g: np.zeros((len(y), 4), dtype=np.float32) for g in emb_gens}
        preds_vo = {g: np.zeros(len(y), dtype=int) for g in emb_gens}
        probs_vo = {g: np.zeros((len(y), 4), dtype=np.float32) for g in emb_gens}

        for tr, te in skf.split(emb_re, y):
            sr = StandardScaler().fit(emb_re[tr])
            cr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sr.transform(emb_re[tr]), y[tr])
            prob_re[te] = cr.predict_proba(sr.transform(emb_re[te])); pred_re[te] = prob_re[te].argmax(1)

            sh = StandardScaler().fit(emb_he[tr])
            ch = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sh.transform(emb_he[tr]), y[tr])
            prob_he_own[te] = ch.predict_proba(sh.transform(emb_he[te])); pred_he_own[te] = prob_he_own[te].argmax(1)

            for g, eg in emb_gens.items():
                probs_vr[g][te] = cr.predict_proba(sr.transform(eg[te])); preds_vr[g][te] = probs_vr[g][te].argmax(1)
                sg = StandardScaler().fit(eg[tr])
                cg = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sg.transform(eg[tr]), y[tr])
                probs_vo[g][te] = cg.predict_proba(sg.transform(eg[te])); preds_vo[g][te] = probs_vo[g][te].argmax(1)

        fm_rep = {
            "real_ihc": boot_summary(pred_re, prob_re),
            "he_own": boot_summary(pred_he_own, prob_he_own),
            "generators": {},
        }
        for g, eg in emb_gens.items():
            fm_rep["generators"][g] = {
                "cos_vihc_real": float((eg * emb_re).sum(1).mean()),
                "vihc_own": boot_summary(preds_vo[g], probs_vo[g]),
                "vihc_through_real": boot_summary(preds_vr[g], probs_vr[g]),
            }
            print(f"  [{fm_tag}] {g:12s} | cos={fm_rep['generators'][g]['cos_vihc_real']:.3f} | QWK own={fm_rep['generators'][g]['vihc_own']['qwk_ordinal']:.3f} ->real={fm_rep['generators'][g]['vihc_through_real']['qwk_ordinal']:.3f} | bin2+ own={fm_rep['generators'][g]['vihc_own']['binary_2plus_auroc']:.3f} ->real={fm_rep['generators'][g]['vihc_through_real']['binary_2plus_auroc']:.3f}", flush=True)
        rep["fms"][fm_tag] = fm_rep

    # Keep top-level alias to phikonv2 for backward compatibility
    if "phikonv2" in rep["fms"]:
        rep["real_ihc"] = rep["fms"]["phikonv2"]["real_ihc"]
        rep["he_own"] = rep["fms"]["phikonv2"]["he_own"]
        rep["generators"] = rep["fms"]["phikonv2"]["generators"]

    out_p = OUT / "bci_her2_ordinal_qwk_summary.json"
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
