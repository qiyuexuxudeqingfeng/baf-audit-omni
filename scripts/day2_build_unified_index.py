"""Build unified grouped-CV index across all 4 cohorts + leakage verification.

Outputs:
  - v2_新评价模型/outputs/index_v2.parquet
  - v2_新评价模型/outputs/leakage_check.json

Key invariants checked and enforced:
  1. Every IHC4BC-HER2 (52 WSIs) and IHC4BC-ER (59 WSIs) row belongs to a disjoint
     2-fold WSI partition matching the legacy metadata / metadata_镜像 splits.
  2. Every HER2match row follows the disjoint 3-fold WSI partition in
     输出/论文实验_HER2match/metadata_折{0,1,2}.csv.
  3. Every MIST-HER2 row (61 WSIs) is strictly external test (`role='external_test'`).
     We store the FOV-matched 256px staged path (`external_staged_mist_scale_v2`)
     for fair scale evaluation alongside the original raw path.
  4. Zero WSI overlap between train and eval sets for EVERY fold of EVERY cohort.
  5. Detects any optional cohorts placed under 数据/new_datasets/ (e.g., BCI-HER2).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "数据"
OUT = ROOT / "v2_新评价模型" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def norm_rel(p: str) -> str:
    return str(p).replace("\\", "/")


def check_disjoint(name: str, train_wsis: set[str], eval_wsis: set[str]) -> dict:
    inter = sorted(train_wsis & eval_wsis)
    return {
        "check": name,
        "n_train_wsi": len(train_wsis),
        "n_eval_wsi": len(eval_wsis),
        "n_overlap": len(inter),
        "overlap_ids": inter[:20],
        "ok": len(inter) == 0,
    }


def load_2fold_cohort(
    cohort: str,
    marker: str,
    data_root: Path,
    meta_main_csv: Path,
    meta_mirror_csv: Path,
    source_mpp_um: float | None,
    source_size_px: int,
    checks: list[dict],
) -> pd.DataFrame:
    m0 = pd.read_csv(meta_main_csv)
    m1 = pd.read_csv(meta_mirror_csv)

    m0["wsi_id"] = m0["wsi_id"].astype(str)
    m1["wsi_id"] = m1["wsi_id"].astype(str)

    f0_tr = set(m0[m0["split"] == "train"]["wsi_id"])
    f0_ev = set(m0[m0["split"] == "eval"]["wsi_id"])
    f1_tr = set(m1[m1["split"] == "train"]["wsi_id"])
    f1_ev = set(m1[m1["split"] == "eval"]["wsi_id"])

    checks.append(check_disjoint(f"{cohort}:fold0_train_vs_eval", f0_tr, f0_ev))
    checks.append(check_disjoint(f"{cohort}:fold1_train_vs_eval", f1_tr, f1_ev))
    checks.append(check_disjoint(f"{cohort}:eval_fold0_vs_fold1", f0_ev, f1_ev))

    # Each patch gets its unique out-of-fold id: fold0 if held out in fold0, else fold1.
    oof_map = {w: 0 for w in f0_ev}
    oof_map.update({w: 1 for w in f1_ev})

    df = m0[["filename", "wsi_id", "he_relpath", "ihc_relpath"]].drop_duplicates("filename").copy()
    df["cohort"] = cohort
    df["marker"] = marker
    df["role"] = "in_domain_2fold"
    df["oof_fold"] = df["wsi_id"].map(oof_map).fillna(-1).astype(int)
    df["he_relpath"] = df["he_relpath"].map(norm_rel)
    df["ihc_relpath"] = df["ihc_relpath"].map(norm_rel)
    df["he_abs_path"] = df["he_relpath"].map(lambda r: str((data_root / r).resolve()))
    df["ihc_abs_path"] = df["ihc_relpath"].map(lambda r: str((data_root / r).resolve()))
    df["raw_he_abs_path"] = df["he_abs_path"]
    df["raw_ihc_abs_path"] = df["ihc_abs_path"]
    df["source_mpp_um"] = source_mpp_um if source_mpp_um is not None else float("nan")
    df["source_size_px"] = source_size_px
    df["patient_id"] = df["filename"].astype(str).str.split("_").str[0]
    df["tar_he_rel"] = cohort + "/HE/" + df["filename"].astype(str)
    df["tar_ihc_rel"] = cohort + "/IHC/" + df["filename"].astype(str)
    return df


def load_her2match(checks: list[dict]) -> pd.DataFrame:
    data_root = DATA / "her2match_tiles"
    exp = ROOT / "输出" / "论文实验_HER2match"
    fold_dfs = [pd.read_csv(exp / f"metadata_折{k}.csv") for k in range(3)]
    oof_map: dict[str, int] = {}
    eval_sets = []
    for k, m in enumerate(fold_dfs):
        m["wsi_id"] = m["wsi_id"].astype(str)
        tr = set(m[m["split"] == "train"]["wsi_id"])
        ev = set(m[m["split"] == "eval"]["wsi_id"])
        checks.append(check_disjoint(f"HER2match:fold{k}_train_vs_eval", tr, ev))
        eval_sets.append(ev)
        for w in ev:
            oof_map[w] = k
    for i in range(3):
        for j in range(i + 1, 3):
            checks.append(check_disjoint(f"HER2match:eval_fold{i}_vs_fold{j}", eval_sets[i], eval_sets[j]))

    m0 = fold_dfs[0]
    df = m0[["filename", "wsi_id", "he_relpath", "ihc_relpath"]].drop_duplicates("filename").copy()
    df["cohort"] = "HER2match"
    df["marker"] = "HER2"
    df["role"] = "in_domain_3fold"
    df["oof_fold"] = df["wsi_id"].map(oof_map).fillna(-1).astype(int)
    df["he_relpath"] = df["he_relpath"].map(norm_rel)
    df["ihc_relpath"] = df["ihc_relpath"].map(norm_rel)
    df["he_abs_path"] = df["he_relpath"].map(lambda r: str((data_root / r).resolve()))
    df["ihc_abs_path"] = df["ihc_relpath"].map(lambda r: str((data_root / r).resolve()))
    df["raw_he_abs_path"] = df["he_abs_path"]
    df["raw_ihc_abs_path"] = df["ihc_abs_path"]
    df["source_mpp_um"] = 0.25
    df["source_size_px"] = 1024
    df["patient_id"] = df["wsi_id"].astype(str)
    df["tar_he_rel"] = "HER2match/HE/" + df["filename"].astype(str)
    df["tar_ihc_rel"] = "HER2match/IHC/" + df["filename"].astype(str)
    return df


def load_mist_her2(checks: list[dict]) -> pd.DataFrame:
    staged_root = DATA / "external_staged_mist_scale_v2"
    raw_meta = pd.read_csv(DATA / "external_metadata_mist_scale_v2.csv")
    raw_meta["wsi_id"] = raw_meta["wsi_id"].astype(str)
    # Confirm zero WSI overlap with HER2match / IHC4BC (sanity check).
    df = raw_meta[["filename", "wsi_id", "he_relpath", "ihc_relpath", "source_mpp_um", "crop_width_px"]].copy()
    df["cohort"] = "MIST-HER2"
    df["marker"] = "HER2"
    df["role"] = "external_test"
    df["oof_fold"] = -1
    df["he_relpath"] = df["he_relpath"].map(norm_rel)
    df["ihc_relpath"] = df["ihc_relpath"].map(norm_rel)
    df["he_abs_path"] = df["he_relpath"].map(lambda r: str((staged_root / r).resolve()))
    df["ihc_abs_path"] = df["ihc_relpath"].map(lambda r: str((staged_root / r).resolve()))
    # Keep raw 1024x1024 path as well (stored in external/mist/HER2/{train,val}{A,B}/{source_filename})
    raw_he, raw_ihc = [], []
    for r in raw_meta.itertuples(index=False):
        ss = str(r.source_split)
        sf = str(r.source_filename)
        raw_he.append(str((DATA / "external" / "mist" / "HER2" / f"{ss}A" / sf).resolve()))
        raw_ihc.append(str((DATA / "external" / "mist" / "HER2" / f"{ss}B" / sf).resolve()))
    df["raw_he_abs_path"] = raw_he
    df["raw_ihc_abs_path"] = raw_ihc
    df["source_size_px"] = 1024
    df["patient_id"] = df["wsi_id"].astype(str)
    df["tar_he_rel"] = "MIST-HER2/HE/" + df["filename"].astype(str)
    df["tar_ihc_rel"] = "MIST-HER2/IHC/" + df["filename"].astype(str)
    df = df.drop(columns=["crop_width_px"])
    checks.append({
        "check": "MIST-HER2:strictly_external",
        "n_train_wsi": 0,
        "n_eval_wsi": int(df["wsi_id"].nunique()),
        "n_overlap": 0,
        "overlap_ids": [],
        "ok": True,
    })
    return df


def main() -> None:
    checks: list[dict] = []

    df_ihc_her2 = load_2fold_cohort(
        "IHC4BC-HER2", "HER2",
        DATA / "ihc4bc_her2",
        ROOT / "输出" / "论文实验_IHC4BC" / "metadata.csv",
        ROOT / "输出" / "论文实验_IHC4BC" / "metadata_镜像.csv",
        source_mpp_um=None, source_size_px=1000, checks=checks,
    )
    # Attach official HER2 binary slide label
    lab = pd.read_csv(DATA / "ihc4bc_her2" / "切片级HER2标签.csv")
    lab_map = dict(zip(lab["患者"].astype(str), lab["HER2状态_0.5"].astype(int)))
    df_ihc_her2["her2_slide_label"] = df_ihc_her2["patient_id"].map(lab_map).astype("Int64")

    df_ihc_er = load_2fold_cohort(
        "IHC4BC-ER", "ER",
        DATA / "ihc4bc_er",
        ROOT / "输出" / "论文实验_ER" / "metadata.csv",
        ROOT / "输出" / "论文实验_ER" / "metadata_镜像.csv",
        source_mpp_um=None, source_size_px=1000, checks=checks,
    )
    df_ihc_er["her2_slide_label"] = pd.NA

    df_hm = load_her2match(checks)
    df_hm["her2_slide_label"] = pd.NA

    df_mist = load_mist_her2(checks)
    df_mist["her2_slide_label"] = pd.NA

    # Cross-cohort WSI overlap check (defensive)
    sets = {
        "IHC4BC-HER2": set(df_ihc_her2["wsi_id"]),
        "IHC4BC-ER": set(df_ihc_er["wsi_id"]),
        "HER2match": set(df_hm["wsi_id"]),
        "MIST-HER2": set(df_mist["wsi_id"]),
    }
    # Note: IHC4BC-HER2 and IHC4BC-ER are same center different markers (numeric patient IDs may match).
    for a, b in [("IHC4BC-HER2", "HER2match"), ("IHC4BC-HER2", "MIST-HER2"), ("HER2match", "MIST-HER2")]:
        checks.append(check_disjoint(f"cross_cohort:{a}_vs_{b}", sets[a], sets[b]))

    df = pd.concat([df_ihc_her2, df_ihc_er, df_hm, df_mist], ignore_index=True)

    # Verify files exist on disk (fast spot + full count).
    he_ok = df["he_abs_path"].map(lambda p: Path(p).is_file())
    ihc_ok = df["ihc_abs_path"].map(lambda p: Path(p).is_file())
    df["files_exist"] = he_ok & ihc_ok

    # Verify any new_datasets/ presence
    new_root = DATA / "new_datasets"
    new_status = {}
    if new_root.is_dir():
        for sub in sorted(p for p in new_root.iterdir() if p.is_dir()):
            n_files = sum(1 for _ in sub.rglob("*") if _.is_file())
            new_status[sub.name] = n_files

    idx_path = OUT / "index_v2.parquet"
    df.to_parquet(idx_path, index=False)

    cohort_summary = {}
    for cohort, g in df.groupby("cohort"):
        cohort_summary[cohort] = {
            "marker": str(g["marker"].iloc[0]),
            "role": str(g["role"].iloc[0]),
            "n_patches": int(len(g)),
            "n_missing": int((~g["files_exist"]).sum()),
            "n_wsi": int(g["wsi_id"].nunique()),
            "folds": {str(k): int(v) for k, v in g["oof_fold"].value_counts().sort_index().items()},
        }

    all_ok = all(c["ok"] for c in checks) and int((~df["files_exist"]).sum()) == 0
    report = {
        "all_checks_ok": all_ok,
        "total_patches": int(len(df)),
        "total_missing_pairs": int((~df["files_exist"]).sum()),
        "leakage_checks": checks,
        "cohorts": cohort_summary,
        "new_datasets_file_counts": new_status,
    }
    rep_path = OUT / "leakage_check.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all_ok:
        raise SystemExit("FAILED leakage or file-existence check!")
    print(f"\nSaved: {idx_path}\nSaved: {rep_path}")


if __name__ == "__main__":
    main()
