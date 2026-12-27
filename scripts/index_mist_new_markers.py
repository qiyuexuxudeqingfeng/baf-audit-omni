"""Build FOV-matched, strictly external metadata index for MIST-ER, MIST-PR, and MIST-Ki67.

Zero leakage rule:
  - Ignores official train/val split (same WSI appears in both!).
  - Extracts WSI ID from filename prefix before first '_'.
  - Marks all rows as role='external_test', oof_fold=-1, with crop_to=549 (FOV=255.9 um,
    matching HER2match 0.25 um/px * 1024 px = 256.0 um -> effective 1.0 um/px at 256px).

Output:
  - v2_新评价模型/outputs/index_mist_extra_markers.parquet
  - v2_新评价模型/outputs/index_mist_extra_markers.summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEW_ROOT = ROOT / "数据" / "new_datasets"
OUT = ROOT / "v2_新评价模型" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def scan_mist_marker(subdir: str, marker: str) -> list[dict]:
    base = NEW_ROOT / subdir / marker / "TrainValAB"
    if not base.is_dir():
        raise FileNotFoundError(f"Missing expected folder: {base}")
    rows = []
    for sp in ("train", "val"):
        da = base / f"{sp}A"
        db = base / f"{sp}B"
        if not da.is_dir() or not db.is_dir():
            continue
        b_map = {p.name: p for p in db.iterdir() if p.is_file()}
        for pa in sorted(p for p in da.iterdir() if p.is_file()):
            pb = b_map.get(pa.name)
            if pb is None:
                continue
            wsi = pa.name.split("_")[0]
            rows.append({
                "cohort": f"MIST-{marker}",
                "marker": marker,
                "role": "external_test",
                "oof_fold": -1,
                "wsi_id": wsi,
                "patient_id": wsi,
                "filename": f"{marker}_{sp}_{pa.name}",
                "source_split": sp,
                "source_filename": pa.name,
                "he_abs_path": str(pa.resolve()),
                "ihc_abs_path": str(pb.resolve()),
                "source_mpp_um": 0.4661,
                "center_crop_px": 549,
                "source_size_px": 1024,
            })
    return rows


def main() -> None:
    rows = []
    rows.extend(scan_mist_marker("mist_er", "ER"))
    rows.extend(scan_mist_marker("mist_pr", "PR"))
    rows.extend(scan_mist_marker("mist_ki67", "Ki67"))

    df = pd.DataFrame(rows)
    out_pq = OUT / "index_mist_extra_markers.parquet"
    df.to_parquet(out_pq, index=False)

    summary = {}
    for cohort, g in df.groupby("cohort"):
        tr_w = set(g[g["source_split"] == "train"]["wsi_id"])
        va_w = set(g[g["source_split"] == "val"]["wsi_id"])
        summary[cohort] = {
            "n_pairs": int(len(g)),
            "n_wsi": int(g["wsi_id"].nunique()),
            "official_train_val_wsi_overlap": len(tr_w & va_w),
            "patches_per_wsi_median": float(g.groupby("wsi_id").size().median()),
        }
    out_js = OUT / "index_mist_extra_markers.summary.json"
    out_js.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {out_pq}\nSaved: {out_js}")


if __name__ == "__main__":
    main()
