"""Pack a slim 256px JPEG-q95 .tar archive for Colab BBDM burst runs.

Designed for strict daily network-traffic budgets (~10 GB/day):
  - Instead of uploading 27.5 GB of 1000-1024px raw images, packs resized 256x256
    JPEG (quality 95) pairs referenced by index_v2.parquet.
  - MIST-HER2 already uses FOV-matched 256px staged images.
  - Writes to E:/v2_colab_data/ by default so C:/ and D:/ stay spacious.

Usage:
    python v2_新评价模型/scripts/day2_pack_colab_tar.py --cohorts IHC4BC-HER2 HER2match MIST-HER2
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "v2_新评价模型" / "outputs" / "index_v2.parquet"


def encode_jpg_256(src_path: str, size: int = 256, quality: int = 95) -> bytes:
    buf = np.fromfile(src_path, dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"Failed to decode: {src_path}")
    if im.shape[0] != size or im.shape[1] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {src_path}")
    return enc.tobytes()


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["IHC4BC-HER2", "HER2match", "MIST-HER2"])
    ap.add_argument("--out-dir", default="E:/v2_colab_data")
    ap.add_argument("--name", default="v2_her2_256_q95.tar")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / args.name

    df = pd.read_parquet(INDEX_PATH)
    df = df[df["cohort"].isin(args.cohorts)].reset_index(drop=True)
    print(f"Packing {len(df)} pairs across {args.cohorts} -> {tar_path}", flush=True)

    # Compact index CSV inside tar using relative paths inside /content/data
    idx_cols = [
        "cohort", "marker", "role", "oof_fold", "wsi_id", "patient_id",
        "filename", "tar_he_rel", "tar_ihc_rel", "her2_slide_label",
    ]
    idx_csv = df[idx_cols].to_csv(index=False).encode("utf-8")

    t0 = time.time()
    n_bytes = 0
    with tarfile.open(tar_path, "w") as tf:
        add_bytes(tf, "index_colab.csv", idx_csv)
        n_bytes += len(idx_csv)
        for r in tqdm(df.itertuples(index=False), total=len(df), desc="pack"):
            he_b = encode_jpg_256(r.he_abs_path, args.size, args.quality)
            ihc_b = encode_jpg_256(r.ihc_abs_path, args.size, args.quality)
            add_bytes(tf, str(r.tar_he_rel), he_b)
            add_bytes(tf, str(r.tar_ihc_rel), ihc_b)
            n_bytes += len(he_b) + len(ihc_b)

    sz_mb = tar_path.stat().st_size / (1024 ** 2)
    meta = {
        "tar_path": str(tar_path),
        "cohorts": args.cohorts,
        "n_pairs": int(len(df)),
        "image_size": args.size,
        "jpeg_quality": args.quality,
        "size_mb": round(sz_mb, 2),
        "size_gb": round(sz_mb / 1024.0, 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = out_dir / (tar_path.stem + ".manifest.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
