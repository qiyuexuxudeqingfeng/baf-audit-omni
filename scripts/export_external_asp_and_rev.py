"""Export 256px JPEG-q95 predictions for ALL virtual-IHC generators across cohorts:
  - ResUNet (v1 baseline)
  - Local ASP/CUT (v2)
  - Official MICCAI 2023 pretrained ASP checkpoints (strictly zero-shot cross-cohort!)
  - Cross-center 2nd biomarker: IHC4BC-ER -> MIST-ER (FOV-matched 549 -> 256 px)

Guarantees apples-to-apples comparison at identical 256x256 resolution, identical
JPEG-q95 encoding, and identical zero-leakage WSI folds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from 算法.models.resunet import ResUNet  # noqa: E402
from v2_新评价模型.src.generators.asp_official import load_official_asp  # noqa: E402
from v2_新评价模型.src.generators.cut_asp import ResnetGenerator  # noqa: E402

INDEX_PATH = ROOT / "v2_新评价模型" / "outputs" / "index_v2.parquet"
MIST_EXTRA_PATH = ROOT / "v2_新评价模型" / "outputs" / "index_mist_extra_markers.parquet"
ASP_OFF_DIR = ROOT / "预训练权重" / "asp_official"
OUT_ROOT = ROOT / "v2_新评价模型" / "exports"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


class HeOnlyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, size: int = 256, center_crop: int | None = None):
        self.df = df.reset_index(drop=True)
        self.size = size
        self.center_crop = center_crop

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        buf = np.fromfile(str(r["he_abs_path"]), dtype=np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Failed to read {r['he_abs_path']}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if self.center_crop is not None:
            h, w = im.shape[:2]
            c = min(self.center_crop, h, w)
            y0, x0 = (h - c) // 2, (w - c) // 2
            im = im[y0:y0 + c, x0:x0 + c]
        if im.shape[0] != self.size or im.shape[1] != self.size:
            im = cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return {
            "he": torch.from_numpy(im).permute(2, 0, 1).float() / 255.0,
            "filename": str(r["filename"]),
        }


def save_jpg(arr_chw: np.ndarray, out_path: Path, quality: int = 95) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = (np.clip(arr_chw.transpose(1, 2, 0), 0, 1) * 255.0).round().astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        out_path.write_bytes(enc.tobytes())


def load_resunet(ckpt: Path, device: torch.device) -> torch.nn.Module:
    m = ResUNet(3, 3, 32, True).to(device)
    st = torch.load(ckpt, map_location=device, weights_only=False)
    m.load_state_dict(st["model"] if "model" in st else st)
    m.eval()
    return m


def load_asp(ckpt: Path, device: torch.device) -> torch.nn.Module:
    st = torch.load(ckpt, map_location=device, weights_only=False)
    a = st.get("args", {})
    m = ResnetGenerator(3, 3, ngf=int(a.get("ngf", 64)), n_blocks=int(a.get("n_blocks", 9))).to(device)
    m.load_state_dict(st["gen"])
    m.eval()
    return m


def export_df(
    model: torch.nn.Module,
    df: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    center_crop: int | None = None,
    use_amp: bool = True,
) -> None:
    use_bf16 = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    loader = DataLoader(
        HeOnlyDataset(df, center_crop=center_crop),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"export -> {out_dir.name}"):
            he = batch["he"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(he)
            arr = pred.float().clamp(0, 1).cpu().numpy()
            for j, fn in enumerate(batch["filename"]):
                save_jpg(arr[j], out_dir / (Path(fn).stem + ".jpg"), quality=95)


JOBS = [
    "resunet_ihc4bc_oof", "resunet_mist_zs", "resunet_her2match_zs",
    "asp_mist_zs", "asp_her2match_zs", "resunet_er_oof",
    # Official MICCAI 2023 pretrained ASP checkpoints (strictly cross-cohort zero-shot!)
    "asp_bci_ihc4bc_zs", "asp_bci_mist_zs", "asp_bci_her2match_zs",
    "asp_mist_ihc4bc_zs", "asp_mist_her2match_zs", "asp_mist_er_ihc4bc_zs",
    # Cross-center 2nd biomarker: IHC4BC-ER -> MIST-ER (549 -> 256 px FOV-matched)
    "resunet_er_mist_zs", "asp_er_mist_zs",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=JOBS)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(INDEX_PATH)

    if args.job == "resunet_ihc4bc_oof":
        sub = idx[idx["cohort"] == "IHC4BC-HER2"]
        m0 = load_resunet(ROOT / "输出" / "论文实验_IHC4BC" / "生成器.pt", device)
        m1 = load_resunet(ROOT / "输出" / "论文实验_IHC4BC" / "生成器_镜像.pt", device)
        out = OUT_ROOT / "IHC4BC-HER2_resunet"
        export_df(m0, sub[sub["oof_fold"] == 0], out, device, args.batch_size)
        export_df(m1, sub[sub["oof_fold"] == 1], out, device, args.batch_size)
    elif args.job == "resunet_mist_zs":
        sub = idx[idx["cohort"] == "MIST-HER2"]
        m0 = load_resunet(ROOT / "输出" / "论文实验_IHC4BC" / "生成器.pt", device)
        export_df(m0, sub, OUT_ROOT / "MIST-HER2_resunet_zs", device, args.batch_size)
    elif args.job == "resunet_her2match_zs":
        sub = idx[idx["cohort"] == "HER2match"]
        m0 = load_resunet(ROOT / "输出" / "论文实验_IHC4BC" / "生成器.pt", device)
        export_df(m0, sub, OUT_ROOT / "HER2match_resunet_zs", device, args.batch_size)
    elif args.job == "asp_mist_zs":
        sub = idx[idx["cohort"] == "MIST-HER2"]
        m0 = load_asp(ROOT / "v2_新评价模型" / "checkpoints" / "asp_IHC4BC-HER2_fold0" / "best_gen.pt", device)
        export_df(m0, sub, OUT_ROOT / "MIST-HER2_asp_zs", device, args.batch_size)
    elif args.job == "asp_her2match_zs":
        sub = idx[idx["cohort"] == "HER2match"]
        m0 = load_asp(ROOT / "v2_新评价模型" / "checkpoints" / "asp_IHC4BC-HER2_fold0" / "best_gen.pt", device)
        export_df(m0, sub, OUT_ROOT / "HER2match_asp_zs", device, args.batch_size)
    elif args.job == "resunet_er_oof":
        sub = idx[idx["cohort"] == "IHC4BC-ER"]
        m0 = load_resunet(ROOT / "输出" / "论文实验_ER" / "生成器.pt", device)
        m1 = load_resunet(ROOT / "输出" / "论文实验_ER" / "生成器_镜像.pt", device)
        out = OUT_ROOT / "IHC4BC-ER_resunet"
        export_df(m0, sub[sub["oof_fold"] == 0], out, device, args.batch_size)
        export_df(m1, sub[sub["oof_fold"] == 1], out, device, args.batch_size)
    # --- Official MICCAI 2023 pretrained ASP (spectral_norm -> keep fp32 for exact parity!) ---
    elif args.job == "asp_bci_ihc4bc_zs":
        m = load_official_asp(ASP_OFF_DIR / "bci_her2_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "IHC4BC-HER2"], OUT_ROOT / "IHC4BC-HER2_asp_bci_zs", device, args.batch_size, use_amp=False)
    elif args.job == "asp_bci_mist_zs":
        m = load_official_asp(ASP_OFF_DIR / "bci_her2_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "MIST-HER2"], OUT_ROOT / "MIST-HER2_asp_bci_zs", device, args.batch_size, use_amp=False)
    elif args.job == "asp_bci_her2match_zs":
        m = load_official_asp(ASP_OFF_DIR / "bci_her2_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "HER2match"], OUT_ROOT / "HER2match_asp_bci_zs", device, args.batch_size, use_amp=False)
    elif args.job == "asp_mist_ihc4bc_zs":
        m = load_official_asp(ASP_OFF_DIR / "mist_her2_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "IHC4BC-HER2"], OUT_ROOT / "IHC4BC-HER2_asp_mist_zs", device, args.batch_size, use_amp=False)
    elif args.job == "asp_mist_her2match_zs":
        m = load_official_asp(ASP_OFF_DIR / "mist_her2_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "HER2match"], OUT_ROOT / "HER2match_asp_mist_zs", device, args.batch_size, use_amp=False)
    elif args.job == "asp_mist_er_ihc4bc_zs":
        m = load_official_asp(ASP_OFF_DIR / "mist_er_lambda_linear_G.pth", device)
        export_df(m, idx[idx["cohort"] == "IHC4BC-ER"], OUT_ROOT / "IHC4BC-ER_asp_mist_zs", device, args.batch_size, use_amp=False)
    # --- Cross-center 2nd biomarker: MIST-ER (FOV-matched center crop 549 -> 256 px) ---
    elif args.job == "resunet_er_mist_zs":
        mx = pd.read_parquet(MIST_EXTRA_PATH)
        sub = mx[mx["cohort"] == "MIST-ER"]
        m0 = load_resunet(ROOT / "输出" / "论文实验_ER" / "生成器.pt", device)
        export_df(m0, sub, OUT_ROOT / "MIST-ER_resunet_zs", device, args.batch_size, center_crop=549)
    elif args.job == "asp_er_mist_zs":
        mx = pd.read_parquet(MIST_EXTRA_PATH)
        sub = mx[mx["cohort"] == "MIST-ER"]
        m0 = load_asp(ROOT / "v2_新评价模型" / "checkpoints" / "asp_IHC4BC-ER_fold0" / "best_gen.pt", device)
        export_df(m0, sub, OUT_ROOT / "MIST-ER_asp_zs", device, args.batch_size, center_crop=549)

    print(f"DONE job={args.job}")


if __name__ == "__main__":
    main()
