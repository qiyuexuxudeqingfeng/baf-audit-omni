"""Local RTX 4060 Ti (0 CU) FOV-matched, resumable K=4 BBDM sampler for ER cohorts.

Produces:
  - v2_新评价模型/exports/IHC4BC-ER_bbdm/*.jpg      (strictly OOF fold0 + fold1, 14,413 imgs)
  - v2_新评价模型/exports/MIST-ER_bbdm_zs/*.jpg      (zero-shot fold0, center_crop=549 -> 256px, 5,153 imgs)
  - v2_新评价模型/checkpoints/bbdm_IHC4BC-ER_sampling/uncertainty_IHC4BC-ER.{npz,parquet}
  - v2_新评价模型/checkpoints/bbdm_IHC4BC-ER_sampling/uncertainty_MIST-ER.{npz,parquet}
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from 算法.models.diffusion import create_diffusion  # noqa: E402
from v2_新评价模型.colab.train_bbdm_v2 import approx_dab_torch, save_jpg  # noqa: E402

IDX_V2 = ROOT / "v2_新评价模型" / "outputs" / "index_v2.parquet"
IDX_MX = ROOT / "v2_新评价模型" / "outputs" / "index_mist_extra_markers.parquet"
CKPT_DIR = ROOT / "v2_新评价模型" / "checkpoints"
OUT_STAT = CKPT_DIR / "bbdm_IHC4BC-ER_sampling"
EXPORTS = ROOT / "v2_新评价模型" / "exports"

SEED = 42
STEPS = 20
K_SAMPLES = 4
ETA = 1.0
IMAGE_SIZE = 256
SHARD_SIZE = 160


class HeFOVDataset(Dataset):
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
            "wsi_id": str(r["wsi_id"]),
        }


def make_diff(ckpt_path: Path, device: torch.device):
    cfg = {
        "model": {
            "in_channels": 6, "out_channels": 3,
            "base_channels": 64, "channel_mults": [1, 2, 4, 4],
            "num_res_blocks": 2, "emb_dim": 256, "dropout": 0.0,
            "attention_at": [3], "grad_checkpoint": False,
        },
        "diffusion": {
            "num_timesteps": 1000, "schedule": "linear",
            "bridge_mode": "bbdm", "objective": "grad", "loss_type": "l1", "var_scale": 1.0,
        },
    }
    diff = create_diffusion(cfg).to(device)
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    diff.model.load_state_dict(st["model"])
    diff.model.eval()
    return diff


def sample_job(
    job_name: str,
    tc: str,
    ckpt_path: Path,
    df: pd.DataFrame,
    out_img_dir: Path,
    center_crop: int | None,
    device: torch.device,
    use_bf16: bool,
    bs: int,
) -> tuple[pd.DataFrame, dict]:
    shard_dir = OUT_STAT / "_shards" / job_name
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(df)
    ranges = [(s, min(s + SHARD_SIZE, n_total)) for s in range(0, n_total, SHARD_SIZE)]
    print(f"\n=== START {job_name} | tc={tc} | n={n_total} | crop={center_crop} | shards={len(ranges)} | ckpt={ckpt_path} ===", flush=True)

    diff = make_diff(ckpt_path, device)
    done_t, done_n = 0.0, 0
    for si, (s, e) in enumerate(ranges):
        sp_pq = shard_dir / f"shard_{s:05d}_{e:05d}.parquet"
        sp_npz = shard_dir / f"shard_{s:05d}_{e:05d}.npz"
        if sp_pq.exists() and sp_npz.exists():
            print(f"[{job_name}] shard {si+1}/{len(ranges)} ({s}..{e}) [SKIP exists]", flush=True)
            continue

        sub_df = df.iloc[s:e].reset_index(drop=True)
        while True:
            try:
                t0 = time.time()
                loader = DataLoader(
                    HeFOVDataset(sub_df, IMAGE_SIZE, center_crop=center_crop),
                    batch_size=bs, shuffle=False, num_workers=2, pin_memory=True,
                )
                fnames, wsis, pv_list, dv_list, rows = [], [], [], [], []
                pos = s
                with torch.inference_mode():
                    for batch in loader:
                        he = batch["he"].to(device, non_blocking=True)
                        draws = []
                        for k in range(K_SAMPLES):
                            gen = torch.Generator(device=device).manual_seed(SEED * 100000 + pos * 10 + k)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                pred = diff.sample(he, steps=STEPS, eta=ETA, generator=gen)
                            draws.append(pred.float())
                        stack = torch.stack(draws, dim=0)
                        mean_img = stack.mean(dim=0)
                        pix_std = stack.std(dim=0, unbiased=False).mean(dim=1, keepdim=True)
                        dab_stack = torch.stack([approx_dab_torch(d) for d in draws], dim=0)
                        dab_std = dab_stack.std(dim=0, unbiased=False)
                        dab_mean = dab_stack.mean(dim=0)

                        pv32 = torch.nn.functional.avg_pool2d(pix_std, kernel_size=IMAGE_SIZE // 32).squeeze(1).half().cpu().numpy()
                        dv32 = torch.nn.functional.avg_pool2d(dab_std, kernel_size=IMAGE_SIZE // 32).squeeze(1).half().cpu().numpy()
                        mean_np = mean_img.cpu().numpy()
                        for j, fn in enumerate(batch["filename"]):
                            save_jpg(mean_np[j], out_img_dir / (Path(fn).stem + ".jpg"), quality=95)
                            fnames.append(str(fn))
                            wsis.append(str(batch["wsi_id"][j]))
                            pv_list.append(pv32[j])
                            dv_list.append(dv32[j])
                            rows.append({
                                "filename": str(fn),
                                "cohort": tc,
                                "wsi_id": str(batch["wsi_id"][j]),
                                "pix_std_mean": float(pix_std[j].mean()),
                                "pix_std_p90": float(torch.quantile(pix_std[j].flatten(), 0.9)),
                                "dab_std_mean": float(dab_std[j].mean()),
                                "dab_std_p90": float(torch.quantile(dab_std[j].flatten(), 0.9)),
                                "dab_mean": float(dab_mean[j].mean()),
                                "dab_cv": float(dab_std[j].mean() / (dab_mean[j].abs().mean() + 1e-4)),
                            })
                        pos += len(batch["filename"])

                tmp_pq = sp_pq.with_suffix(".parquet.tmp")
                tmp_npz = sp_npz.with_suffix(".npz.tmp")
                pd.DataFrame(rows).to_parquet(tmp_pq, index=False)
                with tmp_npz.open("wb") as f_npz:
                    np.savez_compressed(
                        f_npz,
                        filename=np.array(fnames, dtype=object),
                        wsi_id=np.array(wsis, dtype=object),
                        pix_std_32=np.stack(pv_list, axis=0),
                        dab_std_32=np.stack(dv_list, axis=0),
                    )
                tmp_pq.replace(sp_pq)
                tmp_npz.replace(sp_npz)
                dt = time.time() - t0
                done_t += dt
                done_n += len(sub_df)
                rate = done_n / max(1e-6, done_t)
                rem = sum(ee - ss for ss, ee in ranges[si + 1:])
                print(
                    f"[{job_name}] shard {si+1}/{len(ranges)} ({s}..{e}) DONE in {dt:.1f}s "
                    f"| bs={bs} | {rate:.2f} img/s | ETA {(rem/max(1e-6, rate))/60:.1f}m",
                    flush=True,
                )
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= 4:
                    raise
                bs = max(4, bs // 2)
                print(f"  [OOM] retrying shard {s} with bs={bs} ...", flush=True)

    del diff
    torch.cuda.empty_cache()

    dfs, fns, wsis, pvs, dvs = [], [], [], [], []
    for s, e in ranges:
        dfs.append(pd.read_parquet(shard_dir / f"shard_{s:05d}_{e:05d}.parquet"))
        z = np.load(shard_dir / f"shard_{s:05d}_{e:05d}.npz", allow_pickle=True)
        fns.append(z["filename"])
        wsis.append(z["wsi_id"])
        pvs.append(z["pix_std_32"])
        dvs.append(z["dab_std_32"])
    df_out = pd.concat(dfs, ignore_index=True).drop_duplicates("filename")
    assert len(df_out) == n_total, f"{job_name}: got {len(df_out)} != {n_total}"
    return df_out, {
        "filename": np.concatenate(fns, axis=0),
        "wsi_id": np.concatenate(wsis, axis=0),
        "pix_std_32": np.concatenate(pvs, axis=0),
        "dab_std_32": np.concatenate(dvs, axis=0),
    }


def main() -> None:
    OUT_STAT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = True
    bs = 24  # Safe starting point on 16GB 4060 Ti under inference_mode + bf16; auto-halves on OOM

    df_v2 = pd.read_parquet(IDX_V2)
    df_mx = pd.read_parquet(IDX_MX)
    er = df_v2[df_v2["cohort"] == "IHC4BC-ER"].copy()
    er_f0 = er[er["oof_fold"] == 0].reset_index(drop=True)
    er_f1 = er[er["oof_fold"] == 1].reset_index(drop=True)
    assert not (set(er_f0["wsi_id"].astype(str)) & set(er_f1["wsi_id"].astype(str))), "LEAKAGE in IHC4BC-ER!"
    mist_er = df_mx[df_mx["cohort"] == "MIST-ER"].reset_index(drop=True)

    c0 = CKPT_DIR / "bbdm_IHC4BC-ER_fold0" / "best.pt"
    c1 = CKPT_DIR / "bbdm_IHC4BC-ER_fold1" / "best.pt"
    assert c0.exists() and c1.exists(), f"Missing ER BBDM checkpoints: {c0}, {c1}"

    # 1. External MIST-ER first (smallest, highest scientific priority for flagship ER->MIST-ER benchmark!)
    d_m, z_m = sample_job(
        "mist_er_zs", "MIST-ER", c0, mist_er, EXPORTS / "MIST-ER_bbdm_zs",
        center_crop=549, device=device, use_bf16=use_bf16, bs=bs,
    )
    d_m.to_parquet(OUT_STAT / "uncertainty_MIST-ER.parquet", index=False)
    np.savez_compressed(OUT_STAT / "uncertainty_MIST-ER.npz", **z_m)
    print(f"[SAVED] MIST-ER uncertainty ({len(d_m)} imgs)", flush=True)

    # 2. IHC4BC-ER strictly OOF fold0 + fold1
    d0, z0 = sample_job(
        "ihc4bc_er_f0", "IHC4BC-ER", c0, er_f0, EXPORTS / "IHC4BC-ER_bbdm",
        center_crop=None, device=device, use_bf16=use_bf16, bs=bs,
    )
    d1, z1 = sample_job(
        "ihc4bc_er_f1", "IHC4BC-ER", c1, er_f1, EXPORTS / "IHC4BC-ER_bbdm",
        center_crop=None, device=device, use_bf16=use_bf16, bs=bs,
    )
    df_er = pd.concat([d0, d1], ignore_index=True).drop_duplicates("filename")
    assert len(df_er) == len(er), f"IHC4BC-ER OOF got {len(df_er)} != {len(er)}"
    df_er.to_parquet(OUT_STAT / "uncertainty_IHC4BC-ER.parquet", index=False)
    np.savez_compressed(
        OUT_STAT / "uncertainty_IHC4BC-ER.npz",
        filename=np.concatenate([z0["filename"], z1["filename"]], axis=0),
        wsi_id=np.concatenate([z0["wsi_id"], z1["wsi_id"]], axis=0),
        pix_std_32=np.concatenate([z0["pix_std_32"], z1["pix_std_32"]], axis=0),
        dab_std_32=np.concatenate([z0["dab_std_32"], z1["dab_std_32"]], axis=0),
    )
    print(f"[SAVED] IHC4BC-ER OOF uncertainty ({len(df_er)} imgs)", flush=True)
    print("\n=== ALL LOCAL ER BBDM SAMPLING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
