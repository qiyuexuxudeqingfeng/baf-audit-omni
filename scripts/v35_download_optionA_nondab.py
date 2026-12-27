"""Download compact Option A Real Non-DAB Special-Stain Benchmarks (~520 MB total, 0 browser tabs).

  1. Zenodo 20793512 (`preview_dataset.zip`, 45.2 MB):
       5 tertiary hospitals x 3 stains (H&E, PAS Magenta, PASM/Jones Silver Black), 300 512x512 patches.
       Used STRICTLY for zero-training evaluation (CC BY-NC 4.0).
  2. OSF byf27 (Zingman et al., MIDL 2023, ~475 MB total):
       Real liver H&E & Masson's Trichrome (Blue Collagen + Red Cytoplasm) test tiles +
       official pretrained CUT / CycleGAN H&E->Masson generators & CUT Masson->H&E reverse model!
"""
from __future__ import annotations

import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(r"./data")
ROOT.mkdir(parents=True, exist_ok=True)

FILES = [
    ("osf_masson_test_he.zip", "https://osf.io/download/zgp38/"),
    ("osf_masson_test_masson.zip", "https://osf.io/download/be3gw/"),
    ("cut_he2mt.pth", "https://osf.io/download/k8ymz/"),
    ("cyclegan_he2mt.pth", "https://osf.io/download/3dcmq/"),
    ("cut_mt2he.pth", "https://osf.io/download/64518983d805c50c36552688/"),
    ("zenodo_renal_3stain_preview.zip", "https://zenodo.org/records/20793512/files/preview_dataset.zip?download=1"),
]


def download_file(name: str, url: str) -> Path | None:
    out = ROOT / name
    if out.exists() and out.stat().st_size > 100_000:
        print(f"[SKIP] {name} already exists ({out.stat().st_size/1e6:.2f} MB)", flush=True)
        return out
    tmp = ROOT / (name + ".part")
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0.1", "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as f:
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
        tmp.replace(out)
        print(f"[OK] {name}: {total/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
        return out
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", flush=True)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return None


def main() -> None:
    tot_bytes = 0
    for name, url in FILES:
        p = download_file(name, url)
        if p is None:
            continue
        tot_bytes += p.stat().st_size
        if name.endswith(".zip"):
            dest = ROOT / name.replace(".zip", "")
            if not dest.exists():
                dest.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(dest)
                n_img = sum(1 for _ in dest.rglob("*.png")) + sum(1 for _ in dest.rglob("*.jpg")) + sum(1 for _ in dest.rglob("*.tif*"))
                print(f"  [UNZIP] {dest.name}: {n_img} image files", flush=True)
    print(f"\nALL OPTION A DOWNLOADS COMPLETE! Total={tot_bytes/1e6:.1f} MB -> {ROOT}", flush=True)


if __name__ == "__main__":
    main()
