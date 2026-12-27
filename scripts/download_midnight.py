"""Resilient downloader for kaiko-ai/midnight (disables hf-xet, auto-retries).

Usage:
  HF_HUB_DISABLE_XET=1 .venv/Scripts/python.exe v2_新评价模型/scripts/download_midnight.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

DEST = Path(r"./data")
REPO = "kaiko-ai/midnight"
DEST.mkdir(parents=True, exist_ok=True)


def main() -> None:
    api = HfApi()
    files = api.list_repo_files(REPO)
    print(f"Repo {REPO} files: {files}", flush=True)
    # Grab small metadata files first
    for fn in files:
        if fn.endswith(".safetensors") or fn.endswith(".bin"):
            continue
        p = DEST / fn
        if p.exists() and p.stat().st_size > 0:
            continue
        try:
            hf_hub_download(repo_id=REPO, filename=fn, local_dir=str(DEST))
            print(f"Downloaded {fn}", flush=True)
        except Exception as e:
            print(f"WARN {fn}: {e}", flush=True)

    # Download model.safetensors with resumable retries via curl.exe -C - first (rock solid against SSL EOF)
    target = DEST / "model.safetensors"
    if target.exists() and target.stat().st_size > 4_000_000_000:
        print(f"Already complete: {target} ({target.stat().st_size/1e9:.2f} GB)", flush=True)
        return

    # If a partial .incomplete exists from HF hub, seed target from it to preserve downloaded 580 MB!
    inc_dir = DEST / ".cache" / "huggingface" / "download"
    if not target.exists() and inc_dir.exists():
        incs = sorted(inc_dir.glob("*.incomplete"), key=lambda p: p.stat().st_size, reverse=True)
        if incs and incs[0].stat().st_size > 10_000_000:
            print(f"Reusing existing partial download ({incs[0].stat().st_size/1e6:.1f} MB): {incs[0].name}", flush=True)
            incs[0].rename(target)

    urls = [
        f"https://hf-mirror.com/{REPO}/resolve/main/model.safetensors",
        f"https://huggingface.co/{REPO}/resolve/main/model.safetensors",
    ]
    for attempt in range(1, 31):
        url = urls[(attempt - 1) % len(urls)]
        sz_before = target.stat().st_size if target.exists() else 0
        print(f"[attempt {attempt}] curl resume from {sz_before/1e6:.1f} MB via {url} ...", flush=True)
        cmd = [
            "curl.exe", "-L", "-C", "-", "--retry", "5", "--retry-delay", "5",
            "--connect-timeout", "30", "--speed-time", "60", "--speed-limit", "20000",
            "-o", str(target), url,
        ]
        res = subprocess.run(cmd)
        sz_after = target.stat().st_size if target.exists() else 0
        print(f"[attempt {attempt}] exit={res.returncode} size={sz_after/1e6:.1f} MB", flush=True)
        if res.returncode == 0 and sz_after == 4_546_005_432:
            import hashlib
            h = hashlib.sha256()
            with target.open("rb") as f:
                for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                    h.update(chunk)
            sha = h.hexdigest()
            expect = "52c14f20386ca17c2af8a7bf32c31c352668a8fbf6aefc88d86be6eaa0c72ca1"
            print(f"SHA256={sha} (match={sha == expect})", flush=True)
            if sha == expect:
                print("SUCCESS: model.safetensors verified exact SHA256!", flush=True)
                return
            sys.exit(f"SHA256 MISMATCH: got {sha}")
        if sz_after == sz_before:
            time.sleep(min(30, 3 * attempt))
        else:
            time.sleep(2)
    sys.exit("FAILED after 30 resume attempts.")


if __name__ == "__main__":
    main()
