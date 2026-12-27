"""Resumable downloader for External Item 1 (paired real non-DAB datasets)
and External Item 2 (2024-2025 open-source diffusion & SOTA checkpoints).
All files are stored on D: with size verification and skip-if-exists.
"""
import io, os, sys, time, struct, zlib, zipfile, shutil
import requests
import gdown
from huggingface_hub import hf_hub_download

HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0.0.0"}
WEIGHTS_ROOT = r"./data"
DATA_ROOT = r"./data"
os.makedirs(WEIGHTS_ROOT, exist_ok=True)
os.makedirs(DATA_ROOT, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def download_url(url, dst, min_bytes=1024):
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        log(f"SKIP exists ({os.path.getsize(dst)/1e6:.1f} MB): {dst}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    log(f"Downloading {url} -> {dst}")
    with requests.get(url, headers=HDR, stream=True, timeout=60) as r:
        r.raise_for_status()
        tot = int(r.headers.get("Content-Length", 0))
        done = 0
        t0 = time.time()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if tot and (done % (25 * 1024 * 1024) < 1024 * 1024):
                        log(f"  {done/1e6:.1f}/{tot/1e6:.1f} MB ({done/max(1,time.time()-t0)/1e6:.1f} MB/s)")
    os.replace(tmp, dst)
    log(f"DONE ({os.path.getsize(dst)/1e6:.1f} MB): {dst}")

def gdown_file(fid, dst, min_bytes=100):
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        log(f"SKIP exists ({os.path.getsize(dst)/1e6:.2f} MB): {dst}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    log(f"gdown id={fid} -> {dst}")
    out = gdown.download(id=fid, output=dst, quiet=False)
    if not out or not os.path.exists(dst) or os.path.getsize(dst) < min_bytes:
        raise RuntimeError(f"gdown failed for {fid} -> {dst}")
    log(f"DONE ({os.path.getsize(dst)/1e6:.2f} MB): {dst}")

# ------------------------------------------------------------------
# 1. PyramidPix2Pix (CVPRW 2022 Official BCI Checkpoint, 75 MB)
# ------------------------------------------------------------------
def fetch_pyramidpix2pix():
    zpath = os.path.join(WEIGHTS_ROOT, "PyramidPix2Pix", "trained_on_BCI.zip")
    download_url("https://github.com/bupt-ai-cz/BCI/releases/download/v1.0/trained_on_BCI.zip", zpath, min_bytes=10_000_000)
    out_dir = os.path.join(WEIGHTS_ROOT, "PyramidPix2Pix", "extracted")
    if not os.path.exists(out_dir):
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        log(f"Extracted PyramidPix2Pix -> {out_dir}")

# ------------------------------------------------------------------
# 2. PSPStain (MICCAI 2024 Official Checkpoint, 56 MB)
# ------------------------------------------------------------------
def fetch_pspstain():
    zpath = os.path.join(WEIGHTS_ROOT, "PSPStain", "PSPStain.zip")
    gdown_file("1BCqE_I5ZhLOrESryl2zAd39jU9fc6RvH", zpath, min_bytes=10_000_000)
    out_dir = os.path.join(WEIGHTS_ROOT, "PSPStain", "extracted")
    if not os.path.exists(out_dir):
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        log(f"Extracted PSPStain -> {out_dir}")

# ------------------------------------------------------------------
# 3. StainPromptInversion (AAAI 2025 Diffusion + UMDST, ~1.02 GB)
# ------------------------------------------------------------------
def fetch_spi():
    base = os.path.join(WEIGHTS_ROOT, "StainPromptInversion")
    gdown_file("1YUj4Vr-dZ1nqSXJrO2MjjtVMkOuO5Tjn", os.path.join(base, "model1000000.pt"), min_bytes=100_000_000)
    gdown_file("1K5N354F5zNPIlCco-2eyRl7MnEeX_hVg", os.path.join(base, "ANHIR_params_latest.pt"), min_bytes=100_000_000)

# ------------------------------------------------------------------
# 4. MedOtter/DeepLIIF (Paired Brightfield IHC <-> Blue Hem / Green Lap2 / DAPI / Marker, ~399 MB)
# ------------------------------------------------------------------
def fetch_deepliif():
    base = os.path.join(DATA_ROOT, "deepliif")
    os.makedirs(base, exist_ok=True)
    files = [
        "data/validation-00000-of-00001.parquet",
        "data/bc_validation-00000-of-00001.parquet",
        "data/test-00000-of-00005.parquet",
    ]
    for fn in files:
        dst = os.path.join(base, os.path.basename(fn))
        if os.path.exists(dst) and os.path.getsize(dst) > 50_000_000:
            log(f"SKIP DeepLIIF exists: {dst}")
            continue
        log(f"HF download MedOtter/DeepLIIF {fn}...")
        local = hf_hub_download(repo_id="MedOtter/DeepLIIF", filename=fn, repo_type="dataset", local_dir=base)
        log(f"DONE DeepLIIF: {local}")

# ------------------------------------------------------------------
# 5. Zenodo 16751426 HE+GIEMSA ONLY via HTTP Range (~914 MB, 962 pairs / 16 WSIs!)
# ------------------------------------------------------------------
def fetch_zenodo_giemsa():
    out_root = os.path.join(DATA_ROOT, "zenodo_giemsa")
    os.makedirs(out_root, exist_ok=True)
    done_marker = os.path.join(out_root, "_DONE_HE_GIEMSA.txt")
    if os.path.exists(done_marker):
        log(f"SKIP Zenodo HE+GIEMSA already done: {out_root}")
        return
    log("Fetching Zenodo 16751426 central directory for HE+GIEMSA selective extraction...")
    meta = requests.get("https://zenodo.org/api/records/16751426", headers={"User-Agent": "curl/8.4.0"}, timeout=20).json()
    f0 = meta["files"][0]
    dl_url = f0["links"]["self"]
    cd_off = 4844234505
    cd_size = 566583
    cd = requests.get(dl_url, headers={"User-Agent": "curl/8.4.0", "Range": f"bytes={cd_off}-{cd_off+cd_size-1}"}, timeout=30).content
    pos = 0
    entries = []
    while pos + 46 <= len(cd) and cd[pos:pos+4] == b"PK\x01\x02":
        cm = struct.unpack("<H", cd[pos+10:pos+12])[0]
        comp_sz, uncomp_sz = struct.unpack("<II", cd[pos+20:pos+28])
        fn_l, ex_l, cm_l = struct.unpack("<HHH", cd[pos+28:pos+34])
        loc_off = struct.unpack("<I", cd[pos+42:pos+46])[0]
        extra = cd[pos+46+fn_l:pos+46+fn_l+ex_l]
        if loc_off == 0xFFFFFFFF or comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, esz = struct.unpack("<HH", extra[ep:ep+4])
                if eid == 1:
                    vals = extra[ep+4:ep+4+esz]
                    vp = 0
                    if uncomp_sz == 0xFFFFFFFF:
                        uncomp_sz = struct.unpack("<Q", vals[vp:vp+8])[0]; vp += 8
                    if comp_sz == 0xFFFFFFFF:
                        comp_sz = struct.unpack("<Q", vals[vp:vp+8])[0]; vp += 8
                    if loc_off == 0xFFFFFFFF:
                        loc_off = struct.unpack("<Q", vals[vp:vp+8])[0]; vp += 8
                    break
                ep += 4 + esz
        fname = cd[pos+46:pos+46+fn_l].decode("utf-8", errors="replace")
        if fname.startswith("multi_virtual_staining_dataset/HE+GIEMSA/") and fname.endswith(".png"):
            entries.append((loc_off, comp_sz, uncomp_sz, cm, fname))
        pos += 46 + fn_l + ex_l + cm_l
    entries.sort(key=lambda x: x[0])
    log(f"Found {len(entries)} HE+GIEMSA paired PNGs (total {sum(e[1] for e in entries)/1e6:.1f} MB). Streaming contiguous chunks...")
    # Batch contiguous entries into ~16 MB HTTP range requests for super fast, reliable download!
    sess = requests.Session()
    sess.headers.update({"User-Agent": "curl/8.4.0"})
    batches = []
    cur = []
    cur_start = None
    cur_end = None
    for e in entries:
        loc_off, comp_sz, uncomp_sz, cm, fname = e
        est_end = loc_off + 30 + len(fname.encode("utf-8")) + 64 + comp_sz
        rel = fname.replace("multi_virtual_staining_dataset/HE+GIEMSA/", "")
        dst = os.path.join(out_root, rel)
        if os.path.exists(dst) and os.path.getsize(dst) == uncomp_sz:
            continue
        if cur and (loc_off - cur_end > 2_000_000 or (est_end - cur_start) > 16_000_000):
            batches.append((cur_start, cur_end, cur))
            cur = []
            cur_start = None
        if not cur:
            cur_start = loc_off
        cur_end = max(cur_end or 0, est_end)
        cur.append(e)
    if cur:
        batches.append((cur_start, cur_end, cur))
    log(f"Need {len(batches)} HTTP Range batches ({sum(len(b[2]) for b in batches)} remaining PNGs)...")
    extracted = 0
    for bi, (b_start, b_end, b_entries) in enumerate(batches):
        for attempt in range(4):
            try:
                r = sess.get(dl_url, headers={"Range": f"bytes={b_start}-{b_end}"}, timeout=90)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                buf = r.content
                break
            except Exception as ex:
                log(f"  Batch {bi} retry {attempt+1}: {ex}")
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed batch {bi}")
        for loc_off, comp_sz, uncomp_sz, cm, fname in b_entries:
            off = loc_off - b_start
            assert buf[off:off+4] == b"PK\x03\x04", f"Bad local header for {fname}"
            l_fn, l_ex = struct.unpack("<HH", buf[off+26:off+30])
            dstart = off + 30 + l_fn + l_ex
            raw = buf[dstart:dstart+comp_sz]
            data = zlib.decompress(raw, -15) if cm == 8 else raw
            rel = fname.replace("multi_virtual_staining_dataset/HE+GIEMSA/", "")
            dst = os.path.join(out_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as wf:
                wf.write(data)
            extracted += 1
        if (bi + 1) % 10 == 0 or bi == len(batches) - 1:
            log(f"  Zenodo HE+GIEMSA progress: batch {bi+1}/{len(batches)}, extracted={extracted}")
    with open(done_marker, "w") as f:
        f.write(f"ok {len(entries)}\n")
    log(f"DONE Zenodo HE+GIEMSA ({len(entries)} paired tiles) -> {out_root}")

# ------------------------------------------------------------------
# 6. HistDiST BCI_HER2 (2025 Latent Diffusion Model SOTA, ~3.60 GB)
# ------------------------------------------------------------------
def fetch_histdist_bci():
    base = os.path.join(WEIGHTS_ROOT, "HistDiST_BCI_HER2")
    files = [
        ("1TsAjW6KpE_Yx9Gl3smXSFCkYrBsH3nG6", "model_index.json", 50),
        ("109EZ6ailAWdHx6rNCwZ5U-GoQ_9SbCj4", "feature_extractor/preprocessor_config.json", 50),
        ("1NKVtwcSQSmkTY-4f83xlOd-HhYfJ23kC", "scheduler/scheduler_config.json", 50),
        ("1NwHQT1mdS5O5uH6IomlM2ItVospSdJ4z", "text_encoder/config.json", 50),
        ("1igz00u9L9dg7FZQKl4bqVYj-owunRTcP", "tokenizer/merges.txt", 1000),
        ("1xyd0PFvBxemJ7kGTPyNX0da5z5VuHvC6", "tokenizer/special_tokens_map.json", 20),
        ("1TSqAJNrs85HIuMebNDhOHHvlxbthvkKa", "tokenizer/tokenizer_config.json", 20),
        ("1vxeIEy-A2VI0mE6tRFwcExl8WlUELmXU", "tokenizer/vocab.json", 1000),
        ("1Hrn_1D4z1cEuiIYVlt5mKy_m47sxhLFY", "unet/config.json", 50),
        ("1U3uKyKC2LldkWO5_jTs7RT8vtbznVEhY", "vae/config.json", 50),
        ("1jQPy7YRM3i9D0NPux45sx1iad7_JqIvE", "vae/diffusion_pytorch_model.safetensors", 100_000_000),
        ("1ksx4eVTydgI7UAgwpu4vCwOQD0haPXRR", "text_encoder/model.safetensors", 100_000_000),
        ("1-q9wDUJsEA_XHG2GmkoxnCfGHPQaV3Oz", "unet/diffusion_pytorch_model.safetensors", 1_000_000_000),
    ]
    for fid, rel, min_b in files:
        gdown_file(fid, os.path.join(base, rel), min_bytes=min_b)
    log(f"DONE HistDiST BCI_HER2 -> {base}")

def fetch_repos():
    repo_root = r"./data"
    os.makedirs(repo_root, exist_ok=True)
    repos = [
        ("HistDiST", "https://github.com/ErikGro/HistDiST/archive/refs/heads/main.zip"),
        ("StainPromptInversion", "https://github.com/DianaNerualNetwork/StainPromptInversion/archive/refs/heads/main.zip"),
        ("PSPStain", "https://github.com/ccitachi/PSPStain/archive/refs/heads/main.zip"),
        ("BCI", "https://github.com/bupt-ai-cz/BCI/archive/refs/heads/main.zip"),
    ]
    for name, url in repos:
        dst_dir = os.path.join(repo_root, name)
        if os.path.exists(dst_dir) and len(os.listdir(dst_dir)) > 2:
            log(f"SKIP repo exists: {dst_dir}")
            continue
        zpath = os.path.join(repo_root, f"{name}.zip")
        download_url(url, zpath, min_bytes=1000)
        with zipfile.ZipFile(zpath) as zf:
            top = zf.namelist()[0].split("/")[0]
            zf.extractall(repo_root)
        src = os.path.join(repo_root, top)
        if os.path.exists(dst_dir):
            shutil.rmtree(dst_dir)
        os.rename(src, dst_dir)
        os.remove(zpath)
        log(f"Extracted repo {name} -> {dst_dir}")

if __name__ == "__main__":
    steps = sys.argv[1:] if len(sys.argv) > 1 else ["repos", "p2p", "psp", "spi", "deepliif", "giemsa", "histdist"]
    dispatch = {
        "repos": fetch_repos,
        "p2p": fetch_pyramidpix2pix,
        "psp": fetch_pspstain,
        "spi": fetch_spi,
        "deepliif": fetch_deepliif,
        "giemsa": fetch_zenodo_giemsa,
        "histdist": fetch_histdist_bci,
    }
    for s in steps:
        log(f"=== STEP: {s} ===")
        dispatch[s]()
    log("ALL REQUESTED DOWNLOADS COMPLETE!")
