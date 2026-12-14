"""Build training / validation / test sets as .npz files.

Real data (server):
    python -B prepare_data.py --raw-root data/raw --out data/prepared
    raw-root must contain MNIST/raw, FashionMNIST/raw and EMNIST/raw (IDX files, .gz allowed).
    --download-emnist downloads NIST's EMNIST gzip.zip (562 MB, md5 checked) into raw-root/EMNIST and extracts
    only the four emnist-letters-* files (kept as .gz) into raw-root/EMNIST/raw.
    --no-emnist builds everything without EMNIST letters (inter-class set then uses Fashion-MNIST only).

Smoke test (no data files needed):
    python -B prepare_data.py --synthetic --out data/smoke --small
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from config import DEFAULTS
import data as D

EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_MD5 = "58c8d27c78d21e728a6bc7b3cc06412e"          # same checksum torchvision uses


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download_emnist_letters(raw_root: Path) -> None:
    """Download gzip.zip once, check md5, extract only the emnist-letters-* .gz files (by base name)."""
    dest = raw_root / "EMNIST" / "raw"
    wanted = [f"emnist-letters-{s}-{k}-idx{d}-ubyte.gz" for s in ("train", "test") for k, d in (("images", 3), ("labels", 1))]
    if all((dest / w).exists() for w in wanted):
        print("EMNIST letters already present", flush=True)
        return
    zip_path = raw_root / "EMNIST" / "gzip.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        part = zip_path.with_name("gzip.zip.part")
        last = [0]

        def hook(blocks, block_size, total):
            done = blocks * block_size
            if done - last[0] >= 50 << 20 or done >= total > 0:
                last[0] = done
                print(f"  {min(done, total) / 2**20:.0f} / {total / 2**20:.0f} MB", flush=True)
        print(f"Downloading {EMNIST_URL}", flush=True)
        try:
            urllib.request.urlretrieve(EMNIST_URL, part, reporthook=hook)
        except OSError as e:                                    # includes HTTPError (NIST may refuse scripts)
            part.unlink(missing_ok=True)
            raise SystemExit(f"EMNIST download failed: {e}\n"
                             f"Download {EMNIST_URL} in a browser and save it as {zip_path.resolve()}, then re-run "
                             f"(the md5 is checked and only the letters files are extracted).")
        part.replace(zip_path)
    digest = md5sum(zip_path)
    if digest != EMNIST_MD5:
        raise SystemExit(f"{zip_path}: md5 {digest} != {EMNIST_MD5}; delete it and retry")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = {Path(n).name: n for n in z.namelist()}
        for w in wanted:
            if w not in members:
                raise SystemExit(f"{w} not found in {zip_path}")
            (dest / w).write_bytes(z.read(members[w]))
    print(f"EMNIST letters extracted to {dest}", flush=True)


SIZE_RATIO_BANDS = {"r0.2-0.5": (0.2, 0.5), "r0.5-1.0": (0.5, 1.0), "r1.0-2.0": (1.0, 2.0)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--synthetic", action="store_true", help="fake data for smoke tests")
    p.add_argument("--small", action="store_true", help="small counts for quick tests")
    p.add_argument("--no-emnist", action="store_true")
    p.add_argument("--download-emnist", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-n", type=int, default=6000)
    p.add_argument("--train-interf-size", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                   help="size range in px of the training interference (paper: 10 28); validation keeps 10 28, test sets have their own sizes")
    p.add_argument("--train-only", action="store_true", help="write train_val.npz only, no test sets")
    p.add_argument("--skip-variants", action="store_true", help="only intra / inter / dynamic / interference-only")
    a = p.parse_args(argv)
    if a.train_interf_size and not 2 <= a.train_interf_size[0] <= a.train_interf_size[1] <= D.CANVAS:
        raise SystemExit(f"--train-interf-size must satisfy 2 <= LO <= HI <= {D.CANVAS}")
    t0 = time.time()
    thr = DEFAULTS["binarize_threshold"]

    if a.download_emnist and not a.synthetic:
        download_emnist_letters(a.raw_root)

    if a.synthetic:
        train_pools = D.synthetic_pools("train", seed=a.seed)
        test_pools = D.synthetic_pools("test", seed=a.seed + 1)
    else:
        train_pools = D.real_pools(a.raw_root, "train", include_emnist=not a.no_emnist)
        test_pools = D.real_pools(a.raw_root, "test", include_emnist=not a.no_emnist)

    counts = None
    test_n = a.test_n
    if a.small or a.synthetic:
        counts = dict(target_pool=2400, interf_pool=2400, train_t=400, train_i=400, val_t=100, val_i=100)
        test_n = min(test_n, 120)

    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "synthetic": a.synthetic,
                "seed": a.seed, "train_interf_size": a.train_interf_size or [10, 28], "binarize_threshold": thr, "counts": counts or "paper",
                "interference_sources": {k: int(len(v)) for k, v in train_pools.interference.items()},
                "test_sources": {k: int(len(v)) for k, v in test_pools.interference.items()},
                "targets_train_pool": int(len(train_pools.targets)), "targets_test_pool": int(len(test_pools.targets)),
                "files": {}}

    tv = D.build_train_val(train_pools, DEFAULTS, seed=a.seed, counts=counts, train_interf_size=a.train_interf_size)
    D.save_npz(a.out / "train_val.npz", tv)
    manifest["files"]["train_val.npz"] = {
        "train": int(len(tv["train_y"])), "val": int(len(tv["val_y"])),
        "interference_sources_usable": int(tv["interference_pool_usable"]),
        "train_label_counts": np.bincount(tv["train_y"], minlength=7).tolist(),
        "val_label_counts": np.bincount(tv["val_y"], minlength=7).tolist()}
    print(f"train_val.npz: train {len(tv['train_y'])}, val {len(tv['val_y'])}  ({time.time() - t0:.0f} s)", flush=True)

    jobs = []
    for i, kind in enumerate(("intra", "inter", "dynamic")):
        jobs.append((f"test_{kind}.npz", dict(kind=kind, seed=a.seed + 100 + i)))
    jobs.append(("test_interference_only.npz", dict(kind="dynamic", interference_only=True, seed=a.seed + 110)))
    if not a.skip_variants:
        jobs.append(("test_target_only.npz", dict(kind="dynamic", n_interferers=0, seed=a.seed + 120)))
        for k in (2, 3):
            jobs.append((f"test_dynamic_k{k}.npz", dict(kind="dynamic", n_interferers=k, seed=a.seed + 130 + k)))
        for j, (name, (lo, hi)) in enumerate(SIZE_RATIO_BANDS.items()):
            size = (max(2, round(lo * D.DIGIT)), min(D.CANVAS, round(hi * D.DIGIT)))
            jobs.append((f"test_dynamic_{name}.npz", dict(kind="dynamic", size_range=size, seed=a.seed + 140 + j)))

    for fname, kw in ([] if a.train_only else jobs):
        ts = D.build_test_set(test_pools, n=test_n, threshold=thr, **kw)
        D.save_npz(a.out / fname, ts)
        info = {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
        if "max_overlap_seen" in ts:
            info["fraction_with_overlap"] = float((ts["max_overlap_seen"] > 0).mean())
        manifest["files"][fname] = info
        print(f"{fname}: {len(ts['y'])} samples  ({time.time() - t0:.0f} s)", flush=True)

    with open(a.out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
