"""Datasets for the AI D2NN reproduction (paper Supplementary Note 2).

Training / validation (paper protocol):
  targets       MNIST train digits 0-5 (36,000), binarised, 28 x 28 centred in a 56 x 56 zero canvas, label 0-5
  interference  MNIST 6-9 + Fashion-MNIST + EMNIST letters (pool of 128,000), binarised, resized to a random
                10..28 px square, placed at a random position in the 56 x 56 canvas, label 6
  each pool split 5:1 into train / val; final train = 20,000 targets + 20,000 interference, val = 5,000 + 5,000.
  Targets and interference are separate images (the network never sees composites during training).

Test sets (composites, built from the official test splits): target centred + k interferers placed at random,
pixel overlap with already placed objects kept below max_overlap (rejection sampling).

Canvases are stored as uint8 0/1 arrays (N, 56, 56) in compressed .npz files.
Sources are read from raw IDX files, so no download happens here (see prepare_data.py).
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from config import INTERFERENCE_LABEL

CANVAS = 56
DIGIT = 28
MIN_PIXELS = 10          # interference sources with fewer on-pixels (after binarising) are not used

# ----------------------------------------------------------------------------------------------- IDX sources
RAW_FILES = {
    # name: (folder, {split: (images, labels)}, transpose)
    "mnist": ("MNIST/raw", {"train": ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
                            "test": ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}, False),
    "fashion": ("FashionMNIST/raw", {"train": ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
                                     "test": ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}, False),
    # EMNIST raw images are stored transposed relative to MNIST; transpose them back.
    "emnist_letters": ("EMNIST/raw", {"train": ("emnist-letters-train-images-idx3-ubyte",
                                                "emnist-letters-train-labels-idx1-ubyte"),
                                      "test": ("emnist-letters-test-images-idx3-ubyte",
                                               "emnist-letters-test-labels-idx1-ubyte")}, True),
}


def read_idx(path: Path) -> np.ndarray:
    """Read an IDX file (optionally .gz)."""
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rb") as f:
                data = f.read()
            break
    else:
        raise FileNotFoundError(f"{path} (or .gz) not found")
    magic, = struct.unpack(">I", data[:4])
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_source(name: str, split: str, raw_root: Path) -> tuple[np.ndarray, np.ndarray]:
    folder, files, transpose = RAW_FILES[name]
    img_file, lab_file = files[split]
    images = read_idx(Path(raw_root) / folder / img_file)
    labels = read_idx(Path(raw_root) / folder / lab_file).astype(np.int64)
    if transpose:
        images = np.ascontiguousarray(images.transpose(0, 2, 1))
    return images, labels


# ------------------------------------------------------------------------------------------ image helpers
def binarize(images: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (images >= round(threshold * 255)).astype(np.uint8)


def resize_binary(img01: np.ndarray, size: int) -> np.ndarray:
    """Resize a 0/1 image to size x size (area / bilinear interpolation, re-binarised at 0.5).

    Shrinking can erase thin strokes entirely; in that case every pixel the strokes touch is kept instead.
    """
    t = torch.from_numpy(img01.astype(np.float32))[None, None]
    mode = "area" if size < img01.shape[0] else "bilinear"
    kwargs = {} if mode == "area" else {"align_corners": False}
    out = F.interpolate(t, size=(size, size), mode=mode, **kwargs)[0, 0].numpy()
    res = (out >= 0.5).astype(np.uint8)
    if not res.any() and img01.any():
        res = (out > 0).astype(np.uint8)
    return res


def centred_canvas(img01: np.ndarray) -> np.ndarray:
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    o = (CANVAS - img01.shape[0]) // 2
    canvas[o:o + img01.shape[0], o:o + img01.shape[1]] = img01
    return canvas


def place(canvas: np.ndarray, obj: np.ndarray, top: int, left: int) -> None:
    h, w = obj.shape
    canvas[top:top + h, left:left + w] |= obj


def random_interference_canvas(img01: np.ndarray, rng: np.random.Generator, size_range=(10, 28)) -> tuple:
    """Paper preprocessing for one interference sample: random resize, random position."""
    s = int(rng.integers(size_range[0], size_range[1] + 1))
    obj = resize_binary(img01, s)
    top, left = (int(rng.integers(0, CANVAS - s + 1)) for _ in range(2))
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    place(canvas, obj, top, left)
    return canvas, (s, top, left)


# ---------------------------------------------------------------------------------------- source pools
class Pools:
    """Image pools for one split ('train' or 'test'): targets (digits 0-5) and interference sources."""

    def __init__(self, targets: np.ndarray, target_labels: np.ndarray, interference: dict[str, np.ndarray]):
        self.targets = targets
        self.target_labels = target_labels
        self.interference = interference          # source name -> uint8 images (N, 28, 28)

    def union(self, names, threshold: float = 0.5, min_pixels: int = MIN_PIXELS):
        """Concatenate interference sources; returns images and source ids.

        Images with fewer than min_pixels on-pixels after binarising (very faint Fashion-MNIST items, blank
        scans) are dropped: they would give blank interference canvases.
        """
        imgs = [self.interference[n] for n in names]
        ids = np.concatenate([np.full(len(a), i) for i, a in enumerate(imgs)])
        imgs = np.concatenate(imgs)
        keep = binarize(imgs, threshold).sum((1, 2)) >= min_pixels
        return imgs[keep], ids[keep]


def real_pools(raw_root: Path, split: str, include_emnist: bool = True) -> Pools:
    mnist, mlab = load_source("mnist", split, raw_root)
    fashion, _ = load_source("fashion", split, raw_root)
    t = mlab <= 5
    interference = {"mnist69": mnist[~t], "fashion": fashion}
    if include_emnist:
        interference["emnist"] = load_source("emnist_letters", split, raw_root)[0]
    return Pools(mnist[t], mlab[t], interference)


def synthetic_pools(split: str, seed: int = 0, n_target: int = 3000, n_interf: int = 3000) -> Pools:
    """Fake data for smoke tests: six stroke templates (targets) and random blobs (interference)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:DIGIT, :DIGIT]

    def strokes(r, count):
        img = np.zeros((DIGIT, DIGIT), np.float32)
        for _ in range(count):
            x0, y0, x1, y1 = r.uniform(5, 23, 4)
            t = np.linspace(0, 1, 40)
            for xi, yi in zip(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t):
                img += np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / 2.0)
        return np.clip(img * 255, 0, 255).astype(np.uint8)

    template_rng = np.random.default_rng(1234)                 # same templates for train and test
    templates = [strokes(template_rng, 3) for _ in range(6)]
    labels = rng.integers(0, 6, n_target)
    targets = np.stack([np.roll(templates[k], tuple(rng.integers(-2, 3, 2)), (0, 1)) for k in labels])
    blobs = []
    for _ in range(n_interf):
        img = np.zeros((DIGIT, DIGIT), np.uint8)
        for _ in range(rng.integers(1, 4)):
            cy, cx, ry, rx = rng.uniform(6, 22), rng.uniform(6, 22), rng.uniform(2, 8), rng.uniform(2, 8)
            img[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1] = 255
        blobs.append(img)
    blobs = np.stack(blobs)
    k = n_interf // 3
    return Pools(targets, labels.astype(np.int64),
                 {"mnist69": blobs[:k], "fashion": blobs[k:2 * k], "emnist": blobs[2 * k:]})


# ------------------------------------------------------------------------------- training / validation sets
def build_train_val(pools: Pools, cfg: dict, seed: int = 42, counts=None, train_interf_size=None) -> dict:
    """Paper protocol. counts = dict(target_pool, interf_pool, train_t, train_i, val_t, val_i).

    train_interf_size = (lo, hi) resizes the TRAINING interference to lo..hi px instead of the paper's 10..28.
    Targets, interference source images, sample order and the whole validation set stay the same as without it.
    """
    c = dict(target_pool=36000, interf_pool=128000, train_t=20000, train_i=20000, val_t=5000, val_i=5000)
    c.update(counts or {})
    rng = np.random.default_rng(seed)
    thr = cfg["binarize_threshold"]

    def split_pool(n_available, pool_size, n_train, n_val):
        pool = rng.choice(n_available, size=min(pool_size, n_available), replace=False)
        cut = len(pool) * 5 // 6                                   # 5:1 split
        train_part, val_part = pool[:cut], pool[cut:]
        if n_train > len(train_part) or n_val > len(val_part):
            raise ValueError("pool too small for the requested counts")
        return (rng.choice(train_part, n_train, replace=False), rng.choice(val_part, n_val, replace=False))

    t_train, t_val = split_pool(len(pools.targets), c["target_pool"], c["train_t"], c["val_t"])
    names = list(pools.interference)
    interf_imgs, interf_src = pools.union(names, thr)
    i_train, i_val = split_pool(len(interf_imgs), c["interf_pool"], c["train_i"], c["val_i"])

    def make(t_idx, i_idx, size=None):
        size_rng = np.random.default_rng(seed + 1)
        tx = np.stack([centred_canvas(binarize(pools.targets[j], thr)) for j in t_idx])
        ty = pools.target_labels[t_idx]
        ix, meta = [], []
        for j in i_idx:
            img = binarize(interf_imgs[j], thr)
            canvas, m = random_interference_canvas(img, rng)       # always drawn: keeps the order independent of size
            if size:
                canvas, m = random_interference_canvas(img, size_rng, size)
            ix.append(canvas); meta.append((int(interf_src[j]),) + m)
        x = np.concatenate([tx, np.stack(ix)])
        y = np.concatenate([ty, np.full(len(i_idx), INTERFERENCE_LABEL)])
        order = rng.permutation(len(x))                            # shuffled, as in the paper
        return x[order], y[order]

    train_x, train_y = make(t_train, i_train, train_interf_size)
    val_x, val_y = make(t_val, i_val)
    return {"train_x": train_x, "train_y": train_y, "val_x": val_x, "val_y": val_y,
            "interference_sources": np.array(names), "interference_pool_usable": np.array(len(interf_imgs))}


# ------------------------------------------------------------------------------------------- test sets
TEST_KINDS = {
    "intra": ["mnist69"],
    "inter": ["fashion", "emnist"],
    "dynamic": ["mnist69", "fashion", "emnist"],
}


def composite(target01: np.ndarray, interferers: list[np.ndarray], rng, size_range, max_overlap, tries=200):
    """Target centred; each interferer resized and placed with limited pixel overlap."""
    canvas = centred_canvas(target01)
    meta = []
    for obj01 in interferers:
        s = int(rng.integers(size_range[0], size_range[1] + 1))
        s = max(2, min(s, CANVAS))
        obj = resize_binary(obj01, s)
        n_obj = max(int(obj.sum()), 1)
        best = None
        for _ in range(tries):
            top, left = (int(rng.integers(0, CANVAS - s + 1)) for _ in range(2))
            overlap = int((canvas[top:top + s, left:left + s] & obj).sum()) / n_obj
            if best is None or overlap < best[0]:
                best = (overlap, top, left)
            if overlap <= max_overlap:
                break
        overlap, top, left = best
        place(canvas, obj, top, left)
        meta.append((s, top, left, overlap))
    return canvas, meta


def build_test_set(pools: Pools, kind: str, n: int = 6000, n_interferers: int = 1, size_range=(10, 28),
                   max_overlap: float = 0.0, threshold: float = 0.5, seed: int = 0,
                   interference_only: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    names = [s for s in TEST_KINDS[kind] if s in pools.interference]
    if not names:
        raise ValueError(f"no interference source available for {kind}")
    imgs, src = pools.union(names, threshold)
    if interference_only:
        x, meta = [], []
        for j in rng.choice(len(imgs), n, replace=len(imgs) < n):
            canvas, m = random_interference_canvas(binarize(imgs[j], threshold), rng, size_range)
            x.append(canvas); meta.append(m)
        return {"x": np.stack(x), "y": np.full(n, INTERFERENCE_LABEL), "kind": kind, "interference_only": True}
    t_idx = rng.choice(len(pools.targets), n, replace=len(pools.targets) < n)
    x, overlaps = [], []
    for j in t_idx:
        others = [binarize(imgs[k], threshold) for k in rng.integers(0, len(imgs), n_interferers)]
        canvas, meta = composite(binarize(pools.targets[j], threshold), others, rng, size_range, max_overlap)
        x.append(canvas); overlaps.append(max([m[3] for m in meta], default=0.0))
    return {"x": np.stack(x), "y": pools.target_labels[t_idx], "kind": kind, "n_interferers": n_interferers,
            "size_range": np.array(size_range), "max_overlap_seen": np.array(overlaps)}


def save_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def val_composites(val_x: np.ndarray, val_y: np.ndarray, n: int, seed: int = 7, tries: int = 50):
    """Composites for model selection, built only from validation images: a validation target canvas OR a
    validation interference canvas (already resized to 10-28 px and randomly placed), without pixel overlap."""
    rng = np.random.default_rng(seed)
    t_idx = np.flatnonzero(val_y < INTERFERENCE_LABEL)
    i_idx = np.flatnonzero(val_y == INTERFERENCE_LABEL)
    xs, ys = [], []
    for j in rng.choice(t_idx, n, replace=len(t_idx) < n):
        t = val_x[j]
        for k in rng.choice(i_idx, tries):
            if not (t & val_x[k]).any():
                xs.append(t | val_x[k]); ys.append(val_y[j])
                break
    return np.stack(xs), np.array(ys, dtype=np.int64)
