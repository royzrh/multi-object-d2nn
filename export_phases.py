"""Export the trained phase plates as quantised maps for fabrication or an SLM.

    python -B export_phases.py --model results/full_l10_interdet_robust/models/best_composite.pt --levels 4 8 16

Writes to <run>/phase_maps (or --out), for every layer and level count N:
    layer1_4levels_gray.png    8-bit, one pixel per neuron, grey = level * 256 / N  (grey 0..256 <-> phase 0..2 pi)
    layer1_4levels_index.csv   level numbers 0..N-1, one row of the plate per line (phase = level * 2 pi / N)
plus preview.png, metadata.json and 说明.md (orientation, sign convention, geometry).

The rounding is the one evaluate.py --quantize uses: nearest level, 2 pi wraps to level 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_phase(path: Path) -> tuple[np.ndarray, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    phase = math.pi * cfg["phase_range_pi"] * torch.sigmoid(ck["raw_phases"].float())   # same formula as AID2NN.phase
    return phase.numpy(), {**cfg, "_epoch": ck.get("epoch")}


def to_levels(phase: np.ndarray, n: int) -> np.ndarray:
    return (np.round(phase / np.float32(2 * math.pi / n)).astype(np.int64) % n).astype(np.uint8)


def preview(phase: np.ndarray, maps: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("continuous", phase)] + [(f"{n} levels", m * (2 * math.pi / n)) for n, m in maps.items()]
    rows = len(phase)
    fig, ax = plt.subplots(2 * rows, len(cols), figsize=(3.1 * len(cols), 6.2 * rows), squeeze=False)
    c = phase.shape[1] // 2
    for k in range(rows):
        for j, (name, p) in enumerate(cols):
            for r, (img, what) in enumerate(((p[k], "whole plate"), (p[k][c - 30:c + 30, c - 30:c + 30], "centre 60 x 60"))):
                a = ax[2 * k + r, j]
                im = a.imshow(img, cmap="twilight", vmin=0, vmax=2 * math.pi, interpolation="nearest")
                a.set_title(f"layer {k + 1}, {name}\n{what}", fontsize=9); a.set_xticks([]); a.set_yticks([])
    cb = fig.colorbar(im, ax=ax, shrink=0.4, ticks=[0, math.pi, 2 * math.pi]); cb.ax.set_yticklabels(["0", "π", "2π"])
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def notes(cfg: dict, model: Path, levels: list[int]) -> str:
    size = cfg["neurons"] * cfg["pitch_um"] * 1e-3
    g = cfg["gaps_mm"]
    plates = "\n".join(f"| 第 {k + 1} 层相位板 | {sum(g[:k + 1]):g} |" for k in range(cfg["layers"]))
    det = "\n".join(f"| {i} | {r:+.1f} | {c:+.1f} |" for i, (r, c) in enumerate(cfg["detector_centers_mm"]))
    return f"""# 相位图说明

来源：`{model.as_posix()}`（第 {cfg['_epoch']} 个 epoch），量化级数：{'、'.join(map(str, levels))}。

## 文件

- `layerK_Nlevels_gray.png`（K 是层号，N 是级数）：8 位灰度，1 个像素 = 1 个神经元，灰度 = 级号 × 256 / N，即灰度 0–256 对应相位 0–2π。
- `layerK_Nlevels_index.csv`：级号 0 到 N−1，每行对应板上的一行；相位 = 级号 × 2π / N。
- `preview.png`：预览，只用来看，不要拿去加工。

每块板 {cfg['neurons']} × {cfg['neurons']} 个像素，像素 {cfg['pitch_um']:g} μm，边长 {size:g} mm，波长 {cfg['wavelength_nm']:g} nm。**板外的光要挡掉**，仿真里板外是不透光的。

## 相位的正负号

仿真里光沿传播方向的相位按 exp(+ikz) 增加，所以**相位值越大，光程越长**，对应材料越厚的地方：

剩余厚度差 h = 相位 × λ / (2π (n − 1))，n 是材料在 {cfg['wavelength_nm']:g} nm 的折射率，周围是空气。刻蚀是去掉材料，刻得越深，相位值越小。用 SLM 时，先确认灰度增大是相位增加还是减少，反了就用 256 − 灰度（再对 256 取余）。

## 方向

输入图、两块板和检测区用同一套坐标，都**从同一侧看**：第 0 行在上，第 0 列在左。从哪一侧看都可以，但所有平面必须一致；只把其中一块板左右翻面，或者把相位的正负号弄反，结果就和瞎猜差不多。

## 光路（从输入面算起）

| 平面 | 位置 (mm) |
|---|---:|
| 输入图（{cfg['canvas_px']} × {cfg['canvas_px']} 格，边长 {cfg['canvas_mm']:g} mm，平面波照明，0/1 振幅） | 0 |
{plates}
| 检测面 | {sum(g):g} |

## 检测区

边长 {cfg['detector_mm']:g} mm 的正方形，坐标是中心位置，原点在光轴，行向下为正，列向右为正。收到光最多的检测区就是识别出的数字。

| 数字 | 行 (mm) | 列 (mm) |
|---:|---:|---:|
{det}
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--out", type=Path, default=None, help="default <run>/phase_maps")
    a = p.parse_args(argv)
    if any(n < 2 or n > 256 or 256 % n for n in a.levels):
        raise SystemExit("--levels must be powers of two from 2 to 256")
    out = a.out or a.model.parent.parent / "phase_maps"
    out.mkdir(parents=True, exist_ok=True)
    phase, cfg = load_phase(a.model)
    maps, files = {}, {}
    for n in a.levels:
        maps[n] = to_levels(phase, n)
        for k, m in enumerate(maps[n]):
            stem = f"layer{k + 1}_{n}levels"
            Image.fromarray((m.astype(np.uint16) * (256 // n)).astype(np.uint8)).save(out / f"{stem}_gray.png")
            np.savetxt(out / f"{stem}_index.csv", m, fmt="%d", delimiter=",")
            back_png = np.asarray(Image.open(out / f"{stem}_gray.png")) // (256 // n)           # read both files back
            back_csv = np.loadtxt(out / f"{stem}_index.csv", delimiter=",", dtype=np.uint8)
            if not (np.array_equal(back_png, m) and np.array_equal(back_csv, m)):
                raise SystemExit(f"{stem}: files do not reproduce the level map")
            for f in (f"{stem}_gray.png", f"{stem}_index.csv"):
                files[f] = hashlib.md5((out / f).read_bytes()).hexdigest()
            err = np.angle(np.exp(1j * (m * (2 * math.pi / n) - phase[k])))
            share = np.bincount(m.ravel(), minlength=n) / m.size
            print(f"{stem}: max rounding error {np.abs(err).max() / math.pi:.4f} pi (limit {1 / n:.4f} pi), "
                  f"level shares {share.min() * 100:.1f}-{share.max() * 100:.1f} %", flush=True)
    meta = {k: cfg[k] for k in ("wavelength_nm", "pitch_um", "neurons", "layers", "gaps_mm", "canvas_px", "canvas_mm",
                                "detector_mm", "detector_centers_mm")}
    meta |= {"model": a.model.as_posix(), "epoch": cfg["_epoch"], "levels": a.levels,
             "phase": "level * 2 pi / N; larger phase = longer optical path (propagation exp(+ikz))", "md5": files}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "说明.md").write_text(notes(cfg, a.model, a.levels), encoding="utf-8")
    preview(phase, maps, out / "preview.png")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
