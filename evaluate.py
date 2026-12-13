"""Evaluate a trained AI D2NN on the composite test sets.

    python -u -B evaluate.py --run results/full_run --device cuda:1
    python -u -B evaluate.py --run results/full_run --quantize 16 --tag q16
    python -u -B evaluate.py --run results/full_run --perturb 1,1,1,0.4 --tag tableS3_case4

--perturb dx,dy,rot,dz applies the same lateral shift (neurons), rotation (deg) to every layer and the same
gap error (mm) to every gap (paper Table S3 style); --perturb-trials N instead samples N random
misalignments with those magnitudes as bounds and averages.
Writes <run>/eval/<tag>/: summary.md, summary.csv, <set>.json, confusion_<set>.png, examples_<set>.png, phases.png.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import losses as L
from data import load_npz
from train import evaluate_arrays, load_model, pick_device, cat_metrics

PAPER = {"test_intra": 90.1, "test_inter": 89.7, "test_dynamic": 87.4, "test_dynamic_r0.2-0.5": 89.7,
         "test_dynamic_r0.5-1.0": 84.4, "test_dynamic_r1.0-2.0": 74.7}


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{pct[i, j]:.1f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if pct[i, j] > 60 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_examples(x, y, metrics, outputs, model, path: Path, k: int) -> None:
    k = min(k, len(outputs))
    fig, axes = plt.subplots(k, 3, figsize=(8, 2.4 * k), squeeze=False)
    pool, km = model.pool, model.pool_k
    for r in range(k):
        axes[r, 0].imshow(x[r], cmap="gray"); axes[r, 0].set_title(f"input, label {y[r]}", fontsize=8)
        o = outputs[r].numpy()
        axes[r, 1].imshow(o / max(o.max(), 1e-12), cmap="inferno")
        for a, b, c, d in model.det_boxes:
            s = model.plane_start
            axes[r, 1].add_patch(plt.Rectangle(((c - s) / km - .5, (a - s) / km - .5), (d - c) / km, (b - a) / km,
                                               fill=False, ec="cyan", lw=.8))
        axes[r, 1].set_title(f"output ({pool}x{pool}), pred {int(metrics['pred'][r])}", fontsize=8)
        axes[r, 2].bar(range(6), metrics["energy"][r].numpy() * 100, color="tab:blue")
        axes[r, 2].set_ylim(0, 100); axes[r, 2].set_xticks(range(6)); axes[r, 2].set_title("detector energy (%)", fontsize=8)
        for ax in axes[r, :2]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_phases(model, path: Path) -> None:
    ph = model.phases_numpy()
    fig, axes = plt.subplots(1, len(ph), figsize=(4 * len(ph), 3.6), squeeze=False)
    for i, p in enumerate(ph):
        im = axes[0, i].imshow(p, cmap="twilight", vmin=0, vmax=2 * np.pi)
        axes[0, i].set_title(f"layer {i + 1} phase"); axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
        fig.colorbar(im, ax=axes[0, i], fraction=.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", default="auto", help="name in <run>/models (without .pt) or a path; "
                   "auto = best_composite if it exists, else best_target")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--sets", nargs="*", default=None, help="test set names, default all test_*.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--quantize", type=int, default=None, help="phase levels, e.g. 16 (metasurface) or 256 (SLM)")
    p.add_argument("--perturb", default=None, help="dx,dy,rot,dz  (neurons, neurons, deg, mm)")
    p.add_argument("--perturb-trials", type=int, default=0)
    p.add_argument("--max-n", type=int, default=None, help="evaluate only the first N samples of each set")
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)

    if a.model == "auto":
        a.model = "best_composite" if (a.run / "models" / "best_composite.pt").exists() else "best_target"
    mpath = Path(a.model) if a.model.endswith(".pt") else a.run / "models" / f"{a.model}.pt"
    device = pick_device(a.device)
    model = load_model(mpath, device)
    cfg = model.cfg
    model.quantize_levels = a.quantize
    data_dir = Path(a.data_dir or cfg["data_dir"])
    names = a.sets or sorted(f.stem for f in data_dir.glob("test_*.npz"))
    tag = a.tag or (mpath.stem + (f"_q{a.quantize}" if a.quantize else "") + ("_perturb" if a.perturb else ""))
    out = a.run / "eval" / tag
    out.mkdir(parents=True, exist_ok=True)
    plot_phases(model, out / "phases.png")

    perturbs = [None]
    if a.perturb:
        dx, dy, rot, dz = (float(v) for v in a.perturb.split(","))
        if a.perturb_trials:
            rng = np.random.default_rng(0)
            perturbs = [{"shift": np.stack([rng.integers(-int(dy), int(dy) + 1, model.layers),     # (row, col)
                                            rng.integers(-int(dx), int(dx) + 1, model.layers)], 1).tolist(),
                         "rot_deg": rng.uniform(-rot, rot, model.layers).tolist(),
                         "dz_mm": rng.uniform(-dz, dz, model.layers + 1).tolist()} for _ in range(a.perturb_trials)]
        else:
            perturbs = [{"shift": [(int(dy), int(dx))] * model.layers, "rot_deg": [rot] * model.layers,
                         "dz_mm": [dz] * (model.layers + 1)}]

    rows = []
    for name in names:
        d = load_npz(data_dir / f"{name}.npz")
        x, y = d["x"], d["y"].astype(np.int64)
        if a.max_n:
            x, y = x[: a.max_n], y[: a.max_n]
        parts, outputs = [], None
        for pt in perturbs:
            m, kept = evaluate_arrays(model, x, y, cfg, device, batch=a.batch, perturb=pt, keep_outputs=a.examples)
            parts.append(m); outputs = outputs or kept
        m = cat_metrics(parts)
        s = L.summarize(m)
        s["set"] = name
        if s["n_target"]:
            cm = L.confusion(m["label"], m["pred"]).numpy()
            s["confusion"] = cm.tolist()
            s["per_class_accuracy"] = (np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist()
            plot_confusion(cm, f"{name}: {s['target_accuracy'] * 100:.1f}%", out / f"confusion_{name}.png")
        plot_examples(x, y, m, outputs, model, out / f"examples_{name}.png", a.examples)
        with open(out / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        rows.append(s)
        acc = s.get("target_accuracy")
        print(f"{name}: n={s['n']}  " + (f"target acc {acc * 100:.2f}%  E {s['E_mean']:.3f}  dE {s['dE_mean']:.3f}  "
                                          f"SNR {s['snr_mean']:.1f}" if acc is not None else
                                          f"label6 pass {s['label6_pass_rate'] * 100:.1f}%  "
                                          f"detector share {s['det_fraction_interference'] * 100:.2f}%"), flush=True)

    keys = ["set", "n", "target_accuracy", "paper_accuracy", "E_mean", "dE_mean", "snr_mean", "eta_correct_mean",
            "label6_pass_rate", "det_fraction_interference"]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    lines = [f"# 测试结果：{mpath.name}" + (f"，相位量化 {a.quantize} 级" if a.quantize else "")
             + (f"，误差 {a.perturb}" + (f"（随机 {a.perturb_trials} 次）" if a.perturb_trials else "") if a.perturb else ""), "",
             "| 测试集 | 样本数 | 目标准确率 | 论文 | E | ΔE | SNR | 正确检测区效率 | label 6 通过率 | 干扰落入检测区占比 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def f(v, pct=False, nd=3):
        return "" if v is None else (f"{v * 100:.2f}%" if pct else f"{v:.{nd}f}")
    for s in rows:
        lines.append(f"| {s['set']} | {s['n']} | {f(s.get('target_accuracy'), True)} | "
                     f"{'' if s['set'] not in PAPER else str(PAPER[s['set']]) + '%'} | {f(s.get('E_mean'))} | "
                     f"{f(s.get('dE_mean'))} | {f(s.get('snr_mean'), nd=1)} | {f(s.get('eta_correct_mean'), True)} | "
                     f"{f(s.get('label6_pass_rate'), True)} | {f(s.get('det_fraction_interference'), True)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
