"""Train the AI D2NN (paper: Adam, lr 0.01, batch 8, 10 epochs; losses summed per batch).

    python -u -B train.py --config configs/pilot.json --device cuda:1
    python -u -B train.py --config configs/full.json --device cuda:1 --out results/full_run

Resumes automatically from <out>/state/last.pt (saved every checkpoint_every samples).
Outputs in <out>: config.json, train_log.csv (every log_every samples), history.csv (per epoch),
models/epoch_XX.pt, models/best_target.pt (best validation target accuracy), models/best_paper.pt
(best validation "paper accuracy" = targets by argmax, interference by the label-6 rule), models/final.pt,
status.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import losses as L
from config import load_config, physics_keys, save_config
from data import load_npz, val_composites
from optics import AID2NN


# ------------------------------------------------------------------------------------------------ helpers
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def data_fingerprint(y: np.ndarray, x: np.ndarray) -> str:
    h = hashlib.sha256(y.tobytes())
    h.update(x[:: max(1, len(x) // 200)].tobytes())
    return h.hexdigest()[:16]


def term_means(parts: list[dict]) -> dict:
    """Mean signed PCC terms over the interference samples seen (NaN if none)."""
    out = {}
    for k in ("pcc_OI", "one_minus_pcc_ODET", "pcc_OSFT", "det_power"):
        v = torch.cat([p[k] for p in parts]) if parts else torch.empty(0)
        out[k] = float(v.mean()) if len(v) else float("nan")
    return out


def cat_metrics(parts: list[dict]) -> dict:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def model_state(model: AID2NN, cfg: dict, extra: dict | None = None) -> dict:
    return {"raw_phases": model.raw_phases.detach().cpu(), "config": cfg, **(extra or {})}


def load_model(path: Path, device, cfg_override: dict | None = None) -> AID2NN:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"]); cfg.update(cfg_override or {})
    model = AID2NN(cfg)
    with torch.no_grad():
        model.raw_phases.copy_(ck["raw_phases"])
    return model.to(device).eval()


@torch.no_grad()
def evaluate_arrays(model: AID2NN, x: np.ndarray, y: np.ndarray, cfg: dict, device, batch: int = 4,
                    perturb: dict | None = None, keep_outputs: int = 0):
    """Forward pass over arrays; returns concatenated per-sample metrics (and the first outputs if asked)."""
    model.eval()
    parts, kept = [], []
    for s in range(0, len(y), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(device)
        yb = torch.from_numpy(y[s:s + batch]).long().to(device)
        field, _ = model.encode(xb)
        out = model(field, perturb)
        parts.append(L.sample_metrics(out, yb, model, cfg))
        if len(kept) < keep_outputs:
            kept.extend(out["o_pool"].cpu()[: keep_outputs - len(kept)])
        del field, out
    m = cat_metrics(parts)
    return (m, kept) if keep_outputs else m


# ------------------------------------------------------------------------------------------------- train
def train(cfg: dict, out: Path, device, args) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    data_dir = Path(cfg["data_dir"])
    tv = load_npz(data_dir / "train_val.npz")
    train_x, train_y = tv["train_x"], tv["train_y"].astype(np.int64)
    val_x, val_y = tv["val_x"], tv["val_y"].astype(np.int64)
    if args.max_train:
        train_x, train_y = train_x[: args.max_train], train_y[: args.max_train]
    comp_x = comp_y = None
    if cfg["val_composite_count"]:
        comp_x, comp_y = val_composites(val_x, val_y, cfg["val_composite_count"])
    if cfg["val_count"]:
        val_x, val_y = val_x[: cfg["val_count"]], val_y[: cfg["val_count"]]
    fingerprint = data_fingerprint(train_y, train_x)

    set_seed(cfg["seed"])
    model = AID2NN(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    perturb_rng = np.random.default_rng(cfg["seed"] + 7)

    state_path = out / "state" / "last.pt"
    epoch0, batch0, history, wall0 = 0, 0, [], 0.0
    best = {"target": -1.0, "paper": -1.0, "composite": -1.0}
    if state_path.exists() and not args.restart:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if physics_keys(st["config"]) != physics_keys(cfg):
            raise SystemExit(f"{state_path} was trained with different physics; use --restart or another --out")
        if st["fingerprint"] != fingerprint:
            raise SystemExit(f"{state_path} was trained on different data; use --restart or another --out")
        with torch.no_grad():
            model.raw_phases.copy_(st["raw_phases"])
        opt.load_state_dict(st["optimizer"])
        epoch0, batch0, history, wall0, best = st["epoch"], st["batch"], st["history"], st["wall_s"], st["best"]
        best.setdefault("composite", -1.0)
        perturb_rng.bit_generator.state = st["perturb_rng"]
        print(f"Resuming from epoch {epoch0 + 1}, batch {batch0} ({state_path})", flush=True)
    save_config(cfg, out / "config.json")

    n, bs = len(train_y), cfg["batch_size"]
    batches = n // bs                                            # drop the last partial batch
    scale = 1.0 if cfg["batch_reduction"] == "sum" else 1.0 / bs
    print(model.describe(), flush=True)
    print(f"device {device}; train {n} ({int((train_y < 6).sum())} targets + {int((train_y == 6).sum())} interference), "
          f"val {len(val_y)}; batch {bs} (micro {cfg['micro_batch']}), {batches} batches/epoch, "
          f"{cfg['epochs']} epochs, robust={cfg['robust']}", flush=True)

    t_start = time.time()
    samples_done_run = 0

    def save_state(epoch, batch):
        atomic_save({"raw_phases": model.raw_phases.detach().cpu(), "optimizer": opt.state_dict(), "config": cfg,
                     "epoch": epoch, "batch": batch, "history": history, "best": best, "fingerprint": fingerprint,
                     "perturb_rng": perturb_rng.bit_generator.state,
                     "wall_s": wall0 + time.time() - t_start}, state_path)

    for epoch in range(epoch0, cfg["epochs"]):
        model.train()
        order = np.random.default_rng(cfg["seed"] * 1000 + epoch).permutation(n)
        log_parts, epoch_parts, log_loss, epoch_loss = [], [], 0.0, 0.0
        log_terms, epoch_terms = [], []                            # signed PCC terms of interference samples
        start_batch = batch0 if epoch == epoch0 else 0
        t_log = time.time()
        for b in range(start_batch, batches):
            idx = order[b * bs:(b + 1) * bs]
            xb, yb = train_x[idx], train_y[idx]
            perturb = model.sample_perturbation(perturb_rng) if cfg["robust"] else None
            opt.zero_grad(set_to_none=True)
            for s in range(0, bs, cfg["micro_batch"]):
                x = torch.from_numpy(xb[s:s + cfg["micro_batch"]]).to(device)
                y = torch.from_numpy(yb[s:s + cfg["micro_batch"]]).to(device)
                field, i_pool = model.encode(x)
                outp = model(field, perturb)
                loss, per, terms = L.batch_loss(outp, i_pool, y, model.det_mask_pool, cfg)
                (loss * scale).backward()
                m = L.sample_metrics(outp, y, model, cfg)
                log_parts.append(m); epoch_parts.append(m)
                log_terms.append({k: v.cpu() for k, v in terms.items()}); epoch_terms.append(log_terms[-1])
                log_loss += float(per.sum()); epoch_loss += float(per.sum())
                del field, outp, loss
            opt.step()
            samples_done_run += bs
            done = (b + 1) * bs
            if done % cfg["log_every"] < bs or b == batches - 1:
                m = L.summarize(cat_metrics(log_parts))
                rate = samples_done_run / max(time.time() - t_start, 1e-9)
                left = (cfg["epochs"] - epoch - 1) * n + (n - done)
                row = {"time": datetime.now().isoformat(timespec="seconds"), "epoch": epoch + 1, "samples": done,
                       "loss_per_sample": log_loss / m["n"], "paper_acc": m["paper_accuracy"],
                       "target_acc": m.get("target_accuracy", float("nan")),
                       "label6_pass": m.get("label6_pass_rate", float("nan")), "E": m.get("E_mean", float("nan")),
                       "eta_correct": m.get("eta_correct_mean", float("nan")),
                       **term_means(log_terms),
                       "samples_per_s": rate, "eta_h": left / max(rate, 1e-9) / 3600}
                append_csv(out / "train_log.csv", row)
                print(f"[ep {epoch + 1} {done}/{n}] loss {row['loss_per_sample']:.4f}  target {row['target_acc']:.3f}  "
                      f"label6 {row['label6_pass']:.3f}  E {row['E']:.3f}  PCC(O,I) {row['pcc_OI']:+.3f}  "
                      f"PCC(O,O_SFT) {row['pcc_OSFT']:+.3f}  {rate:.2f} samples/s  "
                      f"ETA {row['eta_h']:.1f} h (training only)", flush=True)
                log_parts, log_loss, log_terms = [], 0.0, []
                write_json(out / "status.json", {"stage": "training", "epoch": epoch + 1, "samples": done, "of": n,
                                                 "updated": row["time"]})
            if done % cfg["checkpoint_every"] < bs:
                save_state(epoch, b + 1)
        # ---- end of epoch: validation ----
        tm = L.summarize(cat_metrics(epoch_parts)) if epoch_parts else {}
        write_json(out / "status.json", {"stage": "validation", "epoch": epoch + 1,
                                         "updated": datetime.now().isoformat(timespec="seconds")})
        vm = L.summarize(evaluate_arrays(model, val_x, val_y, cfg, device, batch=args.eval_batch))
        cm = L.summarize(evaluate_arrays(model, comp_x, comp_y, cfg, device, batch=args.eval_batch)) \
            if comp_x is not None else {}
        model.train()
        row = {"epoch": epoch + 1,
               "train_loss_per_sample": epoch_loss / max(tm.get("n", 1), 1),
               "train_paper_acc": tm.get("paper_accuracy"), "train_target_acc": tm.get("target_accuracy"),
               "train_label6_pass": tm.get("label6_pass_rate"),
               **{f"train_{k}": v for k, v in term_means(epoch_terms).items()},
               "val_paper_acc": vm["paper_accuracy"], "val_target_acc": vm.get("target_accuracy"),
               "val_label6_pass": vm.get("label6_pass_rate"), "val_E": vm.get("E_mean"), "val_dE": vm.get("dE_mean"),
               "val_snr": vm.get("snr_mean"), "val_eta_correct": vm.get("eta_correct_mean"),
               "val_det_fraction_interference": vm.get("det_fraction_interference"),
               "val_comp_acc": cm.get("target_accuracy"), "val_comp_E": cm.get("E_mean"),
               "val_comp_eta_correct": cm.get("eta_correct_mean"),
               "wall_h": (wall0 + time.time() - t_start) / 3600}
        history.append(row)
        append_csv(out / "history.csv", row)
        print(f"== epoch {epoch + 1}: val target acc {row['val_target_acc']:.4f}, paper acc {row['val_paper_acc']:.4f}, "
              f"label6 {row['val_label6_pass']:.3f}, E {row['val_E']:.3f}, SNR {row['val_snr']:.1f}, eta {row['val_eta_correct'] * 100:.2f}%"
              + (f", composite acc {row['val_comp_acc']:.4f}" if cm else ""), flush=True)
        extra = {"epoch": epoch + 1, "val": vm}
        atomic_save(model_state(model, cfg, extra), out / "models" / f"epoch_{epoch + 1:02d}.pt")
        if (vm.get("target_accuracy") or 0) > best["target"]:
            best["target"] = vm.get("target_accuracy") or 0
            atomic_save(model_state(model, cfg, extra), out / "models" / "best_target.pt")
        if cm and cm["target_accuracy"] > best["composite"]:
            best["composite"] = cm["target_accuracy"]
            atomic_save(model_state(model, cfg, extra), out / "models" / "best_composite.pt")
        if vm["paper_accuracy"] > best["paper"]:
            best["paper"] = vm["paper_accuracy"]
            atomic_save(model_state(model, cfg, extra), out / "models" / "best_paper.pt")
        save_state(epoch + 1, 0)
    atomic_save(model_state(model, cfg, {"epoch": cfg["epochs"]}), out / "models" / "final.pt")
    write_json(out / "status.json", {"stage": "done", "best": best, "wall_h": (wall0 + time.time() - t_start) / 3600,
                                     "updated": datetime.now().isoformat(timespec="seconds")})
    print(f"done; best val target acc {best['target']:.4f}, best paper acc {best['paper']:.4f}, "
          f"best composite acc {best['composite']:.4f} -> {out}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="default results/<name>")
    p.add_argument("--device", default="auto", help="cuda:0, cuda:1, cpu, mps, auto")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-train", type=int, default=None, help="use only the first N training samples")
    p.add_argument("--val-count", type=int, default=None)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--restart", action="store_true", help="ignore an existing checkpoint (overwrites it)")
    a = p.parse_args(argv)
    cfg = load_config(a.config, {"data_dir": a.data_dir, "epochs": a.epochs, "val_count": a.val_count})
    out = a.out or Path("results") / cfg["name"]
    train(cfg, out, pick_device(a.device), a)


if __name__ == "__main__":
    main()
