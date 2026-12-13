"""Configuration for the anti-interference D2NN (AI D2NN) reproduction on the 1550 nm / 8 um platform.

Paper: Huang et al., Light Sci. Appl. 15, 101 (2026). Geometry follows the user's earlier 1550 nm
platform (8 um pitch, 1000 x 1000 neurons, 8 mm plates, 40 mm gaps); data and losses follow the paper.
Detectors: 3 x 2 layout as in the paper but 1.5 mm wide (user's choice; the paper-proportional size would be
0.56 mm, which captured too little light). Interference loss uses |PCC| by default (see losses.py).

All lengths in the JSON config use the unit in the key name (_nm, _um, _mm).
Detector centres are image coordinates in mm from the optical axis: (row, col), row positive DOWN,
col positive RIGHT, so label 0 is top-left as in the paper's figures.
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

DEFAULTS = {
    "name": "AI_L2_paperloss",
    "seed": 42,
    # ---- optics (user's 1550 nm platform) ----
    "wavelength_nm": 1550.0,
    "pitch_um": 8.0,
    "neurons": 1000,               # per side; plate = neurons * pitch = 8 mm
    "layers": 2,
    "gaps_mm": [40.0, 40.0, 40.0],  # input->L1, L1->L2, L2->output (layers + 1 values)
    "oversample": 2,               # simulation samples per neuron (4 um sampling); train with >= 2
    "pad_factor": 3,               # FFT window = pad_factor * plate width (24 mm)
    "phase_range_pi": 2.0,
    "phase_init_std": 0.7,         # raw phase ~ N(0, std); phase = range * sigmoid(raw) (as in the old framework)
    # ---- input canvas (paper: 56 x 56 px, target 28 px centred) ----
    "canvas_px": 56,
    "canvas_mm": 5.6,              # physical width of the 56 px canvas (70 % of the plate)
    "binarize_threshold": 0.5,
    # ---- output plane, detectors (paper's 3 x 2 layout; 1.5 mm detectors, area 21 % of the 8 mm plane) ----
    "output_plane_mm": 8.0,
    "pool_grid": 100,              # PCC / label-6 metrics on a 100 x 100 grid, as in the paper
    "detector_mm": 1.5,            # paper-proportional would be 0.56 mm (7 x 7 of 100 px)
    "detector_centers_mm": [[-2.00, -1.60], [-2.00, 1.60],   # gaps 0.5 mm between rows, 1.7 mm between columns
                            [0.00, -1.60], [0.00, 1.60],
                            [2.00, -1.60], [2.00, 1.60]],
    # ---- loss (paper eq. S4-S6; weights not given in the paper) ----
    "loss_target": "paper",        # "paper" (MSE + beta2 (1-E)) or "l10" (old framework L10)
    "beta1": 1.0,
    "beta2": 0.2,
    "alpha1": 1.0,
    "alpha2": 1.0,
    "alpha3": 1.0,
    "shift_px": 4,                 # O_SFT shift on the pool grid
    "pcc_mode": "abs",             # "abs": |PCC(O,I)|, |PCC(O,O_SFT)| (default); "signed": paper formula as written
    "l10_temperature": 10.0,
    "l10_alpha": 0.05,
    # absolute-power terms (not in the paper; 0 = paper). Both losses of the paper are scale invariant, so nothing
    # compares the absolute light a target and an interferer send to the detectors (full run: interferer light in
    # the detectors was 1.2-2.3x the target's in composites).
    "target_eff_weight": 0.0,      # beta3: + beta3 * (-log eta), eta = correct-detector power / input power
    "inter_det_weight": 0.0,       # alpha4: + alpha4 * log(1 + D / floor), D = six-detector power / input power
    "inter_det_floor": 1e-3,       # below this, interference light in the detectors is not pushed further
    "batch_reduction": "sum",      # paper: losses of one batch are summed
    # ---- training (paper: Adam, lr 0.01, batch 8, 10 epochs) ----
    "lr": 0.01,
    "batch_size": 8,
    "micro_batch": 2,              # gradient accumulation chunk (6000^2 grid needs small chunks)
    "epochs": 10,
    "gradient_checkpointing": True,
    "data_dir": "data/prepared",
    "val_count": None,             # None = whole validation set (5000 + 5000)
    "val_composite_count": 2000,   # per-epoch check on composites built from validation images only (0 = off)
    "log_every": 200,              # samples
    "checkpoint_every": 2000,      # samples
    # ---- robust training (paper Table S3, converted to this platform) ----
    "robust": False,
    "robust_shift_neurons": 2,     # lateral shift, per layer, uniform integer in [-n, n]
    "robust_rotation_deg": 1.0,    # per layer, uniform in [-a, a]
    "robust_dz_mm": 0.4,           # per gap, uniform in [-d, d] (1 % of 40 mm)
    # ---- evaluation ----
    "label6_threshold": 0.2,       # paper: mean and std of normalised output < 0.2
    "label6_norm": "detector_distribution",  # or "pool_max" (literal reading; passes trivially, see losses.py)
}

INTERFERENCE_LABEL = 6
NUM_CLASSES = 6


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(user)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    if len(cfg["gaps_mm"]) != cfg["layers"] + 1:
        raise ValueError("gaps_mm needs layers + 1 values (input gap, layer gaps, output gap)")
    if any(g <= 0 for g in cfg["gaps_mm"]):
        raise ValueError("gaps must be positive")
    plate_mm = cfg["neurons"] * cfg["pitch_um"] * 1e-3
    if cfg["canvas_mm"] > plate_mm:
        raise ValueError(f"canvas {cfg['canvas_mm']} mm is wider than the plate {plate_mm} mm")
    if cfg["output_plane_mm"] > plate_mm * cfg["pad_factor"]:
        raise ValueError("output plane larger than the FFT window")
    if len(cfg["detector_centers_mm"]) != NUM_CLASSES:
        raise ValueError("need exactly 6 detector centres")
    half = cfg["output_plane_mm"] / 2
    for r, c in cfg["detector_centers_mm"]:
        if max(abs(r), abs(c)) + cfg["detector_mm"] / 2 > half + 1e-9:
            raise ValueError("detector outside the output plane")
    if cfg["batch_size"] % cfg["micro_batch"]:
        raise ValueError("batch_size must be a multiple of micro_batch")
    if cfg["loss_target"] not in ("paper", "l10"):
        raise ValueError("loss_target must be 'paper' or 'l10'")
    if cfg["batch_reduction"] not in ("sum", "mean"):
        raise ValueError("batch_reduction must be 'sum' or 'mean'")
    if cfg["label6_norm"] not in ("detector_distribution", "pool_max"):
        raise ValueError("label6_norm must be 'detector_distribution' or 'pool_max'")
    if cfg["pcc_mode"] not in ("abs", "signed"):
        raise ValueError("pcc_mode must be 'abs' or 'signed'")
    if cfg["target_eff_weight"] < 0 or cfg["inter_det_weight"] < 0 or cfg["inter_det_floor"] <= 0:
        raise ValueError("target_eff_weight, inter_det_weight must be >= 0 and inter_det_floor > 0")
    if cfg["loss_target"] == "l10" and cfg["target_eff_weight"] > 0:
        raise ValueError("loss_target 'l10' already has an efficiency term (l10_alpha); keep target_eff_weight 0")
    side = cfg["detector_mm"]
    centres = cfg["detector_centers_mm"]
    for i in range(len(centres)):
        for j in range(i + 1, len(centres)):
            if max(abs(centres[i][0] - centres[j][0]), abs(centres[i][1] - centres[j][1])) < side - 1e-9:
                raise ValueError(f"detectors {i} and {j} overlap")
    if cfg["oversample"] < 2:
        warnings.warn(f"oversample = {cfg['oversample']}: an {cfg['pitch_um']} um pixel at {cfg['wavelength_nm']} nm "
                      "diffracts beyond the angles this grid can represent; use oversample >= 2 for any real run "
                      "(oversample 1 is only for code smoke tests)", stacklevel=2)


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def physics_keys(cfg: dict) -> dict:
    """Keys that must match to resume a checkpoint or load a model."""
    keys = ["wavelength_nm", "pitch_um", "neurons", "layers", "gaps_mm", "oversample", "pad_factor",
            "phase_range_pi", "canvas_px", "canvas_mm", "output_plane_mm", "pool_grid", "detector_mm",
            "detector_centers_mm"]
    return {k: cfg[k] for k in keys}
