"""Losses and metrics of the AI D2NN (paper eq. 1-4, Supplementary eq. S4-S13).

Target samples (labels 0-5), paper eq. S4:
    Loss_target = beta1 * MSE(p, onehot) + beta2 * (1 - E),   p_k = P_k / sum_j P_j,   E = max_k P_k / sum_j P_j
    (MSE of the six detector energies against the one-hot label; E uses the six detectors only.)
    Alternative "l10" (user's earlier framework): CE(T * P / max P) + alpha * (-log eta_correct).
Interference samples (label 6), paper eq. S5:
    Loss_inter = a1 * PCC(O, I) + a2 * (1 - PCC(O, O_DET)) + a3 * PCC(O, O_SFT)
    O, I: output / input intensity pooled to the 100 x 100 grid; O_DET = O with the detector areas removed;
    O_SFT = O shifted by shift_px pixels.
    pcc_mode "abs" (default) uses |PCC(O, I)| and |PCC(O, O_SFT)|. With the signed formula the optimiser drove
    PCC(O, O_SFT) to about -0.6 by turning the output into a periodic pattern (pilot run, epoch 3), which the paper
    does not intend ("like random noise") and which cost target accuracy. Shen et al. (LSA 2025), the source of
    the PCC term, use the signed PCC; pcc_mode "signed" reproduces the paper's formula as written.
Optional absolute-power terms (not in the paper): target_eff_weight * (-log eta) for targets and
    inter_det_weight * log(1 + D / inter_det_floor) for interference (D = light in the six detectors / input power).
Each sample uses the loss of its label; the batch losses are summed (paper) or averaged.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from config import INTERFERENCE_LABEL, NUM_CLASSES

EPS = 1e-12


def pcc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation per sample, (B, ...) x (B, ...) -> (B,)."""
    a = a.flatten(1); b = b.flatten(1)
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(EPS)


def target_loss(power: torch.Tensor, labels: torch.Tensor, cfg: dict) -> torch.Tensor:
    labels = labels.clamp(max=NUM_CLASSES - 1)
    total = power.sum(1).clamp_min(EPS)
    if cfg["loss_target"] == "l10":
        logits = cfg["l10_temperature"] * power / power.max(1, keepdim=True).values.clamp_min(EPS)
        eta = power.gather(1, labels[:, None]).squeeze(1)              # input power is normalised to 1
        return F.cross_entropy(logits, labels, reduction="none") - cfg["l10_alpha"] * eta.clamp_min(EPS).log()
    p = power / total[:, None]
    onehot = F.one_hot(labels, NUM_CLASSES).to(p.dtype)
    mse = (p - onehot).square().mean(1)
    e = power.max(1).values / total
    loss = cfg["beta1"] * mse + cfg["beta2"] * (1 - e)
    if cfg.get("target_eff_weight", 0.0) > 0:                       # input power is normalised to 1
        eta = power.gather(1, labels[:, None]).squeeze(1)
        loss = loss - cfg["target_eff_weight"] * eta.clamp_min(EPS).log()
    return loss


def interference_terms(o_pool: torch.Tensor, i_pool: torch.Tensor, det_mask: torch.Tensor, cfg: dict) -> dict:
    """The three signed PCC quantities of eq. S5, per sample."""
    s = int(cfg["shift_px"])
    return {"pcc_OI": pcc(o_pool, i_pool),
            "one_minus_pcc_ODET": 1 - pcc(o_pool, o_pool * (1 - det_mask)),
            "pcc_OSFT": pcc(o_pool, torch.roll(o_pool, shifts=(s, s), dims=(-2, -1)))}


def interference_loss(terms: dict, cfg: dict) -> torch.Tensor:
    f = torch.abs if cfg.get("pcc_mode", "signed") == "abs" else (lambda v: v)
    return (cfg["alpha1"] * f(terms["pcc_OI"])
            + cfg["alpha2"] * terms["one_minus_pcc_ODET"]
            + cfg["alpha3"] * f(terms["pcc_OSFT"])
            + (cfg["inter_det_weight"] * torch.log1p(terms["det_power"] / cfg["inter_det_floor"])
               if cfg.get("inter_det_weight", 0.0) > 0 else 0.0))


def batch_loss(out: dict, i_pool: torch.Tensor, labels: torch.Tensor, det_mask: torch.Tensor, cfg: dict):
    """Returns (scalar loss for backward, per-sample loss detached, signed PCC terms and detector power of the
    interference samples)."""
    is_target = labels < INTERFERENCE_LABEL
    terms = interference_terms(out["o_pool"], i_pool, det_mask, cfg)
    terms["det_power"] = out["power"].sum(1)                        # six-detector power / input power
    per = torch.where(is_target, target_loss(out["power"], labels, cfg), interference_loss(terms, cfg))
    inter = ~is_target
    return per.sum(), per.detach(), {k: v.detach()[inter] for k, v in terms.items()}   # caller rescales for "mean"


@torch.no_grad()
def sample_metrics(out: dict, labels: torch.Tensor, model, cfg: dict) -> dict:
    """Per-sample metrics as CPU tensors.

    Label-6 rule (paper: "mean and standard deviation of the optical output field < 0.2"; normalisation not given):
      label6_norm = "detector_distribution": the six detector energies normalised to sum 1 (mean is always 1/6),
                    so the rule tests that no detector dominates (one-hot gives std 0.37). Default.
      label6_norm = "pool_max": the 100 x 100 output divided by its maximum. Taken literally this passes for any
                    speckle-like field, even from an untrained network, so it does not discriminate.
    """
    power = out["power"].detach().float()
    total = power.sum(1).clamp_min(EPS)
    top2 = power.topk(2, dim=1).values
    pred = power.argmax(1)
    labels_c = labels.clamp(max=NUM_CLASSES - 1)
    plane = out["plane_power"].detach().float()
    background = (plane - total).clamp_min(EPS) / (model.plane_area - NUM_CLASSES * model.det_area)
    snr = (top2[:, 0] / model.det_area) / background
    if cfg.get("label6_norm", "detector_distribution") == "pool_max":
        o = out["o_pool"].detach().float()
        v = (o / o.flatten(1).max(1).values.clamp_min(EPS)[:, None, None]).flatten(1)
    else:
        v = power / total[:, None]
    mean_o, std_o = v.mean(1), v.std(1, unbiased=False)
    thr = cfg["label6_threshold"]
    label6_ok = (mean_o < thr) & (std_o < thr)
    is_target = labels < INTERFERENCE_LABEL
    correct = torch.where(is_target, pred == labels, label6_ok)
    return {k: v.cpu() for k, v in {
        "label": labels, "pred": pred, "is_target": is_target, "correct": correct,
        "E": top2[:, 0] / total,                                      # max / sum of six detectors (eq. S11)
        "dE": (top2[:, 0] - top2[:, 1]) / top2[:, 0].clamp_min(EPS),  # eq. S12
        "snr": snr,                                                   # eq. S13
        "eta_correct": power.gather(1, labels_c[:, None]).squeeze(1), # correct detector / input power
        "det_fraction": total / plane.clamp_min(EPS),                 # share of the output plane in detectors
        "plane_efficiency": plane,                                    # output plane power / input power
        "label6_mean": mean_o, "label6_std": std_o, "label6_ok": label6_ok,
        "energy": power / total[:, None],                             # six-detector energy distribution
    }.items()}


def summarize(m: dict) -> dict:
    """Aggregate concatenated per-sample metrics."""
    t = m["is_target"]
    out = {"n": int(len(t)), "n_target": int(t.sum()), "n_interference": int((~t).sum()),
           "paper_accuracy": float(m["correct"].float().mean())}
    if t.any():
        out.update({
            "target_accuracy": float((m["pred"][t] == m["label"][t]).float().mean()),
            "E_mean": float(m["E"][t].mean()), "dE_mean": float(m["dE"][t].mean()),
            "snr_mean": float(m["snr"][t].mean()), "snr_median": float(m["snr"][t].median()),
            "eta_correct_mean": float(m["eta_correct"][t].mean()),
            "det_fraction_target": float(m["det_fraction"][t].mean()),
            "plane_efficiency_target": float(m["plane_efficiency"][t].mean()),
        })
    if (~t).any():
        i = ~t
        out.update({
            "label6_pass_rate": float(m["label6_ok"][i].float().mean()),
            "label6_mean": float(m["label6_mean"][i].mean()), "label6_std": float(m["label6_std"][i].mean()),
            "det_fraction_interference": float(m["det_fraction"][i].mean()),
            "snr_interference_mean": float(m["snr"][i].mean()),
        })
    return out


def confusion(labels: torch.Tensor, pred: torch.Tensor, n: int = NUM_CLASSES) -> torch.Tensor:
    keep = labels < n
    idx = labels[keep] * n + pred[keep]
    return torch.bincount(idx, minlength=n * n).reshape(n, n)
