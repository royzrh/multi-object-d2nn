"""Phase-only D2NN with angular-spectrum propagation, six detectors and optional misalignment.

Propagation, phase parameterisation (phase = range * sigmoid(raw)), oversampling and the plate aperture are
adapted from the user's earlier framework (D:\\roy\\2\\D2NN_Complex_8mm_N1000\\train_d2nn_variable_gaps.py,
read-only original): full-grid ASM with periodic FFT, H = exp(i (kz - k) z), no spectral filter.

New here: 56 x 56 canvas input, six detectors (paper layout), a pooled 100 x 100 view of the output and input
planes for the PCC losses, per-batch misalignment (lateral shift, rotation, gap error) for robust training,
and optional phase quantisation at evaluation.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

EPS = 1e-12


class AID2NN(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        c = self.cfg
        self.lam = c["wavelength_nm"] * 1e-9
        self.over = int(c["oversample"])
        self.neurons = int(c["neurons"])
        self.layers = int(c["layers"])
        self.dx = c["pitch_um"] * 1e-6 / self.over                  # simulation sample pitch
        self.active_n = self.neurons * self.over                     # samples across one plate
        self.fft_n = self.active_n * int(c["pad_factor"])
        self.left = (self.fft_n - self.active_n) // 2
        self.phase_max = math.pi * c["phase_range_pi"]
        self.quantize_levels = None                                  # set for evaluation only
        self.gaps_m = [g * 1e-3 for g in c["gaps_mm"]]

        self.raw_phases = nn.Parameter(c["phase_init_std"] * torch.randn(self.layers, self.neurons, self.neurons))

        # kz - k on the FFT grid (float64 arithmetic, stored complex64); H for each distinct gap.
        f = np.fft.fftfreq(self.fft_n, d=self.dx)
        rad = 1 - (self.lam * f[:, None]) ** 2 - (self.lam * f[None, :]) ** 2
        kz = (2 * math.pi / self.lam) * (np.sqrt(rad.astype(np.complex128)) - 1)
        self.register_buffer("kz", torch.from_numpy(kz.astype(np.complex64)), persistent=False)  # for gap errors
        self.h_index = []
        unique = {}
        for z in self.gaps_m:
            if z not in unique:
                unique[z] = len(unique)
                self.register_buffer(f"H_{unique[z]}", torch.from_numpy(np.exp(1j * kz * z).astype(np.complex64)),
                                     persistent=False)
            self.h_index.append(unique[z])

        # Input canvas: canvas_px pixels over canvas_mm, nearest-neighbour upsampled, centred.
        self.canvas_px = int(c["canvas_px"])
        self.canvas_n = round(c["canvas_mm"] * 1e-3 / self.dx)
        if self.canvas_n > self.active_n:
            raise ValueError("canvas wider than the plate")

        # Output plane crop and pooled grid (sum-pooling) for PCC / label-6 metrics.
        self.plane_n = round(c["output_plane_mm"] * 1e-3 / self.dx)
        self.pool = int(c["pool_grid"])
        if self.plane_n % self.pool:
            raise ValueError(f"output plane ({self.plane_n} samples) must be a multiple of pool_grid ({self.pool})")
        self.pool_k = self.plane_n // self.pool
        self.plane_start = (self.fft_n - self.plane_n) // 2

        # Detectors (fine grid boxes on the FFT grid) and their coverage on the pooled grid.
        side = round(c["detector_mm"] * 1e-3 / self.dx)
        if side < 1:
            raise ValueError("detector smaller than one sample")
        self.det_side = side
        boxes = []
        fine_mask = torch.zeros(self.plane_n, self.plane_n)
        for r_mm, c_mm in c["detector_centers_mm"]:
            ir = round(r_mm * 1e-3 / self.dx) + self.fft_n // 2
            ic = round(c_mm * 1e-3 / self.dx) + self.fft_n // 2
            b = (ir - side // 2, ir - side // 2 + side, ic - side // 2, ic - side // 2 + side)
            for o in boxes:
                if max(o[0], b[0]) < min(o[1], b[1]) and max(o[2], b[2]) < min(o[3], b[3]):
                    raise ValueError("overlapping detectors")
            boxes.append(b)
            p0 = self.plane_start
            fine_mask[b[0] - p0:b[1] - p0, b[2] - p0:b[3] - p0] = 1
        self.det_boxes = boxes
        self.register_buffer("det_mask_pool", F.avg_pool2d(fine_mask[None, None], self.pool_k)[0, 0],
                             persistent=False)
        self.det_area = side * side                                  # samples per detector
        self.plane_area = self.plane_n * self.plane_n

    # ------------------------------------------------------------------------------------------ input
    def encode(self, canvas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """canvas (B, 56, 56) uint8/bool/float in {0,1} -> (field on the FFT grid, pooled input intensity)."""
        amp = canvas.float()
        if amp.dim() == 2:
            amp = amp[None]
        up = F.interpolate(amp[:, None], size=(self.canvas_n, self.canvas_n), mode="nearest")[:, 0]
        a = (self.fft_n - self.canvas_n) // 2
        b = self.fft_n - self.canvas_n - a
        up = F.pad(up, (a, b, a, b))
        norm = up.square().sum((-2, -1), keepdim=True)
        if (norm <= 0).any():
            raise ValueError("empty input canvas")
        up = up / norm.sqrt()                                        # unit input power
        crop = up[:, self.plane_start:self.plane_start + self.plane_n, self.plane_start:self.plane_start + self.plane_n]
        i_pool = F.avg_pool2d(crop.square()[:, None], self.pool_k)[:, 0] * self.pool_k ** 2
        return up.to(torch.complex64), i_pool

    # -------------------------------------------------------------------------------------- perturbation
    def sample_perturbation(self, rng: np.random.Generator) -> dict:
        c = self.cfg
        n = int(c["robust_shift_neurons"])
        return {"shift": rng.integers(-n, n + 1, size=(self.layers, 2)).tolist(),
                "rot_deg": rng.uniform(-c["robust_rotation_deg"], c["robust_rotation_deg"], self.layers).tolist(),
                "dz_mm": rng.uniform(-c["robust_dz_mm"], c["robust_dz_mm"], self.layers + 1).tolist()}

    def kernel(self, i: int, dz_mm: float = 0.0) -> torch.Tensor:
        if dz_mm == 0.0:
            return getattr(self, f"H_{self.h_index[i]}")
        z = self.gaps_m[i] + dz_mm * 1e-3
        return torch.exp(1j * self.kz * z)

    # ------------------------------------------------------------------------------------------- layers
    def phase(self, i: int) -> torch.Tensor:
        phi = self.phase_max * torch.sigmoid(self.raw_phases[i])
        if self.quantize_levels:
            step = 2 * math.pi / self.quantize_levels
            phi = torch.round(phi / step) * step
        return phi

    def transmission(self, i: int, rot_deg: float = 0.0) -> torch.Tensor:
        phi = self.phase(i).repeat_interleave(self.over, 0).repeat_interleave(self.over, 1)
        t = torch.polar(torch.ones_like(phi), phi)
        if rot_deg:
            th = math.radians(rot_deg)
            theta = torch.tensor([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0]],
                                 dtype=phi.dtype, device=phi.device)[None]
            grid = F.affine_grid(theta, (1, 2, self.active_n, self.active_n), align_corners=False)
            ri = torch.stack([t.real, t.imag])[None]
            ri = F.grid_sample(ri, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            t = torch.complex(ri[0], ri[1])                          # plate and its aperture rotate together
        return t

    def modulate(self, field: torch.Tensor, i: int, shift=(0, 0), rot_deg: float = 0.0) -> torch.Tensor:
        r0 = self.left + int(shift[0]) * self.over
        c0 = self.left + int(shift[1]) * self.over
        r1, c1 = r0 + self.active_n, c0 + self.active_n
        active = field[:, r0:r1, c0:c1] * self.transmission(i, rot_deg)
        return F.pad(active, (c0, self.fft_n - c1, r0, self.fft_n - r1))   # outside the plate is opaque

    @staticmethod
    def propagate(field: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifft2(torch.fft.fft2(field) * h)

    # ------------------------------------------------------------------------------------------ forward
    def forward(self, field: torch.Tensor, perturb: dict | None = None) -> dict:
        p = perturb or {}
        shifts = p.get("shift", [(0, 0)] * self.layers)
        rots = p.get("rot_deg", [0.0] * self.layers)
        dzs = p.get("dz_mm", [0.0] * (self.layers + 1))
        field = self.propagate(field, self.kernel(0, dzs[0]))
        use_ckpt = self.training and torch.is_grad_enabled() and self.cfg.get("gradient_checkpointing", True)
        for i in range(self.layers):
            h = self.kernel(i + 1, dzs[i + 1])

            def segment(f, _raw, i=i, h=h):                         # _raw ties the checkpoint to the parameters
                return self.propagate(self.modulate(f, i, shifts[i], rots[i]), h)

            field = checkpoint(segment, field, self.raw_phases, use_reentrant=False) if use_ckpt \
                else segment(field, self.raw_phases)
        intensity = field.real.square() + field.imag.square()
        power = torch.stack([intensity[:, a:b, c:d].sum((-2, -1)) for a, b, c, d in self.det_boxes], 1)
        s = self.plane_start
        plane = intensity[:, s:s + self.plane_n, s:s + self.plane_n]
        o_pool = F.avg_pool2d(plane[:, None], self.pool_k)[:, 0] * self.pool_k ** 2
        return {"power": power, "o_pool": o_pool, "plane_power": plane.sum((-2, -1)),
                "total_power": intensity.sum((-2, -1))}

    # -------------------------------------------------------------------------------------------- export
    @torch.no_grad()
    def phases_numpy(self) -> np.ndarray:
        return torch.stack([self.phase(i) for i in range(self.layers)]).cpu().numpy()

    def describe(self) -> str:
        c = self.cfg
        return (f"{self.layers} layers x {self.neurons}^2 neurons, pitch {c['pitch_um']} um, lambda {c['wavelength_nm']} nm, "
                f"gaps {c['gaps_mm']} mm, FFT grid {self.fft_n}^2 (dx {self.dx * 1e6:.2f} um), canvas {self.canvas_n} "
                f"samples ({c['canvas_mm']} mm), detectors {self.det_side} samples ({c['detector_mm']} mm), "
                f"pool {self.pool}x{self.pool} (k={self.pool_k})")
