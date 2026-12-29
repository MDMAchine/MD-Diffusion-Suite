# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""Flagship 3-runtime algorithms for MD-Diffusion-Suite (Python / NumPy / PyTorch)."""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

EPSILON = 1e-8


def _to_numpy(x: Any) -> Tuple[np.ndarray, bool, Any]:
    """Convert Tensor/array-like to float32 ndarray; remember if input was torch.Tensor."""
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32, copy=True), True, (x.device, x.dtype)
    return np.asarray(x, dtype=np.float32).copy(), False, None


def _restore_type(arr: np.ndarray, was_torch: bool, meta: Any) -> Any:
    if was_torch and torch is not None:
        device, dtype = meta
        return torch.from_numpy(arr).to(device=device, dtype=dtype)
    return arr


def clarity_guide(
    pred_cond: Any,
    pred_uncond: Any,
    guidance_scale: float = 3.0,
    strength: float = 0.15,
    hf_smooth: float = 0.25,
    spike_clamp: float = 2.5,
    orthogonal: bool = True,
    preserve_energy: float = 0.0,
) -> Any:
    """MD Clarity V1: post-CFG HF Laplacian smoothing, spike clamping, orthogonal projection."""
    cond, is_t, meta = _to_numpy(pred_cond)
    uncond, _, _ = _to_numpy(pred_uncond)
    if cond.shape != uncond.shape:
        raise ValueError(f"Shape mismatch: pred_cond {cond.shape} vs pred_uncond {uncond.shape}")

    cfg = uncond + float(guidance_scale) * (cond - uncond)
    flat_cfg = cfg.reshape(-1)
    cleaned = flat_cfg.copy()
    n = cleaned.size

    if hf_smooth > 0.0 and n >= 3:
        prev = np.empty_like(cleaned)
        nxt = np.empty_like(cleaned)
        prev[0] = cleaned[0]
        prev[1:] = cleaned[:-1]
        nxt[:-1] = cleaned[1:]
        nxt[-1] = cleaned[-1]
        smoothed = (prev + cleaned + nxt) / 3.0
        cleaned = cleaned * (1.0 - float(hf_smooth)) + smoothed * float(hf_smooth)

    if spike_clamp > 0.0 and n > 0:
        mean_abs = float(np.mean(np.abs(cleaned))) + EPSILON
        limit = mean_abs * float(spike_clamp)
        cleaned = np.clip(cleaned, -limit, limit)

    delta = cleaned - flat_cfg
    if orthogonal and n > 0:
        dot_do = float(np.dot(delta, flat_cfg))
        dot_oo = float(np.dot(flat_cfg, flat_cfg))
        dot_dd = float(np.dot(delta, delta))
        if dot_oo > EPSILON:
            delta = delta - (dot_do / dot_oo) * flat_cfg
            ortho_sq = float(np.dot(delta, delta))
            if ortho_sq > EPSILON:
                delta = delta * math.sqrt(dot_dd / ortho_sq)

    eff = max(0.0, min(1.0, float(strength))) * (1.0 - max(0.0, min(1.0, float(preserve_energy))))
    out = (flat_cfg + eff * delta).reshape(cfg.shape).astype(np.float32)
    return _restore_type(out, is_t, meta)


def ht_scheduler_sigmas(
    steps: int,
    kinetic_energy: float = 0.3,
    damping_friction: float = 2.2,
    critical_temp: float = 0.6,
    phase_intensity: float = 1.0,
    well_width: float = 0.25,
    density_floor: float = 0.1,
    shift: float = 1.0,
    auto_shift_ref: int = 0,
    uniformity_blend: float = 0.0,
    as_torch: bool = False,
) -> Any:
    """MD HT Scheduler v5.1: HAP + TPT thermodynamic additive density schedule."""
    if steps <= 0:
        raise ValueError("steps must be >= 1")
    if steps == 1:
        arr = np.array([1.0], dtype=np.float32)
        return torch.from_numpy(arr) if (as_torch and torch is not None) else arr

    grid = 256
    t = (np.arange(grid, dtype=np.float64) + 0.5) / grid
    sigma_g = 1.0 - t
    denom_hap = np.maximum(1e-6, (1.0 + kinetic_energy * t) * np.exp(-damping_friction * t))
    d_hap = 1.0 / denom_hap
    d_tpt = 1.0 / (np.abs(sigma_g - critical_temp) + max(1e-4, well_width))
    density = d_hap + phase_intensity * d_tpt + max(0.0, density_floor)

    cdf = np.zeros(grid + 1, dtype=np.float64)
    cdf[1:] = np.cumsum(density)
    cdf /= max(1e-12, float(cdf[-1]))

    u = np.arange(steps, dtype=np.float64) / float(steps)
    t_sampled = np.interp(u, cdf, np.linspace(0.0, 1.0, grid + 1))
    sigmas = np.clip(1.0 - t_sampled, 0.0, 1.0)

    if auto_shift_ref > 0 and steps > 1:
        eff_shift = max(0.5, min(8.0, (auto_shift_ref - 1.0) / (steps - 1.0)))
    else:
        eff_shift = max(0.1, min(10.0, float(shift)))

    if abs(eff_shift - 1.0) > 1e-6:
        sigmas = (eff_shift * sigmas) / (1.0 + (eff_shift - 1.0) * sigmas)

    if uniformity_blend > 0.0:
        w = max(0.0, min(1.0, float(uniformity_blend)))
        lin = 1.0 - np.arange(steps, dtype=np.float64) / float(steps)
        sigmas = (1.0 - w) * sigmas + w * lin

    sigmas[0] = 1.0
    out = sigmas.astype(np.float32)
    return torch.from_numpy(out) if (as_torch and torch is not None) else out


def noise_decay_sigmas(
    steps: int,
    algorithm: str = "polynomial",
    decay_exponent: float = 2.0,
    invert_curve: bool = False,
    smooth_window: int = 1,
    piecewise_p0: float = 1.0,
    piecewise_p1: float = 0.5,
    piecewise_p2: float = 0.0,
    as_torch: bool = False,
) -> Any:
    """MD Noise Decay V2: 6-algorithm decay curves with strict [1.0 -> 0.0] endpoints."""
    if steps <= 0:
        raise ValueError("steps must be >= 1")
    if steps == 1:
        arr = np.array([1.0], dtype=np.float32)
        return torch.from_numpy(arr) if (as_torch and torch is not None) else arr

    algo = algorithm.lower().strip()
    k = max(0.05, float(decay_exponent))

    def _eval(x: np.ndarray) -> np.ndarray:
        if algo == "polynomial":
            return np.power(1.0 - x, k)
        if algo == "sigmoidal":
            s0 = 1.0 / (1.0 + math.exp(-k * 0.5))
            s1 = 1.0 / (1.0 + math.exp(k * 0.5))
            sv = 1.0 / (1.0 + np.exp(k * (x - 0.5)))
            return (sv - s1) / max(1e-9, s0 - s1)
        if algo == "piecewise":
            return np.where(
                x <= 0.5,
                piecewise_p0 + (piecewise_p1 - piecewise_p0) * (x * 2.0),
                piecewise_p1 + (piecewise_p2 - piecewise_p1) * ((x - 0.5) * 2.0),
            )
        if algo == "fourier":
            return 0.5 * (1.0 + np.cos(math.pi * np.power(x, k)))
        if algo == "exponential":
            e1 = math.exp(-k)
            return (np.exp(-k * x) - e1) / max(1e-9, 1.0 - e1)
        if algo == "gaussian":
            g1 = math.exp(-k)
            return (np.exp(-k * x * x) - g1) / max(1e-9, 1.0 - g1)
        raise ValueError(f"Unsupported noise decay algorithm: {algorithm}")

    x = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
    y = 1.0 - _eval(1.0 - x) if invert_curve else _eval(x)
    y = np.clip(y, 0.0, 1.0)

    if smooth_window > 1:
        half = int(smooth_window) // 2
        smoothed = np.empty_like(y)
        for i in range(steps + 1):
            lo = max(0, i - half)
            hi = min(steps + 1, i + half + 1)
            smoothed[i] = float(np.mean(y[lo:hi]))
        y = smoothed

    y[0] = 1.0
    y[-1] = 0.0
    out = y[:steps].astype(np.float32)
    return torch.from_numpy(out) if (as_torch and torch is not None) else out


def spectral_guardrail_post_step(
    latent: Any,
    prev_latent: Any = None,
    ref_hf_energy: float = 0.0,
    layer1_enabled: bool = True,
    entropy_sensitivity: float = 0.8,
    entropy_floor: float = 0.5,
    entropy_warning: float = 5.0,
    aos_strength: float = 0.5,
    layer2_enabled: bool = False,
    spectral_threshold: float = 0.3,
) -> Tuple[Any, float]:
    """MD Spectral Guardrail: Layer 1 entropy + AOS clamping and Layer 2 spectral divergence."""
    x, is_t, meta = _to_numpy(latent)
    flat = x.reshape(-1)
    scale = 1.0

    if layer1_enabled and flat.size > 0:
        lo, hi = float(np.min(flat)), float(np.max(flat))
        if hi - lo > EPSILON:
            hist, _ = np.histogram(flat, bins=32, range=(lo, hi))
            probs = hist[hist > 0].astype(np.float64) / float(flat.size)
            ent = float(-np.sum(probs * np.log2(probs)))
        else:
            ent = 0.0

        ent_scale = 1.0
        if ent < entropy_warning and entropy_sensitivity > 0.0:
            deficit = max(0.0, min(1.0, (entropy_warning - ent) / max(1e-6, entropy_warning)))
            ent_scale = 1.0 - deficit * entropy_sensitivity * (1.0 - entropy_floor)

        aos_scale = 1.0
        if prev_latent is not None and aos_strength > 0.0:
            prev_arr, _, _ = _to_numpy(prev_latent)
            pflat = prev_arr.reshape(-1)
            denom = float(np.linalg.norm(flat) * np.linalg.norm(pflat))
            if denom > 1e-12:
                cos_a = max(-1.0, min(1.0, float(np.dot(flat, pflat)) / denom))
                deg = math.degrees(math.acos(cos_a))
                if deg > 45.0:
                    excess = max(0.0, min(1.0, (deg - 45.0) / 135.0))
                    aos_scale = 1.0 - excess * aos_strength * 0.5
        scale = min(ent_scale, aos_scale)

    if layer2_enabled and ref_hf_energy > 1e-8 and flat.size >= 3:
        d2 = flat[:-2] - 2.0 * flat[1:-1] + flat[2:]
        cur_hf = float(np.sqrt(np.mean(d2 * d2)))
        div = abs(cur_hf - ref_hf_energy) / ref_hf_energy
        if div > spectral_threshold:
            nudge = max(0.5, min(1.0, 1.0 - 0.25 * (div - spectral_threshold)))
            scale = min(scale, nudge)

    out = (x * float(scale)).astype(np.float32)
    return _restore_type(out, is_t, meta), float(scale)


def confluence_blend_candidates(
    storm_cand: Any,
    anchor_cand: Any,
    sigma: float = 0.5,
    inertia_mag: float = 0.35,
    mix_amount: float = 50.0,
    disagreement_mode: str = "adaptive",
    damp_strength: float = 0.4,
    chaos_strength: float = 0.3,
    inertia_influence: float = 0.7,
    inertia_gate_low: float = 0.15,
    inertia_gate_high: float = 0.60,
) -> Tuple[Any, float]:
    """MD Confluence V5b: disagreement- and inertia-modulated STORM/Anchor latent blend."""
    s_arr, is_t, meta = _to_numpy(storm_cand)
    a_arr, _, _ = _to_numpy(anchor_cand)
    if s_arr.shape != a_arr.shape:
        raise ValueError(f"Shape mismatch: storm_cand {s_arr.shape} vs anchor_cand {a_arr.shape}")

    diff_sq = float(np.sum((a_arr - s_arr) ** 2))
    ref_sq = max(1e-12, float(np.sum(s_arr ** 2)))
    disagreement = math.tanh(math.sqrt(diff_sq / ref_sq))

    w = max(0.0, min(1.0, float(mix_amount) / 100.0))
    if inertia_gate_high <= inertia_gate_low:
        gate = 1.0 if inertia_mag >= inertia_gate_high else 0.0
    else:
        t = max(0.0, min(1.0, (inertia_mag - inertia_gate_low) / (inertia_gate_high - inertia_gate_low)))
        gate = t * t * (3.0 - 2.0 * t)
    w = w * (1.0 - inertia_influence + inertia_influence * gate)

    mode = disagreement_mode.lower().strip()
    if mode == "damp":
        w = w + (0.5 - w) * disagreement * damp_strength
    elif mode == "amplify":
        direction = 1.0 if w >= 0.5 else -1.0
        w = max(0.0, min(1.0, w + direction * disagreement * chaos_strength * 0.5))
    else:
        if sigma >= 0.5:
            w = w + (0.5 - w) * disagreement * damp_strength
        else:
            direction = 1.0 if w >= 0.5 else -1.0
            w = max(0.0, min(1.0, w + direction * disagreement * chaos_strength * 0.5))

    out = ((1.0 - w) * s_arr + w * a_arr).astype(np.float32)
    return _restore_type(out, is_t, meta), float(w)
