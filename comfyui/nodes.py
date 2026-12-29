# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""ComfyUI node wrappers for MD-Diffusion-Suite 3-runtime flagship highlights."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from core.flagship import (
    clarity_guide,
    confluence_blend_candidates,
    ht_scheduler_sigmas,
    noise_decay_sigmas,
    spectral_guardrail_post_step,
)


class MDClarityGuiderNode:
    """ComfyUI wrapper for MD Clarity V1 post-CFG cleanup guidance."""

    CATEGORY = "MD-Diffusion-Suite/Guiders"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("guided_latent",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "pred_cond": ("LATENT",),
                "pred_uncond": ("LATENT",),
                "guidance_scale": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "strength": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.5, "step": 0.01}),
                "hf_smooth": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "spike_clamp": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 6.0, "step": 0.25}),
                "orthogonal": ("BOOLEAN", {"default": True}),
                "preserve_energy": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.05}),
            }
        }

    def apply(
        self,
        pred_cond: Dict[str, Any],
        pred_uncond: Dict[str, Any],
        guidance_scale: float = 3.0,
        strength: float = 0.15,
        hf_smooth: float = 0.25,
        spike_clamp: float = 2.5,
        orthogonal: bool = True,
        preserve_energy: float = 0.0,
    ) -> Tuple[Dict[str, Any]]:
        out = clarity_guide(
            pred_cond["samples"],
            pred_uncond["samples"],
            guidance_scale=guidance_scale,
            strength=strength,
            hf_smooth=hf_smooth,
            spike_clamp=spike_clamp,
            orthogonal=orthogonal,
            preserve_energy=preserve_energy,
        )
        return ({"samples": out},)


class MDHTSchedulerNode:
    """ComfyUI wrapper for MD HT Scheduler v5.1 (HAP + TPT)."""

    CATEGORY = "MD-Diffusion-Suite/Schedulers"
    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "steps": ("INT", {"default": 30, "min": 1, "max": 200, "step": 1}),
                "kinetic_energy": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 3.0, "step": 0.05}),
                "damping_friction": ("FLOAT", {"default": 2.2, "min": 0.0, "max": 6.0, "step": 0.1}),
                "critical_temp": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 0.95, "step": 0.05}),
                "phase_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1}),
                "well_width": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.5, "step": 0.05}),
                "density_floor": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05}),
                "shift": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 8.0, "step": 0.1}),
                "auto_shift_ref": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "uniformity_blend": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def get_sigmas(
        self,
        steps: int = 30,
        kinetic_energy: float = 0.3,
        damping_friction: float = 2.2,
        critical_temp: float = 0.6,
        phase_intensity: float = 1.0,
        well_width: float = 0.25,
        density_floor: float = 0.1,
        shift: float = 1.0,
        auto_shift_ref: int = 0,
        uniformity_blend: float = 0.0,
    ) -> Tuple[Any]:
        sigmas = ht_scheduler_sigmas(
            steps=steps,
            kinetic_energy=kinetic_energy,
            damping_friction=damping_friction,
            critical_temp=critical_temp,
            phase_intensity=phase_intensity,
            well_width=well_width,
            density_floor=density_floor,
            shift=shift,
            auto_shift_ref=auto_shift_ref,
            uniformity_blend=uniformity_blend,
            as_torch=True,
        )
        return (sigmas,)


class MDNoiseDecaySchedulerNode:
    """ComfyUI wrapper for MD Noise Decay V2 (6-algorithm scheduler)."""

    CATEGORY = "MD-Diffusion-Suite/Schedulers"
    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "steps": ("INT", {"default": 30, "min": 1, "max": 200, "step": 1}),
                "algorithm": (["polynomial", "sigmoidal", "piecewise", "fourier", "exponential", "gaussian"],),
                "decay_exponent": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 8.0, "step": 0.1}),
                "invert_curve": ("BOOLEAN", {"default": False}),
                "smooth_window": ("INT", {"default": 1, "min": 1, "max": 9, "step": 1}),
            }
        }

    def get_sigmas(
        self,
        steps: int = 30,
        algorithm: str = "polynomial",
        decay_exponent: float = 2.0,
        invert_curve: bool = False,
        smooth_window: int = 1,
    ) -> Tuple[Any]:
        sigmas = noise_decay_sigmas(
            steps=steps,
            algorithm=algorithm,
            decay_exponent=decay_exponent,
            invert_curve=invert_curve,
            smooth_window=smooth_window,
            as_torch=True,
        )
        return (sigmas,)


class MDSpectralGuardrailNode:
    """ComfyUI wrapper for MD Spectral Guardrail (Entropy + AOS + Divergence)."""

    CATEGORY = "MD-Diffusion-Suite/Guiders"
    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("guarded_latent", "applied_scale")
    FUNCTION = "guard"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "latent": ("LATENT",),
                "layer1_enabled": ("BOOLEAN", {"default": True}),
                "entropy_sensitivity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
                "entropy_floor": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05}),
                "entropy_warning": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.5}),
                "aos_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "layer2_enabled": ("BOOLEAN", {"default": False}),
                "spectral_threshold": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "prev_latent": ("LATENT",),
                "ref_hf_energy": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.01}),
            },
        }

    def guard(
        self,
        latent: Dict[str, Any],
        layer1_enabled: bool = True,
        entropy_sensitivity: float = 0.8,
        entropy_floor: float = 0.5,
        entropy_warning: float = 5.0,
        aos_strength: float = 0.5,
        layer2_enabled: bool = False,
        spectral_threshold: float = 0.3,
        prev_latent: Dict[str, Any] | None = None,
        ref_hf_energy: float = 0.0,
    ) -> Tuple[Dict[str, Any], float]:
        out, scale = spectral_guardrail_post_step(
            latent["samples"],
            prev_latent=prev_latent["samples"] if prev_latent is not None else None,
            ref_hf_energy=ref_hf_energy,
            layer1_enabled=layer1_enabled,
            entropy_sensitivity=entropy_sensitivity,
            entropy_floor=entropy_floor,
            entropy_warning=entropy_warning,
            aos_strength=aos_strength,
            layer2_enabled=layer2_enabled,
            spectral_threshold=spectral_threshold,
        )
        return ({"samples": out}, scale)


class MDConfluenceBlendNode:
    """ComfyUI wrapper for MD Confluence V5b STORM/Anchor candidate blender."""

    CATEGORY = "MD-Diffusion-Suite/Solvers"
    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("blended_latent", "effective_mix")
    FUNCTION = "blend"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "storm_cand": ("LATENT",),
                "anchor_cand": ("LATENT",),
                "sigma": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "inertia_mag": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mix_amount": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "disagreement_mode": (["adaptive", "damp", "amplify"],),
                "damp_strength": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05}),
                "chaos_strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05}),
                "inertia_influence": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def blend(
        self,
        storm_cand: Dict[str, Any],
        anchor_cand: Dict[str, Any],
        sigma: float = 0.5,
        inertia_mag: float = 0.35,
        mix_amount: float = 50.0,
        disagreement_mode: str = "adaptive",
        damp_strength: float = 0.4,
        chaos_strength: float = 0.3,
        inertia_influence: float = 0.7,
    ) -> Tuple[Dict[str, Any], float]:
        out, eff_mix = confluence_blend_candidates(
            storm_cand["samples"],
            anchor_cand["samples"],
            sigma=sigma,
            inertia_mag=inertia_mag,
            mix_amount=mix_amount,
            disagreement_mode=disagreement_mode,
            damp_strength=damp_strength,
            chaos_strength=chaos_strength,
            inertia_influence=inertia_influence,
        )
        return ({"samples": out}, eff_mix)


NODE_CLASS_MAPPINGS = {
    "MDClarityGuider": MDClarityGuiderNode,
    "MDHTScheduler": MDHTSchedulerNode,
    "MDNoiseDecayScheduler": MDNoiseDecaySchedulerNode,
    "MDSpectralGuardrail": MDSpectralGuardrailNode,
    "MDConfluenceBlend": MDConfluenceBlendNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MDClarityGuider": "MD Clarity V1 (Post-CFG Guider)",
    "MDHTScheduler": "MD HT Scheduler v5.1 (HAP+TPT)",
    "MDNoiseDecayScheduler": "MD Noise Decay V2 (6-Algorithm)",
    "MDSpectralGuardrail": "MD Spectral Guardrail (Entropy+AOS)",
    "MDConfluenceBlend": "MD Confluence V5b (STORM/Anchor Blend)",
}
