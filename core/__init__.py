# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""Pure Python / NumPy / PyTorch reference implementations for MD-Diffusion-Suite flagship algorithms."""

from .flagship import (
    clarity_guide,
    ht_scheduler_sigmas,
    noise_decay_sigmas,
    spectral_guardrail_post_step,
    confluence_blend_candidates,
)

__all__ = [
    "clarity_guide",
    "ht_scheduler_sigmas",
    "noise_decay_sigmas",
    "spectral_guardrail_post_step",
    "confluence_blend_candidates",
]
