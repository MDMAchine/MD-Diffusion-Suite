-- ============================================================================
-- SPDX-License-Identifier: GPL-3.0-or-later
-- Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
--
-- This program is free software: you can redistribute it and/or modify
-- it under the terms of the GNU General Public License as published by
-- the Free Software Foundation, either version 3 of the License, or
-- (at your option) any later version.
--
-- This program is distributed in the hope that it will be useful,
-- but WITHOUT ANY WARRANTY; without even the implied warranty of
-- MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
-- GNU General Public License for more details: https://www.gnu.org/licenses/
-- ============================================================================

-- MD Hyper Scheduler v1.0 — ART-RL Reparameterized Time + SpatialID
-- MDMAchine | A&E Concepts © 2026
--
-- Port of md_hyper_scheduler_core.py calculate_hyper_schedule() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Implements two complementary scheduling concepts:
--
--   1. ART-RL REPARAMETERIZATION (Eq 18):
--      Simulates the optimal local time-scaling policy μ*(t) learned by
--      ART-RL (Adaptive Reparameterized Time Reinforcement Learning).
--      t_clock^(1/warp) power curve warps the uniform time axis to focus
--      NFE (network function evaluations) where latent curvature is highest.
--
--      tau = t_clock^(1/warp)
--      warp = 1.0: linear (identity)
--      warp > 1.0: front-loaded (more steps at low t = high sigma)
--      warp < 1.0: back-loaded (more steps at high t = low sigma)
--
--   2. SpatialID PHASE GATING (Eq 8):
--      Three-phase diffusion awareness from the SpatialID paper:
--      Early (high sigma): Gaussian prior — structure formation
--      Mid:               Attention mask — semantic assembly
--      Late (low sigma):  Mask relaxation — detail refinement
--      Thresholds are mode-dependent. Phase is logged to console but does
--      not change the sigma values — it's informational/diagnostic.
--
-- PARAMS:
--   warp_factor — ART-RL exponent. 1=linear, >1=front-loaded, <1=back-loaded
--   phase_mode  — SpatialID threshold preset (logged to console)
-- ============================================================================

scheduler = {
    name        = "md_hyper",
    display     = "MD Hyper (ART-RL + SpatialID)",
    description = "ART-RL reparameterized time: t^(1/warp) power curve + SpatialID phase gating (diagnostic). Port of md_hyper_scheduler_core v1.0.",
    params      = {
        {
            key     = "warp_factor",
            type    = "slider",
            label   = "Warp Factor",
            default = 1.2,
            min     = 0.1,
            max     = 5.0,
            step    = 0.05,
            hint    = "ART-RL time exponent. 1.0=linear. >1=front-loaded (more steps at high sigma). <1=back-loaded.",
        },
        {
            key     = "phase_mode",
            type    = "select",
            label   = "Phase Mode",
            default = "Standard",
            options = {
                { value = "Standard",        label = "Standard (0.7 / 0.3)"        },
                { value = "Strict-Anchoring", label = "Strict-Anchoring (0.8 / 0.2)" },
                { value = "Relaxed-Fusion",   label = "Relaxed-Fusion (0.6 / 0.4)"  },
                { value = "Manual-Mid",       label = "Manual-Mid (1.0 / 0.0)"      },
            },
            hint = "SpatialID phase threshold preset. Informational only — does not change sigmas.",
        },
    },
}

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function apply_shift(t, shift)
    if math.abs(shift - 1.0) < EPSILON then return t end
    return shift * t / (1.0 + (shift - 1.0) * t)
end

-- SpatialID phase label (diagnostic, not used in sigma computation)
local function phase_label(tau, t_early, t_late)
    if tau > t_early then return "Early (Gaussian Prior)"
    elseif tau > t_late then return "Mid (Attention Mask)"
    else return "Late (Mask Relaxation)" end
end

function schedule(output, num_steps, shift)
    local warp = math.max(0.1, (params and params.warp_factor) or 1.2)
    local mode = (params and params.phase_mode) or "Standard"

    -- SpatialID thresholds (fraction of T=1.0)
    local t_early, t_late
    if     mode == "Strict-Anchoring" then t_early, t_late = 0.8, 0.2
    elseif mode == "Relaxed-Fusion"   then t_early, t_late = 0.6, 0.4
    elseif mode == "Manual-Mid"       then t_early, t_late = 1.0, 0.0
    else                                   t_early, t_late = 0.7, 0.3
    end

    -- ART-RL: t_clock^(1/warp) power curve, then flip to sigma space
    -- t_clock ∈ [0, 1], tau = t_clock^(1/warp) ∈ [0, 1]
    -- sigma = 1 - tau (descending)
    local inv_warp = 1.0 / warp

    -- Track phase distribution for console summary
    local phase_counts = { early=0, mid=0, late=0 }

    for i = 0, num_steps - 1 do
        local t_clock = i / num_steps  -- [0, 1)
        local tau     = math.pow(t_clock, inv_warp)
        local sigma   = clamp(1.0 - tau, 0.0, 1.0)

        -- SpatialID phase logging
        local ph = phase_label(tau, t_early, t_late)
        if ph:find("Early") then phase_counts.early = phase_counts.early + 1
        elseif ph:find("Mid") then phase_counts.mid = phase_counts.mid + 1
        else phase_counts.late = phase_counts.late + 1 end

        output[i] = apply_shift(sigma, shift)
    end

    -- Console diagnostic (visible in HOT-Step-CPP log)
    print(string.format("[MD Hyper] warp=%.2f mode=%s | Early:%d Mid:%d Late:%d",
        warp, mode, phase_counts.early, phase_counts.mid, phase_counts.late))
end
