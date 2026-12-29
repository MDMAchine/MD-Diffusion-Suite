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

-- MD Manifold Guardian Guidance v1.0 — Support Clamp + Entropy Brake
-- MDMAchine | A&E Concepts © 2026
--
-- Port of manifold_guardian_core.py to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Two independent protection systems that prevent the guided output from
--   escaping the valid latent manifold:
--
--   1. SUPPORT CLAMP (calculate_support_clamp):
--      Scale-invariant soft clamping. Centers the output around its mean,
--      computes std, then applies tanh(centered / (threshold * std)) * limit.
--      This adapts to the latent's own scale — no hardcoded ±4.0 needed.
--      The clamped output preserves the distribution shape while preventing
--      extreme outliers. Applied to the guided result in guide().
--
--   2. ENTROPY BRAKE (calculate_entropy_brake):
--      Monitors the L2 norm ratio between guidance vector (cond - uncond) and
--      the unconditional prediction. When the ratio exceeds a threshold
--      (ENTROPY_THRESHOLD_RATIO = 3.0), the effective CFG scale is dampened
--      via tanh to prevent runaway guidance. Applied in guide().
--
-- PARAMS:
--   support_threshold — std multiplier for soft clamp. 2.0=tight, 4.0=loose.
--   entropy_damping   — brake aggressiveness when entropy spikes. 0=off, 1=full.
--   clamp_enabled     — toggle support clamp
--   brake_enabled     — toggle entropy brake
-- ============================================================================

guidance = {
    name        = "md_manifold_guardian",
    display     = "MD Manifold Guardian (Support + Brake)",
    description = "Two-layer manifold protection: scale-invariant tanh soft-clamp + entropy-based CFG dampener. Prevents guidance escape. Port of manifold_guardian_core v1.0.",
    params      = {
        {
            key     = "clamp_enabled",
            type    = "toggle",
            label   = "Support Clamp",
            default = true,
            hint    = "Scale-invariant tanh soft clamping. Adapts to latent's own distribution scale.",
        },
        {
            key     = "support_threshold",
            type    = "slider",
            label   = "Clamp Threshold",
            default = 3.0,
            min     = 1.0,
            max     = 6.0,
            step    = 0.25,
            hint    = "Std multiplier for soft clamp limit. 2.0=tight, 3.0=standard, 5.0=loose.",
            visible_when = { key = "clamp_enabled", equals = true },
        },
        {
            key     = "brake_enabled",
            type    = "toggle",
            label   = "Entropy Brake",
            default = true,
            hint    = "Dampen CFG when guidance vector L2 norm spikes relative to uncond prediction.",
        },
        {
            key     = "entropy_damping",
            type    = "slider",
            label   = "Brake Damping",
            default = 0.5,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "How aggressively to dampen CFG on entropy spike. 0=off, 0.5=moderate, 1=full brake.",
            visible_when = { key = "brake_enabled", equals = true },
        },
    },
}

local EPSILON        = 1e-6
local ENTROPY_RATIO  = 3.0   -- CONST_ENTROPY_THRESHOLD_RATIO from Python
local MIN_DAMPENER   = 0.2   -- never reduce CFG below 20%
local MAX_DAMPENER   = 1.5

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n         = Oc * T
    local clamp_on  = (params and params.clamp_enabled)
    if clamp_on == nil then clamp_on = true end
    local sup_thr   = (params and params.support_threshold) or 3.0
    local brake_on  = (params and params.brake_enabled)
    if brake_on == nil then brake_on = true end
    local ent_damp  = (params and params.entropy_damping)   or 0.5

    -- 1. ENTROPY BRAKE — compute dampened scale BEFORE guidance
    local eff_scale = guidance_scale
    if brake_on and ent_damp > 0.0 then
        -- L2 norm of guidance vector and uncond
        local guide_norm_sq = 0.0
        local uncond_norm_sq = 0.0
        for i = 0, n - 1 do
            local g = pred_cond[i] - pred_uncond[i]
            guide_norm_sq = guide_norm_sq + g * g
            uncond_norm_sq = uncond_norm_sq + pred_uncond[i] * pred_uncond[i]
        end
        local guide_norm = math.sqrt(guide_norm_sq + EPSILON)
        local uncond_norm = math.sqrt(uncond_norm_sq + EPSILON)
        local ratio = guide_norm / uncond_norm
        local deviation = ratio / ENTROPY_RATIO

        local dampener = 1.0
        if deviation > 1.0 then
            local reduction = ent_damp * math.tanh(deviation - 1.0)
            dampener = 1.0 - reduction
        end
        dampener = clamp(dampener, MIN_DAMPENER, MAX_DAMPENER)
        eff_scale = guidance_scale * dampener
    end

    -- Apply guidance with (potentially dampened) scale
    for i = 0, n - 1 do
        local vel = pred_cond[i] - pred_uncond[i]
        result[i] = pred_uncond[i] + vel * eff_scale
    end

    -- 2. SUPPORT CLAMP — scale-invariant tanh soft clamping
    if clamp_on then
        -- Compute mean and std of result
        local mean = 0.0
        for i = 0, n - 1 do mean = mean + result[i] end
        mean = mean / n

        local var = 0.0
        for i = 0, n - 1 do
            local d = result[i] - mean
            var = var + d * d
        end
        local std = math.sqrt(var / n + EPSILON)
        if std < EPSILON then std = 1.0 end

        local limit = sup_thr * std
        for i = 0, n - 1 do
            local centered = result[i] - mean
            local clamped  = math.tanh(centered / limit) * limit
            result[i] = mean + clamped
        end
    end
end
