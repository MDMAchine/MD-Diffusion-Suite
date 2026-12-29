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

-- MD PMG Guidance v1.7 — Perceptual Manifold Guidance
-- MDMAchine | A&E Concepts © 2026
--
-- Port of pmg_guider_core.py calculate_pmg_rectification() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Rectifies the guided output to prevent high-CFG burnout. As CFG scale
--   increases, the guidance can push the latent toward overdriven, oversaturated
--   regions. PMG counteracts this by:
--
--   1. LOG-NORMAL GLIDE PATH (adaptive mode):
--      Strength scales with sigma on a log-normal curve — full strength at
--      high sigma (heavy guidance needed), fades out at low sigma (don't
--      interfere with crystallizing detail).
--      normalized = (log(sigma) - log(min)) / (log(max) - log(min))
--      current_strength = strength * normalized^glide_power
--
--   2. STATISTICAL RECTIFICATION:
--      Computes per-channel mean, centers the signal, scales the centered
--      component down by 1/(1 + strength * scale_factor). This gently
--      compresses the dynamic range without destroying direction.
--      scale_factor = 0.1
--
--   3. BLEND:
--      alpha = min(current_strength * 0.2, 1.0)
--      final = (1-alpha) * original + alpha * rectified
--
--   This is applied ON TOP of APG (per HOT-Step-CPP guidance contract).
--   The result is APG-guided output with PMG burnout prevention.
--
-- PARAMS:
--   strength    — rectification intensity. 0=off, 1.0=standard, 5.0=aggressive
--   adaptive    — enable log-normal sigma glide path
--   glide_power — steepness of glide falloff at low sigma
-- ============================================================================

guidance = {
    name        = "md_pmg",
    display     = "MD PMG (Perceptual Manifold Guidance)",
    description = "Statistical rectification with log-normal sigma glide path. Prevents high-CFG burnout by gently compressing overdriven latent distributions. Port of pmg_guider_core v1.7.",
    params      = {
        {
            key     = "strength",
            type    = "slider",
            label   = "Strength",
            default = 1.0,
            min     = 0.0,
            max     = 5.0,
            step    = 0.1,
            hint    = "Rectification intensity. 0=off, 1.0=standard, 5.0=aggressive. Start at 1.0.",
        },
        {
            key     = "adaptive",
            type    = "toggle",
            label   = "Adaptive (Log-Normal Glide)",
            default = true,
            hint    = "Scale strength with sigma log-normally. Full at high sigma, fades at low sigma.",
        },
        {
            key     = "glide_power",
            type    = "slider",
            label   = "Glide Power",
            default = 1.0,
            min     = 0.1,
            max     = 3.0,
            step    = 0.1,
            hint    = "Falloff steepness at low sigma. Higher=faster fade. 1.0=linear in log-sigma.",
            visible_when = { key = "adaptive", equals = true },
        },
    },
}

local EPSILON          = 1e-6
local SCALE_FACTOR_BASE = 0.1
local BLEND_ALPHA_LIMIT = 0.2

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n          = Oc * T
    local strength   = (params and params.strength)    or 1.0
    local adaptive   = (params and params.adaptive)    or true
    local glide_pow  = (params and params.glide_power) or 1.0

    -- Base APG (mandatory)
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    if strength <= 0.0 then return end

    -- Current sigma
    local sigma = t_curr or 0.5

    -- Compute effective strength via log-normal glide
    local cur_strength = strength
    if adaptive then
        local sigma_val = math.max(sigma, 1e-5)
        local log_s   = math.log(sigma_val)
        local log_min = math.log(0.004)   -- ~sigma_min in flow-matching
        local log_max = math.log(1.0)     -- sigma_max in HOT-Step-CPP
        local normalized = (log_s - log_min) / (log_max - log_min + EPSILON)
        normalized = clamp(normalized, 0.0, 1.0)
        cur_strength = strength * (normalized ^ glide_pow)
    end

    if cur_strength <= 0.0 then return end

    -- Statistical rectification on result (APG output)
    -- Compute per-channel mean (treating T dimension as spatial)
    -- For flat [Oc*T] array: compute global mean (approximation of per-channel)
    local mean = 0.0
    for i = 0, n - 1 do mean = mean + result[i] end
    mean = mean / n

    -- Scale factor: compress centered component
    local scale_factor = 1.0 / (1.0 + cur_strength * SCALE_FACTOR_BASE)

    -- Rectified: mean + centered * scale_factor
    -- Blend alpha
    local alpha = clamp(cur_strength * BLEND_ALPHA_LIMIT, 0.0, 1.0)
    local one_minus_alpha = 1.0 - alpha

    for i = 0, n - 1 do
        local centered    = result[i] - mean
        local rectified_i = mean + centered * scale_factor
        result[i] = one_minus_alpha * result[i] + alpha * rectified_i
    end
end
