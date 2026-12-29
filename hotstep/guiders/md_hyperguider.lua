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

-- MD HyperGuider Guidance v1.0 — APG + Perceptual Metric Sharpness Gate
-- MDMAchine | A&E Concepts © 2026
--
-- Port of hyperguider_core.py APG projection + PMGMetrics to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   APG orthogonal projection (same math as md_apg.lua) PLUS a perceptual
--   sharpness gate that modulates guidance strength based on the output's
--   total variation (TV) and RMS contrast.
--
--   1. APG PROJECTION (decoupled from class for compatibility):
--      Same orthogonal/parallel decomposition as md_apg.
--
--   2. TV SHARPNESS (1D audio path from Python):
--      TV = mean(|x[t+1] - x[t]|) per channel, averaged across channels.
--      This measures temporal edge density (transient content).
--      Python already handles [B,C,L] as 1D — no adaptation needed.
--
--   3. RMS CONTRAST:
--      std(result) across all elements. Low contrast = flat/dead output.
--
--   4. SHARPNESS GATE:
--      If TV drops below tv_floor, boost guidance to push harder.
--      If contrast drops below contrast_floor, boost to prevent collapse.
--      boost = 1.0 + gate_strength * max(tv_deficit, contrast_deficit)
--
-- PARAMS:
--   eta             — APG parallel bleed-through
--   momentum        — APG EMA momentum
--   tv_floor        — minimum TV sharpness before gate fires
--   contrast_floor  — minimum RMS contrast before gate fires
--   gate_strength   — how much to boost guidance when gate fires
-- ============================================================================

guidance = {
    name        = "md_hyperguider",
    display     = "MD HyperGuider (APG + Sharpness Gate)",
    description = "APG orthogonal projection + perceptual TV sharpness / RMS contrast gating. Boosts guidance when output goes flat. Port of hyperguider_core v1.0.",
    params      = {
        {
            key     = "eta",
            type    = "slider",
            label   = "Eta (Parallel Bleed)",
            default = 0.0,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "APG parallel component. 0=pure orthogonal, 0.3=soft bleed, 1=standard CFG.",
        },
        {
            key     = "momentum",
            type    = "slider",
            label   = "Momentum",
            default = -0.5,
            min     = -1.0,
            max     = 0.0,
            step    = 0.05,
            hint    = "APG EMA momentum. 0=off, -0.5=moderate damping.",
        },
        {
            key     = "tv_floor",
            type    = "slider",
            label   = "TV Floor",
            default = 0.01,
            min     = 0.001,
            max     = 0.1,
            step    = 0.001,
            hint    = "Minimum total variation before sharpness gate fires. 0.01=standard.",
        },
        {
            key     = "contrast_floor",
            type    = "slider",
            label   = "Contrast Floor",
            default = 0.1,
            min     = 0.01,
            max     = 1.0,
            step    = 0.01,
            hint    = "Minimum RMS contrast before gate fires. 0.1=standard.",
        },
        {
            key     = "gate_strength",
            type    = "slider",
            label   = "Gate Strength",
            default = 0.5,
            min     = 0.0,
            max     = 2.0,
            step    = 0.1,
            hint    = "Boost multiplier when sharpness/contrast gate fires. 0.5=moderate.",
        },
    },
}

-- ── State ────────────────────────────────────────────────────────────────────

local _momentum_avg = nil
local _last_n       = 0
local EPSILON       = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- TV sharpness: mean |x[t+1] - x[t]| per channel, averaged
local function compute_tv(arr, n, Oc, T)
    if T < 2 then return 0.0 end
    local total_tv = 0.0
    for ch = 0, Oc - 1 do
        local base = ch * T
        local ch_tv = 0.0
        for ti = 0, T - 2 do
            ch_tv = ch_tv + math.abs(arr[base + ti + 1] - arr[base + ti])
        end
        total_tv = total_tv + ch_tv / (T - 1)
    end
    return total_tv / Oc
end

-- RMS contrast: std across all elements
local function compute_contrast(arr, n)
    local mean = 0.0
    for i = 0, n - 1 do mean = mean + arr[i] end
    mean = mean / n
    local var = 0.0
    for i = 0, n - 1 do
        local d = arr[i] - mean
        var = var + d * d
    end
    return math.sqrt(var / n + EPSILON)
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n      = Oc * T
    local eta    = (params and params.eta)            or 0.0
    local mom    = (params and params.momentum)       or -0.5
    local tv_fl  = (params and params.tv_floor)       or 0.01
    local ct_fl  = (params and params.contrast_floor) or 0.1
    local gate   = (params and params.gate_strength)  or 0.5

    -- Reset on new generation
    if n ~= _last_n then
        _momentum_avg = nil
        _last_n = n
    end

    -- Compute diff
    local diff = {}
    for i = 0, n - 1 do diff[i] = pred_cond[i] - pred_uncond[i] end

    -- Momentum EMA
    if mom ~= 0.0 then
        if _momentum_avg == nil then
            _momentum_avg = {}
            for i = 0, n - 1 do _momentum_avg[i] = diff[i] end
        else
            for i = 0, n - 1 do
                _momentum_avg[i] = diff[i] + mom * _momentum_avg[i]
            end
            for i = 0, n - 1 do diff[i] = _momentum_avg[i] end
        end
    end

    -- APG: orthogonal/parallel decomposition
    local dot_dc = 0.0
    local dot_cc = 0.0
    for i = 0, n - 1 do
        dot_dc = dot_dc + diff[i] * pred_cond[i]
        dot_cc = dot_cc + pred_cond[i] * pred_cond[i]
    end
    dot_cc = dot_cc + EPSILON
    local proj_scale = dot_dc / dot_cc

    local eff_scale = guidance_scale - 1.0

    for i = 0, n - 1 do
        local parallel = proj_scale * pred_cond[i]
        local orthogonal = diff[i] - parallel
        local update = orthogonal + eta * parallel
        result[i] = pred_cond[i] + eff_scale * update
    end

    -- Perceptual gate: compute TV and contrast on result
    local tv_arr = {}
    for i = 0, n - 1 do tv_arr[i] = result[i] end
    local tv = compute_tv(tv_arr, n, Oc, T)
    local contrast = compute_contrast(tv_arr, n)

    -- Gate: boost if below floors
    local tv_deficit = clamp((tv_fl - tv) / (tv_fl + EPSILON), 0.0, 1.0)
    local ct_deficit = clamp((ct_fl - contrast) / (ct_fl + EPSILON), 0.0, 1.0)
    local deficit = math.max(tv_deficit, ct_deficit)

    if deficit > 0.0 and gate > 0.0 then
        local boost = 1.0 + gate * deficit
        for i = 0, n - 1 do
            local vel = result[i] - pred_uncond[i]
            result[i] = pred_uncond[i] + vel * boost
        end
    end
end
