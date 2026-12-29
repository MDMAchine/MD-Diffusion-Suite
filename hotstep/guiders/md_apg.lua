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

-- MD APG Guidance v3.3 — Adaptive Projected Guidance
-- MDMAchine | A&E Concepts © 2026
--
-- Port of pingpong_trilogy_core.py apg_guidance() + MomentumBuffer to
-- HOT-Step-CPP Lua guidance plugin.
--
-- WHAT THIS DOES:
--   Standard CFG:   out = uncond + scale * (cond - uncond)
--   APG decomposes the diff (cond - uncond) into:
--     - parallel component:    projection of diff ONTO cond
--     - orthogonal component:  diff minus parallel
--   Then reconstructs: out = cond + (scale - 1) * (orthogonal + eta * parallel)
--
--   This removes the "oversaturation" artifact of high CFG by stripping the
--   component that pushes in the same direction as cond (which compounds the
--   existing signal) and keeping only the steering component (orthogonal).
--
--   MOMENTUM BUFFER:
--   Maintains an EMA of the (cond - uncond) diff across steps. The EMA
--   feeds back into the diff, providing a restoring force that prevents
--   guidance drift over long trajectories. Momentum is typically negative
--   (-0.5 to -0.75) so it damps runaway guidance directions.
--
--   NORM THRESHOLD:
--   Clips the L2 norm of the diff before projection to prevent blow-up
--   at very high guidance scales. Proportional clipping preserves direction.
--
-- PARAMS:
--   eta            — parallel bleed-through (0=pure orthogonal, 0.3=soft)
--   momentum       — EMA coefficient (-0.75=strong damp, 0=off)
--   norm_threshold — diff norm clip (0=off, 1-5=active)
--   warmup_steps   — linear guidance ramp from 1→scale over N steps
-- ============================================================================

guidance = {
    name        = "md_apg",
    display     = "MD APG (Adaptive Projected Guidance)",
    description = "APG: decomposes cond-uncond diff into orthogonal/parallel, eliminates oversaturation. Momentum buffer + norm threshold. Port of pingpong_trilogy v3.3.",
    params      = {
        {
            key     = "eta",
            type    = "slider",
            label   = "Eta (Parallel Bleed)",
            default = 0.0,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "0=pure orthogonal guidance (no parallel). 0.3=soft parallel bleed. 1=standard CFG geometry.",
        },
        {
            key     = "momentum",
            type    = "slider",
            label   = "Momentum",
            default = -0.5,
            min     = -1.0,
            max     = 0.0,
            step    = 0.05,
            hint    = "EMA momentum across steps. 0=off, -0.5=moderate damping, -0.75=strong. Prevents guidance drift.",
        },
        {
            key     = "norm_threshold",
            type    = "slider",
            label   = "Norm Threshold",
            default = 0.0,
            min     = 0.0,
            max     = 10.0,
            step    = 0.25,
            hint    = "L2 norm clip on diff. 0=off. 1-3=active. Prevents blow-up at high guidance scales.",
        },
        {
            key     = "warmup_steps",
            type    = "slider",
            label   = "Warmup Steps",
            default = 0,
            min     = 0,
            max     = 8,
            step    = 1,
            hint    = "Linearly ramp guidance from 1→scale over N steps. 0=instant. Reduces early-step shock.",
        },
    },
}

-- ── State (persists across steps within one generation) ──────────────────────

local _momentum_avg = nil   -- FloatArray-like as Lua table after first step
local _last_n       = 0     -- track size so we reset on new generation

-- ── Helpers ──────────────────────────────────────────────────────────────────

local EPSILON = 1e-8

local function dot_product(a, b, n)
    local s = 0.0
    for i = 0, n - 1 do s = s + a[i] * b[i] end
    return s
end

local function norm_sq(a, n)
    return dot_product(a, a, n)
end

local function l2_norm(a, n)
    return math.sqrt(norm_sq(a, n))
end

-- ── Required guide() function ─────────────────────────────────────────────────

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold_ui)
    local n   = Oc * T
    local eta = (params and params.eta)            or 0.0
    local mom = (params and params.momentum)       or -0.5
    local nth = (params and params.norm_threshold) or 0.0
    local wu  = math.floor((params and params.warmup_steps) or 0)

    -- Reset momentum on new generation (n changed or first call)
    if n ~= _last_n then
        _momentum_avg = nil
        _last_n = n
    end

    -- Effective guidance scale with warmup ramp
    local eff_scale = guidance_scale
    if wu > 0 and (step_idx or 0) < wu then
        local progress = (step_idx or 0) / wu
        eff_scale = 1.0 + (guidance_scale - 1.0) * progress
    end

    -- Compute diff = cond - uncond (as Lua table for manipulation)
    local diff = {}
    for i = 0, n - 1 do
        diff[i] = pred_cond[i] - pred_uncond[i]
    end

    -- Norm clipping
    if nth > 0.0 then
        local dn = l2_norm(diff, n)
        if dn > nth then
            local scale = nth / (dn + EPSILON)
            for i = 0, n - 1 do diff[i] = diff[i] * scale end
        end
    end

    -- Momentum EMA update
    if mom ~= 0.0 then
        if _momentum_avg == nil then
            -- Seed with diff on first step
            _momentum_avg = {}
            for i = 0, n - 1 do _momentum_avg[i] = diff[i] end
        else
            -- EMA: new_avg = diff + momentum * prev_avg
            for i = 0, n - 1 do
                _momentum_avg[i] = diff[i] + mom * _momentum_avg[i]
            end
            -- Use the EMA as the effective diff
            for i = 0, n - 1 do diff[i] = _momentum_avg[i] end
        end
    end

    -- Decompose diff into parallel (projected onto cond) + orthogonal
    -- parallel = (dot(diff, cond) / dot(cond, cond)) * cond
    local dot_dc   = dot_product(diff, pred_cond, n)
    local dot_cc   = norm_sq(pred_cond, n) + EPSILON
    local proj_scale = dot_dc / dot_cc

    -- parallel[i] = proj_scale * cond[i]
    -- orthogonal[i] = diff[i] - parallel[i]
    -- update[i] = orthogonal[i] + eta * parallel[i]
    --           = diff[i] - parallel[i] + eta * parallel[i]
    --           = diff[i] + (eta - 1) * proj_scale * cond[i]

    local gs_minus1 = eff_scale - 1.0
    for i = 0, n - 1 do
        local parallel_i  = proj_scale * pred_cond[i]
        local orthogonal_i = diff[i] - parallel_i
        local update_i    = orthogonal_i + eta * parallel_i
        result[i] = pred_cond[i] + gs_minus1 * update_i
    end
end
