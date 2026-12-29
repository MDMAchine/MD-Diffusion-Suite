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

-- MD GITS Scheduler v1.0 — Boomerang Tanh S-Curve
-- MDMAchine | A&E Concepts © 2026
--
-- Port of gits_scheduler_core.py get_gits_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   "Boomerang" schedule using tanh warping. The tanh S-curve clusters steps
--   in the high-curvature mid-sigma region — where semantic structure forms —
--   while leaving the early (pure noise) and late (refinement) regions sparser.
--
--   t_warped = 0.5 * (1 + tanh(m * (2t - 1)))    where m = curvature_scale
--   t_warped normalized back to [0, 1] exactly
--   sigma = 1.0 - t_warped  (descending)
--
--   curvature_scale = 0: near-linear (tanh flattens)
--   curvature_scale = 1: standard boomerang
--   curvature_scale = 3+: aggressive mid-clustering
--
-- PARAMS:
--   curvature_scale — tanh warp intensity. 0=linear, 1=standard, 3=aggressive.
-- ============================================================================

scheduler = {
    name        = "md_gits",
    display     = "MD GITS (Boomerang S-Curve)",
    description = "GITS boomerang: tanh S-curve clusters steps at high-curvature mid-sigma region. 0.5*(1+tanh(m*(2t-1))). Port of gits_scheduler_core v1.0.",
    params      = {
        {
            key     = "curvature_scale",
            type    = "slider",
            label   = "Curvature Scale",
            default = 1.0,
            min     = 0.0,
            max     = 5.0,
            step    = 0.1,
            hint    = "Tanh warp intensity. 0=near-linear. 1=standard boomerang. 3+=aggressive mid-clustering.",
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

function schedule(output, num_steps, shift)
    local m = (params and params.curvature_scale) or 1.0

    -- Build t_warped for num_steps + 1 points (including endpoint)
    local warped = {}
    for i = 0, num_steps do
        local t = i / num_steps  -- [0, 1]
        local w
        if m <= 0.0 then
            w = t
        else
            w = 0.5 * (1.0 + math.tanh(m * (2.0 * t - 1.0)))
        end
        warped[i] = w
    end

    -- Normalize to [0, 1] exactly (remove tanh endpoint drift)
    local w0 = warped[0]
    local wN = warped[num_steps]
    local rng = wN - w0
    if rng < EPSILON then rng = EPSILON end
    for i = 0, num_steps do
        warped[i] = (warped[i] - w0) / rng
    end

    -- Map to sigma [1.0 → 0.0] and apply shift warp
    -- Write num_steps values to output (engine appends final 0.0)
    for i = 0, num_steps - 1 do
        local sigma = clamp(1.0 - warped[i], 0.0, 1.0)
        output[i] = apply_shift(sigma, shift)
    end
end
