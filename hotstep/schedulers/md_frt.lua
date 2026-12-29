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

-- MD FRT Scheduler v1.0 — Fibonacci Resonance Taper
-- MDMAchine | A&E Concepts © 2026
--
-- Port of frt_scheduler_core.py calculate_frt_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Uses the Golden Ratio (φ = (1 + √5) / 2) to create a fractal, self-similar
--   step distribution. The φ^x power curve warps the time axis so early steps
--   (high sigma) are large and late steps (low sigma) are compressed.
--
--   Warp curve:
--     warp(x) = (φ^(x * scale) - 1) / (φ^scale - 1)
--   Maps 0→0 and 1→1 smoothly.
--
--   sigma(x) = 1 - warp(x)   (descending)
--
--   resonance_scale = 0: linear
--   resonance_scale = 3: moderate golden ratio taper
--   resonance_scale = 7: aggressive front-drop, long gentle tail
--
-- PARAMS:
--   resonance_scale — φ exponent scale. Higher = steeper early drop.
-- ============================================================================

scheduler = {
    name        = "md_frt",
    display     = "MD FRT (Fibonacci Resonance Taper)",
    description = "Golden ratio φ^(x*scale) power curve. Fractal self-similar step density. Heavy early drop, long gentle tail. Port of frt_scheduler_core v1.0.",
    params      = {
        {
            key     = "resonance_scale",
            type    = "slider",
            label   = "Resonance Scale",
            default = 3.0,
            min     = 0.01,
            max     = 10.0,
            step    = 0.1,
            hint    = "Golden ratio exponent. 0.01=near-linear. 3=moderate. 7+=aggressive steep drop.",
        },
    },
}

local EPSILON = 1e-8
local PHI     = (1.0 + math.sqrt(5.0)) / 2.0  -- 1.6180339...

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
    local scale = (params and params.resonance_scale) or 3.0

    -- Pre-compute denominator: φ^scale - 1
    local denom = math.pow(PHI, scale) - 1.0
    local linear_fallback = (math.abs(denom) < EPSILON or scale <= 0.01)

    for i = 0, num_steps - 1 do
        local x = i / num_steps  -- [0, 1)

        local warp
        if linear_fallback then
            warp = x
        else
            warp = (math.pow(PHI, x * scale) - 1.0) / denom
        end

        local sigma = clamp(1.0 - warp, 0.0, 1.0)
        output[i] = apply_shift(sigma, shift)
    end
end
