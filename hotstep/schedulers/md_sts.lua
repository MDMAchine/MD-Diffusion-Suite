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

-- MD STS Scheduler v1.0 — Stirling Engine Cycle
-- MDMAchine | A&E Concepts © 2026
--
-- Port of sts_scheduler_core.py calculate_sts_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Simulates a Stirling engine P-V diagram as a sigma trajectory. The Stirling
--   cycle alternates between isothermal expansion (fast, large sigma steps) and
--   isochoric regeneration (slow, small sigma steps / plateau refinement).
--
--   Velocity model using powered sine wave:
--     pulse(t)    = |sin(t * phase_count * π)|
--     velocity(t) = 1 + compression_ratio * pulse^sharpness
--
--   When sin() ≈ 0 → velocity ≈ 1.0 (isochoric plateau — many small steps)
--   When sin() ≈ 1 → velocity = 1 + compression_ratio (isothermal leap — fast)
--
--   distance = cumsum(velocity) → normalize → sigma = 1 - distance_norm
--
-- PARAMS:
--   phase_count       — number of engine cycles (leaps + plateaus)
--   compression_ratio — velocity delta between leaps and plateaus
--   sharpness         — how abruptly sin() transitions to the plateau (higher=sharper corners)
-- ============================================================================

scheduler = {
    name        = "md_sts",
    display     = "MD STS (Stirling Engine Cycle)",
    description = "Stirling cycle: alternating isothermal leaps and isochoric refinement plateaus. Powered sine pulse. port of sts_scheduler_core v1.0.",
    params      = {
        {
            key     = "phase_count",
            type    = "slider",
            label   = "Phase Count",
            default = 2.0,
            min     = 0.5,
            max     = 8.0,
            step    = 0.5,
            hint    = "Number of engine cycles (leap + plateau pairs). 2=two leaps + two plateaus.",
        },
        {
            key     = "compression_ratio",
            type    = "slider",
            label   = "Compression Ratio",
            default = 5.0,
            min     = 0.5,
            max     = 20.0,
            step    = 0.5,
            hint    = "Velocity delta between isothermal leaps and isochoric plateaus. Higher=more dramatic.",
        },
        {
            key     = "sharpness",
            type    = "slider",
            label   = "Sharpness",
            default = 4.0,
            min     = 1.0,
            max     = 10.0,
            step    = 0.5,
            hint    = "Powered sine exponent. Higher=sharper P-V corners (more distinct leaps/plateaus).",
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
    local phases   = math.max(0.5, (params and params.phase_count)       or 2.0)
    local comp     = (params and params.compression_ratio)                or 5.0
    local sharp    = (params and params.sharpness)                        or 4.0

    -- Velocity at each of num_steps points
    local velocity = {}
    for i = 0, num_steps - 1 do
        local t     = i / math.max(num_steps - 1, 1)
        local pulse = math.abs(math.sin(t * phases * math.pi))
        velocity[i] = 1.0 + comp * (pulse ^ sharp)
    end

    -- Integrate: cumulative distance
    local distance = {}
    distance[0] = 0.0
    local running = 0.0
    for i = 0, num_steps - 1 do
        running = running + velocity[i]
        distance[i + 1] = running
    end

    -- Normalize and map to sigma [1.0 → 0.0]
    local total = distance[num_steps]
    if total < EPSILON then total = EPSILON end

    for i = 0, num_steps - 1 do
        local sigma = clamp(1.0 - (distance[i] / total), 0.0, 1.0)
        output[i] = apply_shift(sigma, shift)
    end
end
