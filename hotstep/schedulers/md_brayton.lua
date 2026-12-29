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

-- MD Brayton Scheduler v1.0 — Jet Engine (Turbine) Cycle
-- MDMAchine | A&E Concepts © 2026
--
-- Port of brayton_scheduler_core.py calculate_brayton_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Distributes sigma steps based on the continuous Brayton (jet engine) cycle.
--   Unlike Otto's 4 discrete strokes, Brayton is continuous flow — modeled as
--   a smooth flat-topped velocity pulse (the isobaric combustion burn).
--
--   Double-sigmoid isobaric pulse:
--     spool_up   = sigmoid(spool_speed * (t - combustion_start))
--     spool_down = sigmoid(-spool_speed * (t - combustion_end))
--     pulse      = spool_up * spool_down
--     velocity   = 1.0 + (pressure_ratio - 1.0) * pulse
--
--   During the isobaric burn (combustion_start → combustion_end):
--     velocity is at pressure_ratio → large sigma steps (fast traversal)
--   Outside the burn:
--     velocity = 1.0 → small, even steps (slow refinement)
--
--   distance = cumsum(velocity) → normalize → sigma = 1 - distance_norm
--
-- PARAMS:
--   combustion_start    — normalized t where burn begins (0.0–0.9)
--   combustion_duration — how long the burn lasts
--   pressure_ratio      — velocity during burn vs baseline (1.0)
--   spool_speed         — how abruptly the burn transitions in/out
-- ============================================================================

scheduler = {
    name        = "md_brayton",
    display     = "MD Brayton (Jet Engine Cycle)",
    description = "Continuous Brayton turbine cycle. Double-sigmoid isobaric burn creates sustained flat-top velocity plateau for rapid mid-run traversal. Port of brayton_scheduler_core v1.0.",
    params      = {
        {
            key     = "combustion_start",
            type    = "slider",
            label   = "Combustion Start",
            default = 0.2,
            min     = 0.01,
            max     = 0.8,
            step    = 0.05,
            hint    = "Normalized time where the isobaric burn begins. 0.2=early engine ignition.",
        },
        {
            key     = "combustion_duration",
            type    = "slider",
            label   = "Burn Duration",
            default = 0.5,
            min     = 0.05,
            max     = 0.8,
            step    = 0.05,
            hint    = "How long the sustained burn lasts. Clamped so combustion_start + duration < 0.99.",
        },
        {
            key     = "pressure_ratio",
            type    = "slider",
            label   = "Pressure Ratio",
            default = 8.0,
            min     = 1.1,
            max     = 20.0,
            step    = 0.5,
            hint    = "Velocity during burn vs baseline (1.0). Higher = more dramatic fast-traversal during burn.",
        },
        {
            key     = "spool_speed",
            type    = "slider",
            label   = "Spool Speed",
            default = 20.0,
            min     = 2.0,
            max     = 50.0,
            step    = 1.0,
            hint    = "Sigmoid transition sharpness into/out of burn. Higher = sharper on/off. 20=standard.",
        },
    },
}

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function sigmoid(x)
    return 1.0 / (1.0 + math.exp(-x))
end

local function apply_shift(t, shift)
    if math.abs(shift - 1.0) < EPSILON then return t end
    return shift * t / (1.0 + (shift - 1.0) * t)
end

function schedule(output, num_steps, shift)
    local c_start = clamp((params and params.combustion_start)    or 0.2,  0.01, 0.9)
    local c_dur   = clamp((params and params.combustion_duration) or 0.5,  0.05, 0.99 - c_start)
    local p_ratio = (params and params.pressure_ratio)             or 8.0
    local spool   = (params and params.spool_speed)                or 20.0
    local c_end   = c_start + c_dur

    -- Compute velocity at each of num_steps points
    local velocity = {}
    for i = 0, num_steps - 1 do
        local t = i / math.max(num_steps - 1, 1)
        local up   = sigmoid(spool * (t - c_start))
        local down = sigmoid(-spool * (t - c_end))
        local pulse = up * down
        velocity[i] = clamp(1.0 + (p_ratio - 1.0) * pulse, 0.1, 1e6)
    end

    -- Integrate: cumulative distance (prepend 0)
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
