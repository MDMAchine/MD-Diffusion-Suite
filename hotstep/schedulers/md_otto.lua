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

-- MD Otto Scheduler v1.0 — 4-Stroke Engine Cycle Sigma Distribution
-- MDMAchine | A&E Concepts © 2026
--
-- Port of otto_scheduler_core.py calculate_otto_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Simulates a 4-stroke internal combustion engine cycle to distribute sigma steps.
--   The 4 strokes map to denoising phases:
--
--   1. COMPRESSION (adiabatic):  fast sigma drop — large steps, building pressure
--   2. COMBUSTION (isochoric):   sigma plateau — clustered steps at combustion_point
--      Gaussian well at t=combustion_point, velocity drops to 1.0 (many small steps)
--   3. EXPANSION (adiabatic):    fast sigma drop — large steps, releasing energy
--   4. REJECTION (isochoric):    end plateau — clustered steps at t=1.0
--      Gaussian well at end, velocity drops (detail refinement at near-zero sigma)
--
--   velocity = 1 + compression_ratio * (1 - isochoric_pull)^adiabatic_index
--   distance = cumsum(velocity) → normalize → map to sigma space
--
-- PARAMS:
--   combustion_point  — where the isochoric combustion plateau occurs (0.1-0.9)
--   compression_ratio — velocity delta between adiabatic leaps and plateaus
--   adiabatic_index   — curvature/sharpness of compression/expansion strokes
-- ============================================================================

scheduler = {
    name        = "md_otto",
    display     = "MD Otto (4-Stroke Engine Cycle)",
    description = "4-stroke Otto cycle sigma distribution: isochoric combustion plateau clusters steps at the semantic phase transition. Port of otto_scheduler_core v1.0.",
    params      = {
        {
            key     = "combustion_point",
            type    = "slider",
            label   = "Combustion Point",
            default = 0.4,
            min     = 0.1,
            max     = 0.9,
            step    = 0.05,
            hint    = "Where the isochoric combustion plateau occurs (fraction of trajectory). Steps cluster here.",
        },
        {
            key     = "compression_ratio",
            type    = "slider",
            label   = "Compression Ratio",
            default = 10.0,
            min     = 1.0,
            max     = 20.0,
            step    = 0.5,
            hint    = "Velocity delta between fast adiabatic strokes and slow isochoric plateaus. Higher=more dramatic clustering.",
        },
        {
            key     = "adiabatic_index",
            type    = "slider",
            label   = "Adiabatic Index",
            default = 2.0,
            min     = 0.5,
            max     = 5.0,
            step    = 0.1,
            hint    = "Curvature of compression/expansion strokes. Higher=sharper transition into/out of plateaus.",
        },
    },
}

local EPSILON = 1e-6

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function schedule(output, num_steps, shift)
    local combustion = clamp((params and params.combustion_point) or 0.4, 0.1, 0.9)
    local comp_ratio = (params and params.compression_ratio) or 10.0
    local adi_index  = (params and params.adiabatic_index)   or 2.0

    -- Build normalized time vector t[0..num_steps-1] → [0, 1]
    -- Compute velocity at each point
    local velocity = {}
    for i = 0, num_steps - 1 do
        local t = i / math.max(num_steps - 1, 1)

        -- Gaussian wells for isochoric phases
        -- Combustion well at t=combustion_point
        local comb_well = math.exp(-((t - combustion) ^ 2) / 0.01)
        -- Rejection well at t=1.0
        local rej_well  = math.exp(-((t - 1.0) ^ 2) / 0.02)

        -- Combined isochoric pull (clamped 0-1)
        local isochoric = clamp(comb_well + rej_well, 0.0, 1.0)

        -- Velocity: high during adiabatic, low (=1) during isochoric
        velocity[i] = 1.0 + comp_ratio * ((1.0 - isochoric) ^ adi_index)
    end

    -- Integrate velocity → cumulative distance
    local distance = {}
    distance[0] = 0.0
    local running = 0.0
    for i = 0, num_steps - 1 do
        running = running + velocity[i]
        distance[i + 1] = running
    end

    -- Normalize distance to [0, 1]
    local total = distance[num_steps]
    if total < EPSILON then total = EPSILON end

    -- Map to sigma space [1.0 → 0.0]: sigma = 1 - distance_norm
    local sigmas = {}
    for i = 0, num_steps do
        sigmas[i] = 1.0 - (distance[i] / total)
    end

    -- Force exact endpoints
    sigmas[0]         = 1.0
    sigmas[num_steps] = 0.0

    -- Apply shift warp
    if shift ~= 1.0 then
        for i = 0, num_steps do
            local t = sigmas[i]
            sigmas[i] = shift * t / (1.0 + (shift - 1.0) * t)
        end
    end

    -- Write output (num_steps values, engine appends final 0.0)
    for i = 0, num_steps - 1 do
        output[i] = sigmas[i]
    end
end
