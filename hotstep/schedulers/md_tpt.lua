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

-- MD TPT Scheduler v1.6 — Thermodynamic Phase Transition
-- MDMAchine | A&E Concepts © 2026
--
-- Port of tpt_thermodynamic_core.py calculate_tpt_sigmas() standalone.
--
-- WHAT THIS DOES:
--   Models the sigma trajectory as a thermal cooling process where specific
--   heat capacity spikes at the critical temperature (phase transition point).
--   Steps cluster densely where the latent transitions from noise to structure.
--
--   density(sigma) = 1 / (|sigma - Tc| + smoothing)^intensity
--   CDF = cumsum(density) → normalize → inverse-sample uniform targets
--
--   This is the TPT component of the HT scheduler in isolation.
--   Use when you want ONLY phase transition clustering without HAP front-loading.
--
-- PARAMS:
--   critical_temp   — sigma level where semantic phase transition occurs (0-1)
--   phase_intensity — how aggressively to pack steps at critical_temp
-- ============================================================================

scheduler = {
    name        = "md_tpt",
    display     = "MD TPT (Thermodynamic Phase Transition)",
    description = "Thermal capacity model: steps cluster densely at the critical temperature where latent structure crystallizes. Port of tpt_thermodynamic_core v1.6.",
    params      = {
        {
            key     = "critical_temp",
            type    = "slider",
            label   = "Critical Temperature",
            default = 0.5,
            min     = 0.05,
            max     = 0.95,
            step    = 0.05,
            hint    = "Sigma level where the semantic phase transition occurs. Steps cluster here. 0.5=midpoint.",
        },
        {
            key     = "phase_intensity",
            type    = "slider",
            label   = "Phase Intensity",
            default = 2.0,
            min     = 0.1,
            max     = 5.0,
            step    = 0.1,
            hint    = "How aggressively to pack steps at critical_temp. Higher=tighter clustering. 2.0=standard.",
        },
        {
            key     = "grid_resolution",
            type    = "slider",
            label   = "Grid Resolution",
            default = 1000,
            min     = 200,
            max     = 5000,
            step    = 100,
            hint    = "Dense grid points for CDF construction. Higher=smoother, more CPU.",
        },
    },
}

local EPSILON = 1e-6
local SMOOTHING = 0.1  -- prevents infinite density at exact critical_temp

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function schedule(output, num_steps, shift)
    local tc      = clamp((params and params.critical_temp)   or 0.5, 0.05, 0.95)
    local pi_     = (params and params.phase_intensity)        or 2.0
    local dense_n = math.floor((params and params.grid_resolution) or 1000)

    -- Dense sigma grid: 1.0 → 0.0
    local dense = {}
    for i = 0, dense_n - 1 do
        dense[i] = 1.0 - i / (dense_n - 1)
    end

    -- Compute density and CDF
    local cdf = {}
    local running = 0.0
    for i = 0, dense_n - 1 do
        local dist = math.abs(dense[i] - tc)
        local density = 1.0 / (dist + SMOOTHING) ^ pi_
        running = running + density
        cdf[i] = running
    end

    -- Normalize CDF to [0, 1]
    local cdf0 = cdf[0]
    local cdfN = cdf[dense_n - 1]
    local range = cdfN - cdf0 + EPSILON
    for i = 0, dense_n - 1 do
        cdf[i] = (cdf[i] - cdf0) / range
    end

    -- Binary search
    local function searchsorted(target)
        local lo, hi = 0, dense_n - 1
        while lo < hi do
            local mid = math.floor((lo + hi) / 2)
            if cdf[mid] < target then lo = mid + 1
            else hi = mid end
        end
        return clamp(lo, 0, dense_n - 1)
    end

    -- Sample num_steps+1 uniform targets via inverse CDF
    local sigmas = {}
    for i = 0, num_steps do
        local tgt = i / num_steps
        local idx = searchsorted(tgt)
        sigmas[i] = dense[idx]
    end

    sigmas[0]         = 1.0
    sigmas[num_steps] = 0.0

    -- Shift warp
    if shift ~= 1.0 then
        for i = 0, num_steps do
            local t = sigmas[i]
            sigmas[i] = shift * t / (1.0 + (shift - 1.0) * t)
        end
    end

    for i = 0, num_steps - 1 do
        output[i] = sigmas[i]
    end
end
