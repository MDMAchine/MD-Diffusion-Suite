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

-- MD PAM Scheduler v1.0 — Psychoacoustic Adaptive Masking
-- MDMAchine | A&E Concepts © 2026
--
-- Port of pam_scheduler_core.py calculate_pam_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Inspired by the Fletcher-Munson psychoacoustic equal-loudness contour —
--   human perception is most sensitive at certain frequencies, and a good
--   masking curve allocates more resolution there. PAM applies this concept
--   to sigma space: allocate more steps at the sigma level where the latent
--   is most information-dense (the focal_point).
--
--   Algorithm:
--     1. Build high-resolution log-sigma grid (grid_resolution points)
--     2. Compute Gaussian density peak at focal_point in log-sigma space:
--          density(log_s) = 1 + intensity * exp(-(log_s - log_focal)² / 2σ²)
--     3. Integrate density → CDF
--     4. Inverse CDF sample num_steps+1 uniform targets → log-sigma values
--     5. exp() back to sigma space
--
--   The Gaussian well pulls steps toward focal_sigma. Steps cluster tightly
--   at focal_sigma, stretch out away from it.
--
-- PARAMS:
--   focal_sigma     — sigma level of max perceptual sensitivity (default 0.75)
--   bandwidth       — Gaussian well width in log-sigma space
--   intensity       — how aggressively to cluster at focal_sigma
--   grid_resolution — dense grid points for CDF accuracy
-- ============================================================================

scheduler = {
    name        = "md_pam",
    display     = "MD PAM (Psychoacoustic Adaptive Masking)",
    description = "Gaussian density well in log-sigma space. Clusters steps at focal_sigma (max perceptual sensitivity). Fletcher-Munson analog. Port of pam_scheduler_core v1.0.",
    params      = {
        {
            key     = "focal_sigma",
            type    = "slider",
            label   = "Focal Sigma",
            default = 0.75,
            min     = 0.01,
            max     = 0.99,
            step    = 0.01,
            hint    = "Sigma level where steps cluster most densely (max perceptual sensitivity). 0.5=midpoint.",
        },
        {
            key     = "bandwidth",
            type    = "slider",
            label   = "Bandwidth",
            default = 2.0,
            min     = 0.05,
            max     = 3.0,
            step    = 0.05,
            hint    = "Width of Gaussian well in log-sigma space. Larger=broader clustering region.",
        },
        {
            key     = "intensity",
            type    = "slider",
            label   = "Intensity",
            default = 3.0,
            min     = 0.0,
            max     = 10.0,
            step    = 0.25,
            hint    = "Gaussian peak height (density multiplier). Higher=tighter clustering at focal point.",
        },
        {
            key     = "grid_resolution",
            type    = "slider",
            label   = "Grid Resolution",
            default = 2000,
            min     = 500,
            max     = 10000,
            step    = 500,
            hint    = "Dense grid points for CDF. Higher=smoother schedule, more CPU on first call.",
        },
    },
}

local EPSILON   = 1e-8
local SIGMA_MIN = 4e-4   -- log-space lower bound (~0.0004)

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function apply_shift(t, shift)
    if math.abs(shift - 1.0) < EPSILON then return t end
    return shift * t / (1.0 + (shift - 1.0) * t)
end

-- Binary search: first index where arr[idx] >= target (0-indexed, length n)
local function searchsorted(arr, n, target)
    local lo, hi = 0, n - 1
    while lo < hi do
        local mid = math.floor((lo + hi) / 2)
        if arr[mid] < target then lo = mid + 1
        else hi = mid end
    end
    return clamp(lo, 0, n - 1)
end

function schedule(output, num_steps, shift)
    local focal     = clamp((params and params.focal_sigma)     or 0.5,  0.01, 0.99)
    local bw        = math.max(0.05, (params and params.bandwidth) or 0.5)
    local intensity = math.max(0.0, (params and params.intensity) or 3.0)
    local dense_n   = math.floor(math.max(500, (params and params.grid_resolution) or 2000))

    -- Dense log-sigma grid: log(1.0) → log(SIGMA_MIN) (descending)
    local log_max   = math.log(1.0)
    local log_min   = math.log(SIGMA_MIN)
    local log_focal = math.log(math.max(focal, SIGMA_MIN))

    -- Gaussian variance
    local variance  = math.max(EPSILON, bw * bw)

    -- Build density and CDF over dense grid
    local dense_log = {}  -- log-sigma values
    local cdf       = {}
    local running   = 0.0

    for i = 0, dense_n - 1 do
        -- Log-sigma descends from log_max to log_min
        local log_s = log_max + (log_min - log_max) * (i / (dense_n - 1))
        dense_log[i] = log_s

        -- Gaussian density: 1 + intensity * exp(-((log_s - log_focal)^2) / (2*variance))
        local diff    = log_s - log_focal
        local density = 1.0 + intensity * math.exp(-(diff * diff) / (2.0 * variance))

        running = running + density
        cdf[i]  = running
    end

    -- Normalize CDF to [0, 1]
    local cdf0  = cdf[0]
    local cdfN  = cdf[dense_n - 1]
    local range = cdfN - cdf0 + EPSILON
    for i = 0, dense_n - 1 do
        cdf[i] = (cdf[i] - cdf0) / range
    end

    -- Inverse CDF: sample num_steps + 1 uniform targets
    for i = 0, num_steps - 1 do
        local target  = i / num_steps  -- uniform [0, 1)
        local idx     = searchsorted(cdf, dense_n, target)
        local log_s   = dense_log[idx]
        local sigma   = clamp(math.exp(log_s), 0.0, 1.0)
        output[i] = apply_shift(sigma, shift)
    end
end
