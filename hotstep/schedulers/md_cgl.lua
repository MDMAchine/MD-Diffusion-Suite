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

-- MD CGL Scheduler v1.0 — Chebyshev-Gauss-Lobatto Minimax
-- MDMAchine | A&E Concepts © 2026
--
-- Port of cgl_minimax_core.py calculate_cgl_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   CGL (Chebyshev-Gauss-Lobatto) nodes minimize the maximum interpolation
--   error by clustering points at the ENDPOINTS and leaving the middle sparse.
--   This is the inverse of schedulers that cluster at mid-sigma — CGL clusters
--   at high-sigma (initial denoising) and low-sigma (final refinement).
--
--   CGL formula: sigma_i = 0.5 * (1 + cos(i * pi / N))
--   Scaled to [1.0, 0.0] sigma range.
--
--   distribution_warp blends between:
--     0.0 = pure linear
--     1.0 = pure CGL minimax
--
-- PARAMS:
--   distribution_warp — 0=linear, 1=pure CGL boundary clustering.
-- ============================================================================

scheduler = {
    name        = "md_cgl",
    display     = "MD CGL (Chebyshev-Gauss-Lobatto Minimax)",
    description = "CGL minimax: cos(i*π/N) clusters steps at endpoints (high and low sigma). Inverse of mid-sigma schedulers. Port of cgl_minimax_core v1.0.",
    params      = {
        {
            key     = "distribution_warp",
            type    = "slider",
            label   = "Distribution Warp",
            default = 1.0,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "0=pure linear. 1=pure CGL (endpoints dense, middle sparse). Blend between.",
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
    local warp = clamp((params and params.distribution_warp) or 1.0, 0.0, 1.0)
    local N    = num_steps  -- total steps

    for i = 0, num_steps - 1 do
        local x = i / N  -- [0, 1)

        -- CGL: cos(i*pi/N) gives 1 at i=0, -1 at i=N → mapped to [1, 0]
        local cos_term = math.cos(i * math.pi / N)
        local cgl_sigma    = 0.5 * (1.0 + cos_term)       -- [0, 1] but reversed
        -- Actually at i=0: cos(0)=1 → cgl=1.0 (sigma_max)
        -- At i=N: cos(π)=-1 → cgl=0.0 (sigma_min) — but we only write N points
        -- so i goes 0..N-1, endpoint handled by engine

        local linear_sigma = 1.0 - x

        local sigma = (1.0 - warp) * linear_sigma + warp * cgl_sigma
        sigma = clamp(sigma, 0.0, 1.0)

        output[i] = apply_shift(sigma, shift)
    end
end
