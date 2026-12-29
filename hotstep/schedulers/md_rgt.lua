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

-- MD RGT Scheduler v1.0 — Riemannian Geodesic Trajectory
-- MDMAchine | A&E Concepts © 2026
--
-- Port of rgt_geodesic_core.py calculate_rgt_sigmas() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Maps sigma steps using a sinh-based geodesic curve derived from
--   Riemannian geometry. The curve naturally clusters steps at the
--   high-sigma end (structure formation) and spreads them at low-sigma.
--
--   Geodesic equation:
--     sigma(x) = sinh(k * (1 - x)) / sinh(k)
--
--   At x=0: sinh(k)/sinh(k) = 1.0 → sigma_max
--   At x=1: sinh(0)/sinh(k) = 0.0 → sigma_min
--
--   k → 0:   near-linear (sinh(k*(1-x))/sinh(k) ≈ (1-x))
--   k = 2:   moderate front-loading
--   k = 5+:  aggressive early clustering
--
-- PARAMS:
--   curvature — k constant. 0.01=linear, 2.0=moderate, 5.0=aggressive.
-- ============================================================================

scheduler = {
    name        = "md_rgt",
    display     = "MD RGT (Riemannian Geodesic Trajectory)",
    description = "Sinh-based geodesic curve. Clusters steps at high-sigma (structure). sinh(k*(1-x))/sinh(k). Port of rgt_geodesic_core v1.0.",
    params      = {
        {
            key     = "curvature",
            type    = "slider",
            label   = "Curvature (k)",
            default = 2.0,
            min     = 0.01,
            max     = 10.0,
            step    = 0.1,
            hint    = "Manifold curvature. 0.01=near-linear. 2=moderate front-loading. 5+=aggressive early clustering.",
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
    local k = clamp((params and params.curvature) or 2.0, 0.01, 10.0)

    local sinh_k = math.sinh(k)
    if sinh_k < EPSILON then sinh_k = EPSILON end

    for i = 0, num_steps - 1 do
        local x     = i / num_steps  -- [0, 1)
        local sigma = math.sinh(k * (1.0 - x)) / sinh_k
        sigma = clamp(sigma, 0.0, 1.0)
        output[i] = apply_shift(sigma, shift)
    end
end
