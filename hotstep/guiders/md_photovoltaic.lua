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

-- MD Photovoltaic Surface Guidance v1.0 — Topological Surface States
-- MDMAchine | A&E Concepts © 2026
--
-- Port of photovoltaic_surface_core.py to HOT-Step-CPP Lua guidance.
-- Adapted from 2D Laplacian/gradients to 1D temporal operations.
--
-- WHAT THIS DOES:
--   Models the latent as a topological insulator surface. "Surface states"
--   (high-frequency transient features) are isolated and enhanced via
--   spin-orbit-coupled photocurrent injection.
--
--   1. SURFACE STATE ISOLATION (1D Laplacian adaptation):
--      Python uses a 3×3 Laplacian kernel (0,1,0 / 1,-4,1 / 0,1,0).
--      1D analog: second-difference Laplacian per channel:
--        L[t] = cond[t-1] - 2*cond[t] + cond[t+1]
--      |L| is normalized via sigmoid to create the surface density map.
--
--   2. PHOTOCURRENT GENERATION:
--      Python computes spin-orbit photocurrent from grad_x/grad_y magnitudes.
--      1D analog: temporal gradient magnitude per channel. Directional bias
--      becomes forward-vs-backward temporal asymmetry.
--
--   3. INJECTION:
--      photocurrent * surface_density * surface_potential → added to velocity.
--
-- PARAMS:
--   surface_potential    — overall injection strength
--   spin_orbit_coupling  — photocurrent intensity from edge gradients
--   symmetry_bias        — forward (>0) vs backward (<0) temporal asymmetry
-- ============================================================================

guidance = {
    name        = "md_photovoltaic",
    display     = "MD Photovoltaic Surface (Topological)",
    description = "1D Laplacian surface state isolation + spin-orbit photocurrent injection. Enhances transient features at topological boundaries. Port of photovoltaic_surface_core v1.0.",
    params      = {
        {
            key     = "surface_potential",
            type    = "slider",
            label   = "Surface Potential",
            default = 0.3,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Overall injection strength. 0=off, 0.3=subtle, 1.0=strong.",
        },
        {
            key     = "spin_orbit_coupling",
            type    = "slider",
            label   = "Spin-Orbit Coupling",
            default = 0.5,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Photocurrent intensity from temporal gradient magnitude. 0.5=standard.",
        },
        {
            key     = "symmetry_bias",
            type    = "slider",
            label   = "Symmetry Breaking Bias",
            default = 0.0,
            min     = -1.0,
            max     = 1.0,
            step    = 0.1,
            hint    = ">0=forward temporal bias (attack transients). <0=backward (decay transients). 0=symmetric.",
        },
    },
}

local EPSILON = 1e-6

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n    = Oc * T
    local s_p  = (params and params.surface_potential)   or 0.3
    local soc  = (params and params.spin_orbit_coupling) or 0.5
    local bias = (params and params.symmetry_bias)       or 0.0

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    if s_p <= 0.0 or soc <= 0.0 then return end

    -- Per-channel operations
    for ch = 0, Oc - 1 do
        local base = ch * T

        -- 1. 1D Laplacian: L[t] = cond[t-1] - 2*cond[t] + cond[t+1]
        -- Compute |L| → surface density via sigmoid normalization
        local laplacian = {}
        local mean_L = 0.0
        local std_L  = 0.0
        for ti = 0, T - 1 do
            local prev = (ti > 0)    and pred_cond[base + ti - 1] or pred_cond[base + ti]
            local curr = pred_cond[base + ti]
            local next_ = (ti < T-1) and pred_cond[base + ti + 1] or pred_cond[base + ti]
            laplacian[ti] = math.abs(prev - 2.0 * curr + next_)
            mean_L = mean_L + laplacian[ti]
        end
        mean_L = mean_L / T

        for ti = 0, T - 1 do
            local d = laplacian[ti] - mean_L
            std_L = std_L + d * d
        end
        std_L = math.sqrt(std_L / T + EPSILON)

        -- Sigmoid normalization: surface density
        local surface = {}
        for ti = 0, T - 1 do
            local x = (laplacian[ti] - (mean_L + std_L)) * 3.0
            surface[ti] = 1.0 / (1.0 + math.exp(-x))
        end

        -- 2. Temporal gradient for photocurrent
        local grad_fwd = {}  -- forward difference
        local grad_bwd = {}  -- backward difference
        for ti = 0, T - 1 do
            grad_fwd[ti] = (ti < T-1) and (pred_cond[base + ti + 1] - pred_cond[base + ti]) or 0.0
            grad_bwd[ti] = (ti > 0)   and (pred_cond[base + ti] - pred_cond[base + ti - 1]) or 0.0
        end

        -- Photocurrent = gradient magnitude * SOC * directional weight
        for ti = 0, T - 1 do
            local fwd_mag = math.abs(grad_fwd[ti])
            local bwd_mag = math.abs(grad_bwd[ti])
            local combined = math.sqrt(fwd_mag * fwd_mag + bwd_mag * bwd_mag + EPSILON)

            -- Directional bias: weight forward vs backward gradient
            local dir_weight = 1.0
            if bias > 0 then
                dir_weight = 1.0 + math.abs(bias) * (fwd_mag / (combined + EPSILON))
            elseif bias < 0 then
                dir_weight = 1.0 + math.abs(bias) * (bwd_mag / (combined + EPSILON))
            end

            local photocurrent = combined * soc * dir_weight

            -- 3. Inject: photocurrent * surface_density * surface_potential
            local idx = base + ti
            result[idx] = result[idx] + photocurrent * surface[ti] * s_p
        end
    end
end
