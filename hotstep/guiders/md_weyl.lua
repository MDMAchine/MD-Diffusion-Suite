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

-- MD Weyl Domain Slider Guidance v1.0 — Topological Domain Wall Physics
-- MDMAchine | A&E Concepts © 2026
--
-- Port of weyl_domain_slider_core.py to HOT-Step-CPP Lua guidance.
-- Adapted from 2D H×W gradients to 1D temporal gradients.
--
-- WHAT THIS DOES:
--   Models the latent as a Weyl semimetal with topological domain walls.
--   Detects structural boundaries in the latent and generates an emergent
--   field that slides guidance along those boundaries.
--
--   1. DOMAIN WALL DETECTION (1D temporal adaptation):
--      Python: grad_x + grad_y → edge magnitude map.
--      1D: per-channel |x[t] - x[t+1]| → temporal edge map, normalized.
--
--   2. WEYL CHIRALITY (1D temporal adaptation):
--      Python: directional bias between grad_x and grad_y.
--      1D: forward-vs-backward difference asymmetry. Chirality > 0
--      weights forward temporal gradients (attack emphasis), < 0 weights
--      backward (sustain/decay emphasis).
--
--   3. EMERGENT FIELD:
--      field = domain_wall_map * sliding_current + chiral_gradient
--      Applied to velocity with dissipation damping.
--
-- PARAMS:
--   sliding_current     — domain wall sliding strength
--   dissipation_factor  — energy dissipation (higher = less injection)
--   weyl_chirality      — directional bias (>0=forward, <0=backward, 0=symmetric)
-- ============================================================================

guidance = {
    name        = "md_weyl",
    display     = "MD Weyl (Domain Wall Slider)",
    description = "Topological domain wall guidance with Weyl chirality. Detects temporal boundaries and generates emergent field along them. Port of weyl_domain_slider_core v1.0.",
    params      = {
        {
            key     = "sliding_current",
            type    = "slider",
            label   = "Sliding Current",
            default = 0.3,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Domain wall sliding strength. How much the emergent field pushes guidance along boundaries.",
        },
        {
            key     = "dissipation_factor",
            type    = "slider",
            label   = "Dissipation",
            default = 0.3,
            min     = 0.0,
            max     = 0.95,
            step    = 0.05,
            hint    = "Energy dissipation. 0=full injection, 0.5=half dissipated, 0.95=nearly all absorbed.",
        },
        {
            key     = "weyl_chirality",
            type    = "slider",
            label   = "Chirality",
            default = 0.0,
            min     = -2.0,
            max     = 2.0,
            step    = 0.1,
            hint    = ">0=forward temporal bias (attack). <0=backward (sustain/decay). 0=symmetric. Spin-momentum locking.",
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
    local n      = Oc * T
    local slide  = (params and params.sliding_current)    or 0.3
    local dissip = (params and params.dissipation_factor) or 0.3
    local chiral = (params and params.weyl_chirality)     or 0.0

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    if slide <= 0.0 and math.abs(chiral) < EPSILON then return end

    -- Per-channel temporal processing
    for ch = 0, Oc - 1 do
        local base = ch * T

        -- 1. Domain wall detection: temporal gradient magnitude
        local wall = {}
        local wall_max = 0.0
        for ti = 0, T - 1 do
            local grad_fwd = (ti < T-1) and math.abs(pred_cond[base+ti+1] - pred_cond[base+ti]) or 0.0
            wall[ti] = grad_fwd
            if grad_fwd > wall_max then wall_max = grad_fwd end
        end
        -- Normalize to [0, 1]
        wall_max = wall_max + EPSILON
        for ti = 0, T - 1 do wall[ti] = wall[ti] / wall_max end

        -- 2. Weyl chirality: forward vs backward gradient weighting
        local chiral_grad = {}
        for ti = 0, T - 1 do
            local grad_fwd = (ti < T-1) and (pred_cond[base+ti+1] - pred_cond[base+ti]) or 0.0
            local grad_bwd = (ti > 0)   and (pred_cond[base+ti] - pred_cond[base+ti-1]) or 0.0

            if chiral > 0 then
                chiral_grad[ti] = grad_fwd * (1.0 + math.abs(chiral)) + grad_bwd
            elseif chiral < 0 then
                chiral_grad[ti] = grad_fwd + grad_bwd * (1.0 + math.abs(chiral))
            else
                chiral_grad[ti] = grad_fwd + grad_bwd
            end
        end

        -- 3. Emergent field = wall * sliding_current + chiral_gradient
        -- Apply with dissipation to velocity
        for ti = 0, T - 1 do
            local idx = base + ti
            local field = wall[ti] * slide + chiral_grad[ti]
            local vel = result[idx] - pred_uncond[idx]
            result[idx] = pred_uncond[idx] + vel + field * (1.0 - dissip)
        end
    end
end
