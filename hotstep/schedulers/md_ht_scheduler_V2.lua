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

-- MD HT Scheduler v4.3 — HAP + TPT Thermodynamic Timestep Schedule
-- Optimized: Sub-index CDF interpolation & Zero-Compute Parameter Caching
--
-- v4.3: Additive HAP+TPT blending (was multiplicative). Density peaks no
--       longer compound — TPT clustering adds on top of HAP baseline
--       instead of multiplying into it. Eliminates oversized step gaps
--       in non-clustered zones that caused "crispy" output.
-- v4.2: Exposed TPT well width as param (was hardcoded MIN_TPT=0.1).
--       Default 0.25 widens the gravity well for smoother step distribution.
--       Pairs with phase_intensity: intensity=depth, well_width=spread.

scheduler = {
    name        = "md_ht_scheduler V2",
    display     = "MD HT Scheduler (HAP+TPT) V2",
    description = "Thermodynamic timestep schedule: HAP kinetic front-loading + TPT phase transition clustering. Continuous interpolation with param caching.",
    params      = {
        { key = "kinetic_energy", type = "slider", label = "Kinetic Energy", default = 0.3, min = 0.0, max = 3.0, step = 0.05, hint = "HAP leading-edge sharpness. 0=uniform, 0.3=standard, 2+=aggressive front-loading" },
        { key = "damping_friction", type = "slider", label = "Damping Friction", default = 2.2, min = 0.0, max = 6.0, step = 0.1, hint = "HAP tail compression rate. Higher = steps cluster tighter at the front" },
        { key = "critical_temp", type = "slider", label = "Critical Temp", default = 0.6, min = 0.05, max = 0.95, step = 0.05, hint = "TPT phase transition center (fraction of sigma range). Steps cluster here." },
        { key = "phase_intensity", type = "slider", label = "Phase Intensity", default = 1.0, min = 0.0, max = 3.0, step = 0.1, hint = "TPT gravity well strength. 0=off, 1=moderate, 2+=strong clustering" },
        { key = "well_width", type = "slider", label = "Well Width", default = 0.25, min = 0.05, max = 0.5, step = 0.05, hint = "TPT softening radius. Controls how wide the clustering zone spreads. 0.1=tight (overdriven), 0.25=balanced, 0.4+=broad." },
        { key = "dense_steps", type = "slider", label = "CDF Resolution", default = 1000, min = 200, max = 5000, step = 100, hint = "Resolution of the integration grid." },
        { key = "shift", type = "slider", label = "Shift Warp", default = 1.0, min = 0.5, max = 8.0, step = 0.1, hint = "Global warp applied after HT" },
    },
}

-- ── Hoisted Buffers & Cache ──────────────────────────────────────────────────

local EPSILON = 1e-6

local _cache = { ke = -1, df = -1, tc = -1, pi = -1, ww = -1, dense_n = -1 }
local _dense = {}
local _cdf   = {}
local _sigmas = {}
local _last_num_steps = -1

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- ── Core Schedule Builder ────────────────────────────────────────────────────

local function build_ht_schedule(num_steps, shift, ke, df, tc_frac, pi, ww, dense_n)
    local sigma_max = 1.0
    local sigma_min = 0.0

    -- Only rebuild the dense grid and CDF if the UI parameters changed
    if ke ~= _cache.ke or df ~= _cache.df or tc_frac ~= _cache.tc or pi ~= _cache.pi or ww ~= _cache.ww or dense_n ~= _cache.dense_n then
        
        for i = 0, dense_n - 1 do
            _dense[i] = sigma_max - (sigma_max - sigma_min) * i / (dense_n - 1)
        end

        local critical_temp = sigma_min + tc_frac * (sigma_max - sigma_min)
        local running = 0.0
        
        for i = 0, dense_n - 1 do
            local s = _dense[i]
            local t = (sigma_max - s) / (sigma_max - sigma_min + EPSILON)

            local v_hap = (1.0 + ke * t) * math.exp(-df * t)
            local d_hap = 1.0 / (v_hap + EPSILON)

            local dist_tc = math.abs(s - critical_temp)
            local d_tpt = 1.0 / (dist_tc + ww)

            -- Additive blending: TPT clustering adds on top of HAP baseline.
            -- phase_intensity directly controls how much extra clustering TPT
            -- contributes. At pi=0: pure HAP. At pi=1: moderate clustering.
            -- At pi=2+: TPT dominates. No multiplicative compounding.
            running = running + d_hap + pi * d_tpt
            _cdf[i] = running
        end

        local cdf0 = _cdf[0]
        local cdf_n1 = _cdf[dense_n - 1]
        local range = cdf_n1 - cdf0 + EPSILON
        
        for i = 0, dense_n - 1 do
            _cdf[i] = (_cdf[i] - cdf0) / range
        end

        _cache.ke = ke
        _cache.df = df
        _cache.tc = tc_frac
        _cache.pi = pi
        _cache.ww = ww
        _cache.dense_n = dense_n
    end

    -- Pre-allocate output buffer if needed
    if num_steps > _last_num_steps then
        for i = 0, num_steps do _sigmas[i] = 0.0 end
        _last_num_steps = num_steps
    end

    local function searchsorted(target)
        local lo, hi = 0, dense_n - 1
        while lo < hi do
            local mid = math.floor((lo + hi) / 2)
            if _cdf[mid] < target then lo = mid + 1 else hi = mid end
        end
        return clamp(lo, 0, dense_n - 1)
    end

    -- Sample with Sub-Index Interpolation (Eliminates stair-stepping)
    for i = 0, num_steps do
        local tgt = i / num_steps
        local idx = searchsorted(tgt)
        
        if idx == 0 then
            _sigmas[i] = _dense[0]
        else
            local c0 = _cdf[idx - 1]
            local c1 = _cdf[idx]
            local t_interp = (c1 > c0) and ((tgt - c0) / (c1 - c0)) or 0.0
            
            local d0 = _dense[idx - 1]
            local d1 = _dense[idx]
            _sigmas[i] = d0 + t_interp * (d1 - d0)
        end
    end

    -- Force exact endpoints
    _sigmas[0]         = sigma_max
    _sigmas[num_steps] = sigma_min

    -- Apply shift warp
    if shift ~= 1.0 then
        for i = 0, num_steps do
            local t = _sigmas[i]
            _sigmas[i] = shift * t / (1.0 + (shift - 1.0) * t)
        end
    end

    return _sigmas
end

-- ── Required schedule() function ─────────────────────────────────────────────

function schedule(output, num_steps, shift_val)
    local ke      = (params and params.kinetic_energy)   or 0.3
    local df      = (params and params.damping_friction) or 2.2
    local tc_frac = (params and params.critical_temp)    or 0.6
    local pi_     = (params and params.phase_intensity)  or 1.0
    local ww      = (params and params.well_width)       or 0.25
    local dense_n = math.floor((params and params.dense_steps) or 1000)
    local sh      = (params and params.shift)            or shift_val

    local sigmas = build_ht_schedule(num_steps, sh, ke, df, tc_frac, pi_, ww, dense_n)

    for i = 0, num_steps - 1 do
        output[i] = sigmas[i]
    end
end