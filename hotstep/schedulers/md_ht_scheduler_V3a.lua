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

-- MD HT Scheduler V3 -- HAP + TPT Thermodynamic Timestep Schedule
--                       with Auto-Shift Low-Step Compensation
--
-- WHAT IT DOES
--   Generates a non-uniform sigma schedule for flow-matching diffusion by
--   combining two thermodynamic priors:
--     HAP (kinetic + damping) front-loads steps toward high sigma so the
--       early denoise gets more resolution where structure is formed.
--     TPT (phase transition + intensity) clusters steps around a critical
--       temperature (sigma fraction) to concentrate work in the transition
--       band where perceptual detail crystallizes.
--   A dense CDF is integrated over the combined density and inverted with
--   sub-index interpolation, so the sample spacing is smooth (no stair-step)
--   and the CDF is only recomputed when the shape params change.
--   A final shift warp reshapes the whole schedule globally, either manually
--   or via the V3 auto-shift compensator (see below).
--
-- V3 NEW: AUTO-SHIFT COMPENSATION (auto_shift_ref)
--   Motivation: models tuned for a fixed reference step count (MM3 = 30)
--   degrade at low step counts in a specific way. With a uniform-ish
--   schedule and too few steps, the high-sigma region gets skimmed. On
--   models that denoise L/R channel halves independently (MM3), that
--   under-resolves low-frequency structure and lets the two channels do
--   separate random walks -- audible as thin, phasey, decorrelated stereo
--   with weak bass (measured: -8 dB at 60 Hz mid, L/R corr -0.07 vs +0.77
--   at 30 steps).
--   Fix: shift = (ref - 1) / (steps - 1). At steps==ref this is 1.0 (no-op).
--   At lower counts it warps spacing so short runs preserve the reference
--   trajectory's high-sigma dwell time -- bass and stereo correlation come
--   back. Ear-validated 8 to 30 steps; below 8 is extrapolation.
--   Tuning signature: muddy/smeared = shift too high, thin/wide = too low.
--
-- USAGE
--   auto_shift_ref = 0  : off. Manual Shift Warp slider is used (v4.1 behavior).
--   auto_shift_ref = N  : auto mode. Manual Shift is ignored. Set N to the
--                         step count the target model was tuned at (MM3 = 30).
--   Formula clamps auto shift to [0.5, 8.0] to stay in the warp's safe range.
--
-- Changelog:
--   V3 (v4.2)  Added auto_shift_ref for automatic low-step compensation.
--              Hardened shift fallback chain (params.shift or arg or 1.0)
--              so no branch can produce nil arithmetic.
--   V2 (v4.1)  Sub-index CDF interpolation, zero-compute parameter caching.

scheduler = {
    name        = "md_ht_scheduler V3",
    display     = "MD HT Scheduler (HAP+TPT) V3",
    description = "Thermodynamic timestep schedule: HAP kinetic front-loading + TPT phase transition clustering with sub-index CDF interpolation. V3 adds auto-shift compensation for low step counts (restores bass and L/R correlation on models tuned for a fixed reference step count, e.g. MM3=30).",
    params      = {
        { key = "kinetic_energy",   type = "slider", label = "Kinetic Energy",    default = 0.3,  min = 0.0,  max = 3.0,  step = 0.05, hint = "HAP leading-edge sharpness. 0=uniform, 0.3=standard, 2+=aggressive front-loading" },
        { key = "damping_friction", type = "slider", label = "Damping Friction",  default = 2.2,  min = 0.0,  max = 6.0,  step = 0.1,  hint = "HAP tail compression rate. Higher = steps cluster tighter at the front" },
        { key = "critical_temp",    type = "slider", label = "Critical Temp",     default = 0.6,  min = 0.05, max = 0.95, step = 0.05, hint = "TPT phase transition center (fraction of sigma range). Steps cluster here." },
        { key = "phase_intensity",  type = "slider", label = "Phase Intensity",   default = 1.0,  min = 0.0,  max = 3.0,  step = 0.1,  hint = "TPT gravity well strength. 0=off, 1=moderate, 2+=strong clustering" },
        { key = "dense_steps",      type = "slider", label = "CDF Resolution",    default = 1000, min = 200,  max = 5000, step = 100,  hint = "Resolution of the integration grid." },
        { key = "shift",            type = "slider", label = "Shift Warp",        default = 1.0,  min = 0.5,  max = 8.0,  step = 0.1,  hint = "Global warp applied after HT. Ignored when Auto-Shift Ref > 0." },
        { key = "auto_shift_ref",   type = "slider", label = "Auto-Shift Ref",    default = 0,    min = 0,    max = 60,   step = 1,    hint = "0=off (use manual Shift). Set to reference step count the model was tuned for (MM3=30). Auto-computes shift=(ref-1)/(steps-1) to restore bass and L/R correlation at low step counts. Overrides manual Shift when > 0." },
    },
}

-- Hoisted Buffers & Cache ----------------------------------------------------

local EPSILON = 1e-6
local MIN_TPT = 0.1

local _cache = { ke = -1, df = -1, tc = -1, pi = -1, dense_n = -1 }
local _dense = {}
local _cdf   = {}
local _sigmas = {}
local _last_num_steps = -1

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Core Schedule Builder ------------------------------------------------------

local function build_ht_schedule(num_steps, shift, ke, df, tc_frac, pi, dense_n)
    local sigma_max = 1.0
    local sigma_min = 0.0

    -- Only rebuild the dense grid and CDF if the UI parameters changed
    if ke ~= _cache.ke or df ~= _cache.df or tc_frac ~= _cache.tc or pi ~= _cache.pi or dense_n ~= _cache.dense_n then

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
            local d_tpt = 1.0 / (dist_tc + MIN_TPT) ^ pi

            running = running + d_hap * d_tpt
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

-- Required schedule() function -----------------------------------------------

function schedule(output, num_steps, shift_val)
    local ke        = (params and params.kinetic_energy)   or 0.3
    local df        = (params and params.damping_friction) or 2.2
    local tc_frac   = (params and params.critical_temp)    or 0.6
    local pi_       = (params and params.phase_intensity)  or 1.0
    local dense_n   = math.floor((params and params.dense_steps)    or 1000)
    local manual_sh = (params and params.shift)            or shift_val or 1.0
    local ref       = math.floor((params and params.auto_shift_ref) or 0)

    -- Auto-shift compensation: overrides manual shift when ref > 0.
    -- Formula: shift = (ref - 1) / (steps - 1). At steps==ref this is 1.0 (no-op).
    -- At lower step counts it redistributes timestep spacing to preserve the
    -- high-sigma dwell time of the reference trajectory, which restores
    -- low-frequency structure and stereo correlation on models that denoise
    -- L/R halves independently (MM3).
    local sh = manual_sh
    if ref > 0 and num_steps > 1 then
        sh = (ref - 1) / (num_steps - 1)
        if sh < 0.5 then sh = 0.5 end   -- clamp to slider range for safety
        if sh > 8.0 then sh = 8.0 end
    end

    local sigmas = build_ht_schedule(num_steps, sh, ke, df, tc_frac, pi_, dense_n)

    for i = 0, num_steps - 1 do
        output[i] = sigmas[i]
    end
end
