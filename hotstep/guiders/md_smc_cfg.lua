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

-- MD SMC-CFG Guidance v1.0 — Adaptive Entropy-Gated Sliding Mode Control
-- MDMAchine | A&E Concepts © 2026
--
-- Port of md_smc_cfg_core.py compute_smc_guidance() to HOT-Step-CPP Lua.
--
-- WHAT THIS DOES:
--   Applies Sliding Mode Control (SMC) theory to the CFG guidance trajectory.
--   SMC is a nonlinear control technique that forces the system state onto
--   a predefined surface and holds it there despite disturbances.
--
--   SLIDING SURFACE:
--     s(t) = e_dot(t) + lambda * e(t)
--     where e(t) = cond - uncond (semantic error signal)
--     and e_dot = finite difference e(t) - e(t-1)
--
--   MOMENTUM SMOOTHING:
--     s_smoothed = alpha * s_prev + (1-alpha) * s_raw
--     Acts as a physical shock absorber against numerical chattering.
--
--   ADAPTIVE GAIN:
--     k_adaptive = k_base * (1 + gamma * rms_energy(e))
--     Increases corrective force when the error signal diverges wildly.
--
--   THERMODYNAMIC SOFT-SWITCHING:
--     delta_e = -k_adaptive * tanh(beta * s_smoothed)
--     Replaces hard sign() with tunable tanh curve for seamless landing.
--
--   FINAL:
--     guided = uncond + w * (e + delta_e)
--
--   100% modality agnostic — operates on flat tensor data.
--
-- PARAMS:
--   lambda      — sliding surface shape parameter
--   k_gain      — base switching control gain
--   alpha_mom   — momentum buffer (0-1) for chattering prevention
--   gamma_ent   — entropy-gating multiplier for adaptive gain
--   beta_soft   — soft-switching curve slope
-- ============================================================================

guidance = {
    name        = "md_smc_cfg",
    display     = "MD SMC-CFG (Sliding Mode Control)",
    description = "AEG-SMC: sliding surface s = e_dot + lambda*e, momentum smoothing, adaptive gain from RMS energy, tanh soft-switching. 100% modality agnostic. Port of md_smc_cfg_core v1.0.",
    params      = {
        {
            key     = "lambda_val",
            type    = "slider",
            label   = "Lambda (Surface Shape)",
            default = 1.0,
            min     = 0.1,
            max     = 5.0,
            step    = 0.1,
            hint    = "Sliding surface shape. Higher=faster convergence but more aggressive. 1.0=standard.",
        },
        {
            key     = "k_gain",
            type    = "slider",
            label   = "K Gain (Switching)",
            default = 0.5,
            min     = 0.01,
            max     = 2.0,
            step    = 0.05,
            hint    = "Base switching control gain. Higher=stronger correction. 0.5=moderate.",
        },
        {
            key     = "alpha_mom",
            type    = "slider",
            label   = "Momentum",
            default = 0.8,
            min     = 0.0,
            max     = 0.99,
            step    = 0.05,
            hint    = "Surface EMA smoothing. 0=no history, 0.8=heavy damping. Prevents chattering.",
        },
        {
            key     = "gamma_ent",
            type    = "slider",
            label   = "Entropy Gate",
            default = 1.0,
            min     = 0.0,
            max     = 5.0,
            step    = 0.25,
            hint    = "Adaptive gain multiplier from RMS error energy. 0=fixed gain, 1=standard, 3=aggressive.",
        },
        {
            key     = "beta_soft",
            type    = "slider",
            label   = "Soft-Switch Slope",
            default = 2.0,
            min     = 0.5,
            max     = 10.0,
            step    = 0.5,
            hint    = "tanh curve steepness. Lower=smoother landing, higher=sharper switching. 2.0=standard.",
        },
    },
}

-- ── State ────────────────────────────────────────────────────────────────────

local _e_prev  = nil   -- previous error signal (table, 0-indexed)
local _s_prev  = nil   -- previous smoothed surface (table, 0-indexed)
local _last_n  = 0

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n       = Oc * T
    local lam     = (params and params.lambda_val) or 1.0
    local k_base  = (params and params.k_gain)     or 0.5
    local alpha   = (params and params.alpha_mom)   or 0.8
    local gamma   = (params and params.gamma_ent)   or 1.0
    local beta    = (params and params.beta_soft)   or 2.0
    local w       = guidance_scale

    -- Reset state on new generation
    if n ~= _last_n then
        _e_prev = nil
        _s_prev = nil
        _last_n = n
    end

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    -- 1. Current error signal: e(t) = cond - uncond
    local e_t = {}
    for i = 0, n - 1 do
        e_t[i] = pred_cond[i] - pred_uncond[i]
    end

    -- Initialize previous states on first step
    if _e_prev == nil then
        _e_prev = {}
        for i = 0, n - 1 do _e_prev[i] = e_t[i] end
    end
    if _s_prev == nil then
        _s_prev = {}
        for i = 0, n - 1 do _s_prev[i] = 0.0 end
    end

    -- 2. RMS energy of error → adaptive gain
    local rms_sq = 0.0
    for i = 0, n - 1 do rms_sq = rms_sq + e_t[i] * e_t[i] end
    local rms = math.sqrt(rms_sq / n + EPSILON)
    local k_adaptive = k_base * (1.0 + gamma * rms)

    -- 3. Sliding surface: s_raw = (e_t - e_prev) + lambda * e_prev
    -- 4. Momentum smoothing: s = alpha * s_prev + (1-alpha) * s_raw
    local s_t = {}
    for i = 0, n - 1 do
        local s_raw = (e_t[i] - _e_prev[i]) + lam * _e_prev[i]
        s_t[i] = alpha * _s_prev[i] + (1.0 - alpha) * s_raw
    end

    -- 5. Thermodynamic soft-switching: delta_e = -k * tanh(beta * s)
    -- 6. Final: guided = uncond + w * (e + delta_e)
    for i = 0, n - 1 do
        local delta = -k_adaptive * math.tanh(beta * s_t[i])
        result[i] = pred_uncond[i] + w * (e_t[i] + delta)
    end

    -- Update state
    _e_prev = e_t
    _s_prev = s_t
end
