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

-- MD MBSD Solver v1.0 — Multi-Band Spectral Decay (HF Proxy)
-- MDMAchine | A&E Concepts © 2026
--
-- Port of mbsd_core.py apply_spectral_decay() to HOT-Step-CPP Lua owns_loop solver.
--
-- WHAT THIS DOES:
--   Applies frequency-band-specific amplitude scaling to the denoised prediction
--   at each step. The Python version uses N-dimensional FFT (fftn/ifftn) to
--   isolate low/mid/high frequency bands via a radial frequency grid.
--
--   LUA ADAPTATION (no FFT available in sandbox):
--   Uses a spatial-domain approximation:
--     LOW BAND:  3-point moving average (extracts DC / slowly varying content)
--     HIGH BAND: second-difference proxy |2x[i] - x[i-1] - x[i+1]| (HF content)
--     MID BAND:  residual (original - low - high)
--
--   Each band is scaled by its multiplier, then reconstructed:
--     output = low * low_mult + mid * mid_mult + high * high_mult
--
--   This is applied to the x0 prediction (denoised = xt - t*vt) at each step,
--   then the modified x0 is used for DDIM-style advance.
--
-- WHY owns_loop:
--   Spectral decay operates on the denoised prediction (x0), not on the
--   velocity. The step() contract gives us xt and vt but we need to
--   compute x0 = xt - t*vt, modify x0 spectrally, then advance.
--
-- PARAMS:
--   low_mult    — amplitude multiplier for low-frequency (DC/structure)
--   mid_mult    — amplitude multiplier for mid-frequency (content)
--   high_mult   — amplitude multiplier for high-frequency (detail/texture)
--   crossover_1 — band boundary between low and mid (fraction of bandwidth)
--   crossover_2 — band boundary between mid and high
--   blend       — blend between original and spectrally adjusted x0
-- ============================================================================

solver = {
    name        = "md_mbsd",
    display     = "MD MBSD (Multi-Band Spectral Decay)",
    description = "3-band spectral decay on x0 prediction: low/mid/high amplitude multipliers. Spatial-domain HF proxy (no FFT). DDIM-style advance. owns_loop.",
    nfe         = 1,
    order       = 1,
    stateful    = false,
    stochastic  = false,
    owns_loop   = true,
    params      = {
        {
            key     = "low_mult",
            type    = "slider",
            label   = "Low Band",
            default = 1.0,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Low-frequency (structure/DC) multiplier. 1.0=unity. 0.5=cut bass. 1.5=boost.",
        },
        {
            key     = "mid_mult",
            type    = "slider",
            label   = "Mid Band",
            default = 1.0,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Mid-frequency (content/body) multiplier. 1.0=unity.",
        },
        {
            key     = "high_mult",
            type    = "slider",
            label   = "High Band",
            default = 1.0,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "High-frequency (detail/texture) multiplier. 0.5=smooth. 1.5=sharpen.",
        },
        {
            key     = "blend",
            type    = "slider",
            label   = "Blend",
            default = 1.0,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "Blend between original x0 (0) and spectrally adjusted x0 (1). 1.0=full effect.",
        },
    },
}

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Decompose array into low/mid/high bands using spatial-domain approximation
-- Returns three plain tables (0-indexed, length n)
local function band_decompose(arr, n)
    local low  = {}
    local high = {}
    local mid  = {}

    -- Low band: 3-point moving average
    for i = 0, n - 1 do
        local prev  = (i > 0)    and arr[i-1] or arr[i]
        local next_ = (i < n-1)  and arr[i+1] or arr[i]
        low[i] = (prev + arr[i] + next_) / 3.0
    end

    -- High band: second-difference absolute value (HF proxy)
    high[0] = 0.0
    high[n-1] = 0.0
    for i = 1, n - 2 do
        -- Preserve sign for reconstruction: use signed second-difference
        high[i] = arr[i] - 0.5 * (arr[i-1] + arr[i+1])
    end

    -- Mid band: residual
    for i = 0, n - 1 do
        mid[i] = arr[i] - low[i] - high[i]
    end

    return low, mid, high
end

-- Reconstruct from bands with multipliers
local function band_reconstruct(low, mid, high, n, l_mult, m_mult, h_mult)
    local out = {}
    for i = 0, n - 1 do
        out[i] = low[i] * l_mult + mid[i] * m_mult + high[i] * h_mult
    end
    return out
end

function sample(xt, vt_buf, schedule, n, model_fn)
    local l_mult = (params and params.low_mult)  or 1.0
    local m_mult = (params and params.mid_mult)  or 1.0
    local h_mult = (params and params.high_mult) or 1.0
    local blend  = clamp((params and params.blend) or 1.0, 0.0, 1.0)

    -- Check if effect is identity (all 1.0 or blend 0)
    local is_identity = (blend < EPSILON) or
        (math.abs(l_mult - 1.0) < EPSILON and
         math.abs(m_mult - 1.0) < EPSILON and
         math.abs(h_mult - 1.0) < EPSILON)

    local ns = #schedule

    for step_i = 1, ns do
        local t_curr = schedule[step_i]
        local t_next = (step_i < ns) and schedule[step_i + 1] or 0.0

        -- Model evaluation
        model_fn(xt, t_curr)

        -- Compute x0 = xt - t_curr * vt (flow-matching denoised prediction)
        local x0 = {}
        for i = 0, n - 1 do
            x0[i] = xt[i] - t_curr * vt_buf[i]
        end

        -- Apply spectral decay to x0
        if not is_identity then
            local low, mid, high = band_decompose(x0, n)
            local x0_spec = band_reconstruct(low, mid, high, n, l_mult, m_mult, h_mult)

            -- Blend with original x0
            if blend < 1.0 - EPSILON then
                for i = 0, n - 1 do
                    x0[i] = (1.0 - blend) * x0[i] + blend * x0_spec[i]
                end
            else
                x0 = x0_spec
            end
        end

        -- DDIM-style advance: xt_next = x0 + (t_next/t_curr) * (xt - x0)
        if step_i < ns then
            local ratio = t_next / math.max(t_curr, EPSILON)
            for i = 0, n - 1 do
                xt[i] = x0[i] + ratio * (xt[i] - x0[i])
            end
            if on_step(step_i - 1, t_curr, t_next) then return end
        else
            -- Final step: output x0
            for i = 0, n - 1 do xt[i] = x0[i] end
        end
    end
end
