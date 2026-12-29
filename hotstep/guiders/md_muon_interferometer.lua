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

-- MD Muon Interferometer Guidance v1.0 — Pulsed Interference + Temporal Edge Boost
-- MDMAchine | A&E Concepts © 2026
--
-- Port of muon_interferometer_core.py to HOT-Step-CPP Lua guidance.
-- Adapted from 2D spatial gradients to 1D temporal gradients for audio latents.
--
-- WHAT THIS DOES:
--   1. PULSE WAVEFORM: sin²(phase) modulation from sigma. Creates periodic
--      guidance intensity oscillation — "laser pulse" that fires at specific
--      sigma positions. Full intensity at pulse peaks, zero at troughs.
--
--   2. INTERFERENCE FRINGES (1D temporal adaptation):
--      Python uses H×W spatial gradients to detect edges and boost them.
--      Audio adaptation: per-channel temporal gradient |x[t] - x[t+1]|
--      detects transient boundaries in the latent timeline. Normalized to
--      [0,1], scaled by interference_omega. Boosts velocity at edges.
--
--   3. VACUUM DECAY PREVENTION:
--      Prevents latent signal loss by enforcing a magnitude floor at 50%
--      of the per-channel baseline RMS. Rescales elements below floor.
--
-- PARAMS:
--   pulse_intensity       — how much the pulse waveform boosts velocity
--   pulse_frequency       — oscillation frequency of the pulse
--   interference_omega    — edge-boost strength from temporal gradients
--   vacuum_decay_prevention — enforce magnitude floor
-- ============================================================================

guidance = {
    name        = "md_muon_interferometer",
    display     = "MD Muon Interferometer (Pulsed Interference)",
    description = "Sin² pulse waveform + temporal edge boosting + vacuum decay floor. 1D audio adaptation of spatial interference fringes. Port of muon_interferometer_core v1.0.",
    params      = {
        {
            key     = "pulse_intensity",
            type    = "slider",
            label   = "Pulse Intensity",
            default = 0.3,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "How much the sin² pulse boosts guidance velocity. 0.3=subtle, 1.0=strong.",
        },
        {
            key     = "pulse_frequency",
            type    = "slider",
            label   = "Pulse Frequency",
            default = 2.0,
            min     = 0.5,
            max     = 10.0,
            step    = 0.5,
            hint    = "Oscillation frequency. Higher=more pulses across the sigma range.",
        },
        {
            key     = "interference_omega",
            type    = "slider",
            label   = "Interference Omega",
            default = 0.3,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Temporal edge-boost strength. 0=off. 0.3=subtle transient enhancement.",
        },
        {
            key     = "vacuum_decay_prevention",
            type    = "toggle",
            label   = "Vacuum Decay Prevention",
            default = true,
            hint    = "Enforce magnitude floor at 50% of channel baseline. Prevents signal collapse.",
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
    local n         = Oc * T
    local p_int     = (params and params.pulse_intensity)  or 0.3
    local p_freq    = (params and params.pulse_frequency)  or 2.0
    local omega     = (params and params.interference_omega) or 0.3
    local vac_on    = (params and params.vacuum_decay_prevention)
    if vac_on == nil then vac_on = true end

    local sigma = t_curr or 0.5

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    -- 1. Pulse waveform: sin²(sigma/(sigma+1) * freq * 2π)
    local t = sigma / (sigma + 1.0)
    local phase = t * p_freq * 2.0 * math.pi
    local pulse = math.sin(phase) ^ 2

    -- 2. Interference fringes: per-channel temporal gradient
    if omega > 0.0 then
        -- Compute temporal edge strength per element
        local edge = {}
        local edge_max = 0.0
        for ch = 0, Oc - 1 do
            for ti = 0, T - 1 do
                local idx = ch * T + ti
                local next_idx = ch * T + math.min(ti + 1, T - 1)
                local grad = math.abs(pred_cond[idx] - pred_cond[next_idx])
                edge[idx] = grad
                if grad > edge_max then edge_max = grad end
            end
        end
        -- Normalize to [0, 1]
        edge_max = edge_max + EPSILON
        for i = 0, n - 1 do
            local e_norm = edge[i] / edge_max
            local boost = 1.0 + e_norm * omega
            -- Velocity = result - uncond
            local vel = result[i] - pred_uncond[i]
            result[i] = pred_uncond[i] + vel * boost
        end
    end

    -- 3. Apply pulse
    if p_int > 0.0 and pulse > 0.001 then
        for i = 0, n - 1 do
            local vel = result[i] - pred_uncond[i]
            result[i] = pred_uncond[i] + vel * (1.0 + pulse * p_int)
        end
    end

    -- 4. Vacuum decay prevention: per-channel magnitude floor
    if vac_on then
        for ch = 0, Oc - 1 do
            -- Compute channel RMS
            local rms_sq = 0.0
            for ti = 0, T - 1 do
                local v = result[ch * T + ti]
                rms_sq = rms_sq + v * v
            end
            local rms = math.sqrt(rms_sq / T + EPSILON)
            local floor = rms * 0.5

            -- Enforce floor
            for ti = 0, T - 1 do
                local idx = ch * T + ti
                local mag = math.abs(result[idx])
                if mag < floor and mag > EPSILON then
                    result[idx] = result[idx] * (floor / mag)
                end
            end
        end
    end
end
