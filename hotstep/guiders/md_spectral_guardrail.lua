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

-- MD Spectral Guardrail Guidance v1.0 — Entropy + AOS Clamping
-- MDMAchine | A&E Concepts © 2026
--
-- Port of spectral_guardrail_core.py to HOT-Step-CPP Lua guidance plugin.
--
-- WHAT THIS DOES:
--   Two-layer guardrail system applied via post_step to the latent:
--
--   LAYER 1: ENTROPY + AOS CLAMPING (calculate_layer1_scale)
--     Shannon entropy of the latent measures information complexity.
--     Low entropy = collapsed/dead latent → apply entropy floor scale.
--     AOS angle = cosine angle between consecutive latent steps.
--     High AOS angle (>45°) = erratic trajectory → apply AOS scale.
--     Final scale = min(entropy_scale, aos_scale) → applied to latent.
--
--   LAYER 2: SPECTRAL DIVERGENCE MONITORING
--     Captures reference FFT spectrum at step 0 (or configurable step).
--     Subsequent steps: measure JS-style spectral divergence from reference.
--     If divergence > threshold, apply a gentle correction scale to nudge
--     the latent back toward the reference spectral distribution.
--
--   Both layers are independent and individually toggleable.
--   Applied via post_step so the main guide() just routes through APG.
--
-- PORT NOTES:
--   FFT not available in Lua sandbox. Spectral divergence approximated via:
--   - Reference: mean absolute value per frequency bucket (via difference)
--   - Divergence: normalized RMS difference of second-order differences
--     (HF content proxy — correlates with spectral centroid drift)
-- ============================================================================

guidance = {
    name        = "md_spectral_guardrail",
    display     = "MD Spectral Guardrail (Entropy + AOS)",
    description = "Two-layer guardrail: entropy floor + AOS angle clamping (Layer 1) and spectral divergence monitoring (Layer 2). Applied via post_step. Port of spectral_guardrail_core v1.0.",
    params      = {
        {
            key     = "layer1_enabled",
            type    = "toggle",
            label   = "Layer 1: Entropy + AOS",
            default = true,
            hint    = "Enable entropy floor + AOS angle clamping. Prevents collapsed or erratic latents.",
        },
        {
            key     = "entropy_sensitivity",
            type    = "slider",
            label   = "Entropy Sensitivity",
            default = 0.8,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "Scale applied when entropy is low (collapsed). 1.0=full floor, 0=off.",
            visible_when = { key = "layer1_enabled", equals = true },
        },
        {
            key     = "entropy_floor",
            type    = "slider",
            label   = "Entropy Floor",
            default = 0.5,
            min     = 0.1,
            max     = 0.9,
            step    = 0.05,
            hint    = "Minimum scale when entropy warning fires.",
            visible_when = { key = "layer1_enabled", equals = true },
        },
        {
            key     = "entropy_warning",
            type    = "slider",
            label   = "Entropy Warning Level",
            default = 5.0,
            min     = 1.0,
            max     = 15.0,
            step    = 0.5,
            hint    = "Entropy below this triggers the floor scale. Tune to your model's healthy entropy range.",
            visible_when = { key = "layer1_enabled", equals = true },
        },
        {
            key     = "aos_strength",
            type    = "slider",
            label   = "AOS Strength",
            default = 0.5,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "Scale applied when AOS angle >45°. 0=off, 1.0=full clamping.",
            visible_when = { key = "layer1_enabled", equals = true },
        },
        {
            key     = "layer2_enabled",
            type    = "toggle",
            label   = "Layer 2: Spectral Divergence",
            default = false,
            hint    = "Monitor spectral distribution drift. Captures reference at step 0, corrects on divergence.",
        },
        {
            key     = "spectral_threshold",
            type    = "slider",
            label   = "Divergence Threshold",
            default = 0.3,
            min     = 0.05,
            max     = 1.0,
            step    = 0.05,
            hint    = "Spectral divergence above this triggers correction. Lower=more sensitive.",
            visible_when = { key = "layer2_enabled", equals = true },
        },
        {
            key     = "spectral_correction",
            type    = "slider",
            label   = "Correction Strength",
            default = 0.1,
            min     = 0.0,
            max     = 0.5,
            step    = 0.01,
            hint    = "Scale applied when divergence exceeds threshold. Keep low (0.1=gentle).",
            visible_when = { key = "layer2_enabled", equals = true },
        },
    },
}

-- ── State ────────────────────────────────────────────────────────────────────

local _ref_hf  = nil   -- reference HF proxy (captured at step 0)
local _prev_xt = nil   -- previous latent for AOS angle
local _last_n  = 0

local EPSILON = 1e-6

-- ── Helpers ──────────────────────────────────────────────────────────────────

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Shannon entropy approximation (abs values → probability → -sum(p*log(p)))
local function shannon_entropy(arr, n)
    local total = 0.0
    for i = 0, n - 1 do
        total = total + math.abs(arr[i]) + 1e-7
    end
    total = total + 1e-8
    local h = 0.0
    for i = 0, n - 1 do
        local p = (math.abs(arr[i]) + 1e-7) / total
        h = h - p * math.log(p)
    end
    if h ~= h then return 1.0 end
    return math.max(0.0, h)
end

-- AOS angle: cosine similarity between two flat arrays → degrees
local function aos_angle(a, b, n)
    local dot = 0.0
    local na  = 0.0
    local nb  = 0.0
    for i = 0, n - 1 do
        dot = dot + a[i] * b[i]
        na  = na  + a[i] * a[i]
        nb  = nb  + b[i] * b[i]
    end
    na = math.sqrt(na); nb = math.sqrt(nb)
    if na < EPSILON or nb < EPSILON then return 90.0 end
    local cos_sim = clamp(dot / (na * nb), -0.999, 0.999)
    return math.acos(cos_sim) * 180.0 / math.pi
end

-- HF proxy: mean absolute second difference (approximates spectral energy)
local function hf_proxy(arr, n)
    if n < 3 then return 0.0 end
    local s = 0.0
    for i = 1, n - 2 do
        s = s + math.abs(2.0 * arr[i] - arr[i-1] - arr[i+1])
    end
    return s / (n - 2)
end

-- Layer 1 scale
local function layer1_scale(entropy, angle, ent_sensitivity, ent_floor, ent_warning, aos_str)
    local entropy_scale = 1.0
    if entropy < ent_warning then
        entropy_scale = ent_floor + (1.0 - ent_floor) * ent_sensitivity
    end

    local aos_scale = 1.0
    if angle > 45.0 then
        local norm_angle = clamp(angle / 180.0, 0.0, 1.0)
        aos_scale = 1.0 - (norm_angle * aos_str)
        aos_scale = math.max(0.4, aos_scale)
    end

    return math.min(entropy_scale, aos_scale)
end

-- ── Required guide() function ─────────────────────────────────────────────────

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    -- Base APG (mandatory)
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
end

-- ── post_step: entropy + AOS + spectral divergence ───────────────────────────

function post_step(xt, t, n, eval_cond, eval_uncond, vt_cond, vt_uncond)
    -- Reset on new generation
    if n ~= _last_n then
        _ref_hf  = nil
        _prev_xt = nil
        _last_n  = n
    end

    local layer1_on     = (params and params.layer1_enabled)     or true
    local ent_sens      = (params and params.entropy_sensitivity) or 0.8
    local ent_floor     = (params and params.entropy_floor)       or 0.5
    local ent_warning   = (params and params.entropy_warning)     or 5.0
    local aos_str       = (params and params.aos_strength)        or 0.5
    local layer2_on     = (params and params.layer2_enabled)      or false
    local spec_thresh   = (params and params.spectral_threshold)  or 0.3
    local spec_corr     = (params and params.spectral_correction) or 0.1

    local cur_step = step_idx or 0

    -- ── LAYER 1: Entropy + AOS ────────────────────────────────────────────────
    if layer1_on then
        local entropy = shannon_entropy(xt, n)

        local angle = 90.0
        if _prev_xt ~= nil then
            angle = aos_angle(xt, _prev_xt, n)
        end

        local scale = layer1_scale(entropy, angle, ent_sens, ent_floor, ent_warning, aos_str)

        if scale < 1.0 then
            for i = 0, n - 1 do
                xt[i] = xt[i] * scale
            end
        end
    end

    -- ── LAYER 2: Spectral divergence ─────────────────────────────────────────
    if layer2_on then
        local cur_hf = hf_proxy(xt, n)

        if cur_step == 0 or _ref_hf == nil then
            -- Capture reference at step 0
            _ref_hf = cur_hf
        else
            -- Measure divergence: normalized absolute difference of HF proxies
            local ref = _ref_hf
            local divergence = math.abs(cur_hf - ref) / (math.max(ref, EPSILON))
            divergence = clamp(divergence, 0.0, 1.0)

            if divergence > spec_thresh then
                -- Apply gentle correction: scale toward reference energy
                local corr_scale = 1.0 - spec_corr * (divergence - spec_thresh)
                corr_scale = clamp(corr_scale, 0.5, 1.0)
                for i = 0, n - 1 do
                    xt[i] = xt[i] * corr_scale
                end
            end
        end
    end

    -- Save current for next step's AOS
    _prev_xt = {}
    for i = 0, n - 1 do _prev_xt[i] = xt[i] end
end
