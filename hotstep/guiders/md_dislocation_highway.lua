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

-- MD Dislocation Highway Guidance v1.0 — SG-TCL Structural Guidance
-- MDMAchine | A&E Concepts © 2026
--
-- Port of dislocation_highway_core.py to HOT-Step-CPP Lua guidance.
-- Adapted from 2D spatial gradients + avg_pool2d to 1D temporal operations.
--
-- WHAT THIS DOES:
--   Detects structural "highways" in the latent (continuous high-gradient
--   lines) and applies shielded corrections along them when the trajectory
--   drifts away from previous step directions.
--
--   1. DISLOCATION DETECTION (1D temporal adaptation):
--      Per-channel temporal gradient magnitude → edge map.
--
--   2. HIGHWAY IDENTIFICATION:
--      Python: avg_pool2d on edge map (coherence_length kernel).
--      1D: sliding window average on per-channel edge magnitudes.
--      Highways = regions where edges persist across multiple temporal frames.
--
--   3. SG-TCL SHIELDING:
--      Cosine similarity between current velocity and history buffer.
--      When similarity drops below sgtcl_threshold → trajectory drift detected.
--      Shielding factor = clock_shielding * normalized drift intensity.
--
--   4. CORRECTION:
--      local_flow_avg (3-point temporal average of velocity) compared to
--      raw velocity. Correction vector = local_avg - current, masked by
--      highway_map * shielding_factor. Result: drift is corrected only
--      along structural highways where shielding detects divergence.
--
-- STATEFUL: maintains a rolling history buffer of velocity predictions
-- (CONST_HISTORY_DEPTH=3) for the SG-TCL cosine similarity check.
--
-- PARAMS:
--   defect_attraction  — highway-directed velocity boost
--   clock_shielding    — SG-TCL correction strength on drift detection
--   coherence_length   — sliding window for highway identification
--   sgtcl_threshold    — cosine similarity below which drift correction fires
-- ============================================================================

guidance = {
    name        = "md_dislocation_highway",
    display     = "MD Dislocation Highway (SG-TCL)",
    description = "Structural highway detection + cosine-drift shielding. Corrects trajectory along temporal highways when drift exceeds threshold. Port of dislocation_highway_core v1.0.",
    params      = {
        {
            key     = "defect_attraction",
            type    = "slider",
            label   = "Defect Attraction",
            default = 0.3,
            min     = 0.0,
            max     = 2.0,
            step    = 0.05,
            hint    = "Highway-directed velocity boost. How much extra push along detected highways.",
        },
        {
            key     = "clock_shielding",
            type    = "slider",
            label   = "Clock Shielding",
            default = 0.5,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "SG-TCL correction strength when trajectory drift detected. 0.5=moderate.",
        },
        {
            key     = "coherence_length",
            type    = "slider",
            label   = "Coherence Length",
            default = 5,
            min     = 3,
            max     = 15,
            step    = 2,
            hint    = "Sliding window size for highway identification. Larger=longer highways required. Must be odd.",
        },
        {
            key     = "sgtcl_threshold",
            type    = "slider",
            label   = "SGTCL Threshold",
            default = 0.85,
            min     = 0.5,
            max     = 0.99,
            step    = 0.01,
            hint    = "Cosine similarity threshold for drift detection. Lower=more sensitive (more corrections).",
        },
    },
}

-- ── State ────────────────────────────────────────────────────────────────────

local HISTORY_DEPTH = 3
local _history      = {}   -- rolling buffer of velocity tables
local _last_n       = 0

local EPSILON = 1e-6

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Sliding window average on a flat array, per-channel aware
local function sliding_avg(arr, n, Oc, T, win)
    local out = {}
    local half = math.floor(win / 2)
    for ch = 0, Oc - 1 do
        local base = ch * T
        for ti = 0, T - 1 do
            local sum = 0.0
            local count = 0
            for j = -half, half do
                local idx = ti + j
                if idx >= 0 and idx < T then
                    sum = sum + arr[base + idx]
                    count = count + 1
                end
            end
            out[base + ti] = sum / count
        end
    end
    return out
end

-- Cosine similarity between two flat arrays
local function cosine_sim(a, b, n)
    local dot = 0.0
    local na  = 0.0
    local nb  = 0.0
    for i = 0, n - 1 do
        dot = dot + a[i] * b[i]
        na  = na  + a[i] * a[i]
        nb  = nb  + b[i] * b[i]
    end
    na = math.sqrt(na + EPSILON)
    nb = math.sqrt(nb + EPSILON)
    return clamp(dot / (na * nb), -1.0, 1.0)
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n        = Oc * T
    local defect   = (params and params.defect_attraction) or 0.3
    local shield   = (params and params.clock_shielding)   or 0.5
    local coh_len  = math.floor((params and params.coherence_length) or 5)
    local sg_thr   = (params and params.sgtcl_threshold)   or 0.85

    -- Ensure odd coherence length
    if coh_len % 2 == 0 then coh_len = coh_len + 1 end

    -- Reset on new generation
    if n ~= _last_n then
        _history = {}
        _last_n = n
    end

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    -- Current velocity (as table)
    local velocity = {}
    for i = 0, n - 1 do
        velocity[i] = (pred_cond[i] - pred_uncond[i]) * guidance_scale
    end

    -- 1. Dislocation detection: per-channel temporal gradient
    local edges = {}
    for ch = 0, Oc - 1 do
        local base = ch * T
        for ti = 0, T - 1 do
            local grad = (ti < T-1) and math.abs(pred_cond[base+ti+1] - pred_cond[base+ti]) or 0.0
            edges[base + ti] = grad
        end
    end

    -- 2. Highway identification: sliding window average on edges
    local highway = sliding_avg(edges, n, Oc, T, coh_len)
    -- Normalize highway map to [0, 1]
    local hw_max = 0.0
    for i = 0, n - 1 do
        if highway[i] > hw_max then hw_max = highway[i] end
    end
    hw_max = hw_max + EPSILON
    for i = 0, n - 1 do highway[i] = highway[i] / hw_max end

    -- 3. SG-TCL shielding: cosine similarity against history
    local shielding = {}
    for i = 0, n - 1 do shielding[i] = 0.0 end

    if #_history > 0 then
        local prev = _history[#_history]
        local sim = cosine_sim(velocity, prev, n)
        if sim < sg_thr then
            -- Drift detected: compute per-element shielding
            local drift_intensity = clamp((sg_thr - sim) / (1.0 - sg_thr + EPSILON), 0.0, 1.0)
            local sf = shield * drift_intensity
            for i = 0, n - 1 do shielding[i] = sf end
        end
    end

    -- Update history buffer
    table.insert(_history, velocity)
    while #_history > HISTORY_DEPTH do table.remove(_history, 1) end

    -- 4. Correction: local flow average vs raw velocity, masked by highway * shielding
    local local_avg = sliding_avg(velocity, n, Oc, T, 3)

    for i = 0, n - 1 do
        local correction = local_avg[i] - velocity[i]
        local mask = highway[i] * shielding[i]
        local corrected_vel = velocity[i] + correction * mask

        -- Highway-directed boost
        local boosted = corrected_vel * (1.0 + highway[i] * defect * 0.2)

        result[i] = pred_uncond[i] + boosted
    end
end
