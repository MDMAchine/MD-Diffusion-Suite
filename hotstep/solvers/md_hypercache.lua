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

-- MD HyperCache Solver v1.0 — SCT Entropy-Adaptive Step Caching
-- MDMAchine | A&E Concepts © 2026
--
-- Port of hypercache_core.py evaluate_cache_decision() + calculate_sct_entropy()
-- to HOT-Step-CPP Lua owns_loop solver.
--
-- WHAT THIS DOES:
--   Reduces model evaluations by detecting when consecutive steps produce
--   nearly identical velocity predictions. On "stable" steps (low entropy
--   delta), the previous velocity is reused instead of calling model_fn.
--
--   SCT (Spectral Coherence Tracking):
--     entropy = Shannon_H(softmax(|xt|))
--     delta   = |entropy_current - entropy_previous|
--
--   CACHE DECISION:
--     If delta < threshold → CACHE HIT: skip model_fn, reuse previous vt
--     If delta >= threshold → CACHE MISS: evaluate model_fn, update cache
--
--   MODES:
--     Interval_Fixed: legacy mode, skips every 3rd step regardless of content
--     SCT_Adaptive:   entropy-delta driven (recommended)
--
--   The first step is always a cache miss (no previous entropy to compare).
--   Cached steps still advance xt via Euler with the cached velocity.
--
-- WHY owns_loop:
--   The step() contract always calls model_fn before invoking the solver.
--   HyperCache needs to decide WHETHER to call model_fn at all, which
--   requires controlling the loop.
--
-- PARAMS:
--   mode       — Interval_Fixed or SCT_Adaptive
--   threshold  — entropy delta below which model_fn is skipped
--   min_skip   — minimum steps between forced model evaluations (safety)
-- ============================================================================

solver = {
    name        = "md_hypercache",
    display     = "MD HyperCache (SCT Step Caching)",
    description = "Entropy-adaptive model evaluation caching. Skips model_fn on stable steps (low Shannon entropy delta). Reduces NFE without quality loss. owns_loop.",
    nfe         = 0,
    order       = 1,
    stateful    = true,
    stochastic  = false,
    owns_loop   = true,
    params      = {
        {
            key     = "mode",
            type    = "select",
            label   = "Cache Mode",
            default = "SCT_Adaptive",
            options = {
                { value = "SCT_Adaptive",  label = "SCT Adaptive (Entropy Delta)" },
                { value = "Interval_Fixed", label = "Interval Fixed (Every 3rd)" },
            },
            hint = "SCT: content-aware caching from entropy. Fixed: skip every 3rd step blindly.",
        },
        {
            key     = "threshold",
            type    = "slider",
            label   = "Entropy Threshold",
            default = 0.05,
            min     = 0.001,
            max     = 0.5,
            step    = 0.005,
            hint    = "Entropy delta below which step is cached. Lower=fewer cache hits (more evals). 0.05=standard.",
            visible_when = { key = "mode", equals = "SCT_Adaptive" },
        },
        {
            key     = "max_consecutive_cache",
            type    = "slider",
            label   = "Max Consecutive Cache",
            default = 2,
            min     = 1,
            max     = 5,
            step    = 1,
            hint    = "Maximum consecutive cached steps before forcing a model evaluation. Safety guard.",
        },
    },
}

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Shannon entropy via softmax probability (matches Python's calculate_sct_entropy)
local function sct_entropy(xt, n)
    -- Find max for numerical stability in softmax
    local mx = xt[0]
    for i = 1, n - 1 do
        local v = xt[i]
        if v > mx then mx = v end
    end

    -- Softmax → probabilities → Shannon H
    local sum_exp = 0.0
    for i = 0, n - 1 do
        sum_exp = sum_exp + math.exp(xt[i] - mx)
    end
    sum_exp = sum_exp + EPSILON

    local H = 0.0
    for i = 0, n - 1 do
        local p = math.exp(xt[i] - mx) / sum_exp
        if p > EPSILON then
            H = H - p * math.log(p)
        end
    end

    if H ~= H then return 0.0 end  -- NaN guard
    return H
end

function sample(xt, vt_buf, schedule, n, model_fn)
    local mode       = (params and params.mode)       or "SCT_Adaptive"
    local threshold  = (params and params.threshold)  or 0.05
    local max_consec = math.floor((params and params.max_consecutive_cache) or 2)

    local ns = #schedule

    -- Cache state
    local prev_entropy     = nil
    local cached_vt        = nil   -- plain table [0..n-1], last model output
    local consecutive_hits = 0
    local total_hits       = 0
    local total_evals      = 0

    for step_i = 1, ns do
        local t_curr = schedule[step_i]
        local t_next = (step_i < ns) and schedule[step_i + 1] or 0.0

        -- Compute entropy of current latent
        local cur_entropy = sct_entropy(xt, n)

        -- Cache decision
        local use_cache = false

        if cached_vt ~= nil then  -- need at least one prior eval
            if mode == "Interval_Fixed" then
                -- Skip every 3rd step
                if step_i % 3 ~= 0 then
                    use_cache = true
                end
            else
                -- SCT_Adaptive: entropy delta
                if prev_entropy ~= nil then
                    local delta = math.abs(cur_entropy - prev_entropy)
                    if delta < threshold then
                        use_cache = true
                    end
                end
            end

            -- Safety: force eval after max_consec cached steps
            if consecutive_hits >= max_consec then
                use_cache = false
            end
        end

        if use_cache then
            -- CACHE HIT: write cached velocity to vt_buf
            for i = 0, n - 1 do vt_buf[i] = cached_vt[i] end
            consecutive_hits = consecutive_hits + 1
            total_hits = total_hits + 1
        else
            -- CACHE MISS: evaluate model
            model_fn(xt, t_curr)
            -- Snapshot velocity for cache
            cached_vt = {}
            for i = 0, n - 1 do cached_vt[i] = vt_buf[i] end
            consecutive_hits = 0
            total_evals = total_evals + 1
        end

        prev_entropy = cur_entropy

        -- Euler advance
        if step_i < ns then
            local dt = t_next - t_curr
            for i = 0, n - 1 do
                xt[i] = xt[i] + dt * vt_buf[i]
            end
            if on_step(step_i - 1, t_curr, t_next) then return end
        else
            -- Final step: predict x0
            for i = 0, n - 1 do
                xt[i] = xt[i] - t_curr * vt_buf[i]
            end
        end
    end

    -- Console diagnostic
    print(string.format("[MD HyperCache] mode=%s | evals=%d cached=%d (%.0f%% saved)",
        mode, total_evals, total_hits,
        total_hits / math.max(total_hits + total_evals, 1) * 100))
end
