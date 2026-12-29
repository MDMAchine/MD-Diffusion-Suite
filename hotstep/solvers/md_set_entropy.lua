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

-- MD SET Solver v1.0 — Semantic Entropy Trajectory (Dynamic Step-Sizing)
-- MDMAchine | A&E Concepts © 2026
--
-- Port of set_entropy_core.py calculate_dynamic_step() to HOT-Step-CPP
-- Lua owns_loop solver.
--
-- WHAT THIS DOES:
--   Standard solvers use fixed dt from the scheduler. SET measures the model's
--   confidence at each step and adjusts dt dynamically:
--
--   variance = MSE(eps_current, eps_previous)
--   entropy  = tanh(variance * sensitivity)    [0=confident, 1=confused]
--   mult     = max_mult - entropy * (max_mult - min_mult)
--   dt       = base_dt * mult
--
--   HIGH VARIANCE (confused model) → small multiplier → micro-steps
--   LOW VARIANCE  (confident model) → large multiplier → macro-leaps
--
--   The schedule provides the baseline trajectory. SET warps step sizes
--   within that trajectory based on model feedback. Total sigma distance
--   is NOT preserved — the solver may finish early or overshoot depending
--   on model behavior. Sigma is clamped to never go below 0.
--
-- WHY owns_loop:
--   The step() contract receives a fixed (t_curr, t_prev) pair — dt is
--   predetermined. SET needs to compute dt from model outputs before
--   deciding the next sigma, so it must control the loop.
--
-- PARAMS:
--   sensitivity  — how aggressively to react to variance (MSE scaling)
--   min_step_mult — minimum dt multiplier (confused → micro-step)
--   max_step_mult — maximum dt multiplier (confident → macro-leap)
-- ============================================================================

solver = {
    name        = "md_set_entropy",
    display     = "MD SET (Semantic Entropy Trajectory)",
    description = "Dynamic step-sizing: MSE between consecutive predictions → tanh-normalized entropy → adaptive dt. Confused model = micro-steps, confident = macro-leaps. owns_loop.",
    nfe         = 1,
    order       = 1,
    stateful    = true,
    stochastic  = false,
    owns_loop   = true,
    params      = {
        {
            key     = "sensitivity",
            type    = "slider",
            label   = "Sensitivity",
            default = 1.0,
            min     = 0.1,
            max     = 5.0,
            step    = 0.1,
            hint    = "MSE scaling before tanh. Higher=more reactive to model variance. 1.0=standard.",
        },
        {
            key     = "min_step_mult",
            type    = "slider",
            label   = "Min Step Mult",
            default = 0.5,
            min     = 0.1,
            max     = 1.0,
            step    = 0.05,
            hint    = "Minimum dt multiplier when model is confused. 0.5=half steps.",
        },
        {
            key     = "max_step_mult",
            type    = "slider",
            label   = "Max Step Mult",
            default = 2.0,
            min     = 1.0,
            max     = 4.0,
            step    = 0.25,
            hint    = "Maximum dt multiplier when model is confident. 2.0=double steps.",
        },
    },
}

local EPSILON = 1e-8

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

function sample(xt, vt_buf, schedule, n, model_fn)
    local sens     = (params and params.sensitivity)    or 1.0
    local min_mult = (params and params.min_step_mult)  or 0.5
    local max_mult = (params and params.max_step_mult)  or 2.0

    local ns = #schedule
    local sigma = schedule[1]  -- current sigma (start of trajectory)

    -- Previous velocity snapshot for MSE comparison
    local prev_vt = nil

    for step_i = 1, ns do
        local t_curr = sigma  -- our dynamic sigma (not schedule[step_i] after step 1)

        -- If sigma is essentially zero, we're done
        if t_curr < EPSILON then break end

        -- Evaluate model at current sigma
        -- First: write current sigma's xt state, call model_fn
        model_fn(xt, t_curr)

        -- Snapshot current velocity for MSE comparison
        local cur_vt = {}
        for i = 0, n - 1 do cur_vt[i] = vt_buf[i] end

        -- Compute base dt from schedule
        local t_next_sched = (step_i < ns) and schedule[step_i + 1] or 0.0
        local base_dt = t_next_sched - t_curr  -- negative (descending)

        -- Dynamic step sizing
        local dt = base_dt
        if prev_vt ~= nil and math.abs(base_dt) > EPSILON then
            -- MSE between consecutive velocity predictions
            local mse = 0.0
            for i = 0, n - 1 do
                local d = cur_vt[i] - prev_vt[i]
                mse = mse + d * d
            end
            mse = mse / n

            -- Entropy: tanh(MSE * sensitivity)
            local entropy = math.tanh(mse * sens)

            -- Multiplier: high entropy → small mult, low entropy → large mult
            local mult = max_mult - entropy * (max_mult - min_mult)
            mult = clamp(mult, min_mult, max_mult)

            dt = base_dt * mult
        end

        -- Compute next sigma (clamp to >= 0)
        local t_next = math.max(t_curr + dt, 0.0)

        -- Flow-matching: x_denoised = xt - t_curr * vt
        -- Euler advance: xt_next = xt + (t_next - t_curr) * vt
        local actual_dt = t_next - t_curr
        for i = 0, n - 1 do
            xt[i] = xt[i] + actual_dt * vt_buf[i]
        end

        -- Report step
        if step_i < ns then
            if on_step(step_i - 1, t_curr, t_next) then return end
        end

        -- Update state
        prev_vt = cur_vt
        sigma = t_next
    end

    -- Final: if sigma > 0, do one last prediction to get x0
    if sigma > EPSILON then
        model_fn(xt, sigma)
        for i = 0, n - 1 do
            xt[i] = xt[i] - sigma * vt_buf[i]
        end
    end
end
