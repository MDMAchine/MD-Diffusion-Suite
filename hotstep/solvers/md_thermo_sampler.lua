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

-- MD Thermo Sampler v1.0 — Carnot/Otto Thermodynamic Cycle Solver
-- MDMAchine | A&E Concepts © 2026
--
-- Port of md_thermo_sampler_core.py to HOT-Step-CPP Lua owns_loop solver.
--
-- WHAT THIS DOES:
--   Interleaves standard Euler denoising steps with thermodynamic cycle
--   stages. Every 4 steps form one complete engine cycle:
--
--   CARNOT CYCLE:
--     Stage 0 (HEAT):  Inject Gaussian noise scaled by sqrt(T_hot) × 0.1
--     Stage 1 (WORK):  Standard Euler step (work extraction from latent)
--     Stage 2 (COOL):  3-point avg smoothing (heat rejection to cold reservoir)
--     Stage 3 (WORK):  Standard Euler step
--
--   OTTO CYCLE:
--     Stage 0 (HEAT):  Inject Gaussian noise × 0.15 (isochoric combustion)
--     Stage 1 (COMPRESS): Scale latent toward center (adiabatic compression)
--     Stage 2 (EXPAND):  Scale latent × 1.05 (power stroke)
--     Stage 3 (EXHAUST): 3-point avg smoothing (isochoric rejection)
--
--   HYBRID MODE: Alternates Carnot (even cycles) and Otto (odd cycles).
--
--   HEAT PUMP (optional post-processing):
--     After all cycles complete, applies COP-scaled quality transfer
--     from the conditioning signal to the final output. COP = T_hot / (T_hot - T_cold).
--
-- WHY owns_loop:
--   The thermodynamic stages modify the latent between model evaluations —
--   injecting noise, compressing, smoothing — which the step() contract
--   doesn't support (it only receives velocity and advances).
--
-- PARAMS:
--   cycle_mode      — carnot / otto / hybrid
--   T_hot           — hot reservoir temperature (noise injection scale)
--   T_cold          — cold reservoir temperature (for COP calculation)
--   compression     — Otto compression ratio
--   heat_pump       — enable COP quality transfer at end
-- ============================================================================

solver = {
    name        = "md_thermo_sampler",
    display     = "MD Thermo Sampler (Carnot/Otto Cycle)",
    description = "Thermodynamic cycle solver: 4-stage engine cycles interleaved with Euler steps. Heat injection, compression, expansion, exhaust. Optional heat pump COP post-processing. owns_loop.",
    nfe         = 1,
    order       = 1,
    stateful    = true,
    stochastic  = true,
    owns_loop   = true,
    params      = {
        {
            key     = "cycle_mode",
            type    = "select",
            label   = "Cycle Mode",
            default = "carnot",
            options = {
                { value = "carnot", label = "Carnot" },
                { value = "otto",   label = "Otto" },
                { value = "hybrid", label = "Hybrid (Alternating)" },
            },
            hint = "Carnot: isothermal heat/cool. Otto: adiabatic compress/expand. Hybrid: alternates.",
        },
        {
            key     = "T_hot",
            type    = "slider",
            label   = "T Hot",
            default = 2.0,
            min     = 0.5,
            max     = 10.0,
            step    = 0.25,
            hint    = "Hot reservoir temperature. Scales noise injection amplitude. 2.0=standard.",
        },
        {
            key     = "T_cold",
            type    = "slider",
            label   = "T Cold",
            default = 0.2,
            min     = 0.01,
            max     = 1.0,
            step    = 0.05,
            hint    = "Cold reservoir temperature. Used for Carnot efficiency and COP calculation.",
        },
        {
            key     = "compression",
            type    = "slider",
            label   = "Compression Ratio",
            default = 2.0,
            min     = 1.1,
            max     = 8.0,
            step    = 0.1,
            hint    = "Otto mode: adiabatic compression ratio. Higher=more aggressive latent squeezing.",
        },
        {
            key     = "heat_pump",
            type    = "toggle",
            label   = "Heat Pump (COP)",
            default = false,
            hint    = "Apply COP-scaled quality transfer from conditioning to output after all cycles complete.",
        },
        {
            key     = "seed",
            type    = "slider",
            label   = "Seed",
            default = 42,
            min     = 0,
            max     = 999999,
            step    = 1,
            hint    = "RNG seed for noise injection stages.",
        },
    },
}

local EPSILON = 1e-8
local GAMMA   = 1.4    -- adiabatic index (from Python)

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Seeded LCG + Box-Muller
local function make_rng(seed)
    local state = math.floor(seed) % 2147483647
    if state <= 0 then state = state + 2147483646 end
    return function()
        state = (state * 1664525 + 1013904223) % 2147483648
        return state / 2147483648.0
    end
end

local function normal_sample(rng)
    local u1 = math.max(rng(), EPSILON)
    local u2 = rng()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
end

-- 3-point averaging (temporal smoothing on flat array)
local function smooth3(arr, n)
    local tmp = {}
    for i = 0, n - 1 do
        local prev = (i > 0)     and arr[i-1] or arr[i]
        local next_ = (i < n-1)  and arr[i+1] or arr[i]
        tmp[i] = (prev + arr[i] + next_) / 3.0
    end
    for i = 0, n - 1 do arr[i] = tmp[i] end
end

-- Apply one thermodynamic stage to a plain Lua table (in-place)
local function apply_stage(arr, n, stage, is_carnot, T_hot, comp_ratio, rng)
    if is_carnot then
        if stage == 0 then
            -- Heat injection: Gaussian noise scaled by sqrt(T_hot) * 0.1
            local scale = math.sqrt(T_hot) * 0.1
            for i = 0, n - 1 do
                arr[i] = arr[i] + normal_sample(rng) * scale
            end
        elseif stage == 2 then
            -- Cool: 3-point smoothing (heat rejection)
            smooth3(arr, n)
        end
        -- Stages 1 and 3 are Euler steps (handled by the main loop)
    else
        -- Otto cycle
        if stage == 0 then
            -- Heat: isochoric combustion noise
            for i = 0, n - 1 do
                arr[i] = arr[i] + normal_sample(rng) * 0.15
            end
        elseif stage == 1 then
            -- Compress: scale toward center (adiabatic)
            local scale = 1.0 / math.sqrt(comp_ratio)
            local mean = 0.0
            for i = 0, n - 1 do mean = mean + arr[i] end
            mean = mean / n
            for i = 0, n - 1 do
                arr[i] = mean + (arr[i] - mean) * scale
            end
        elseif stage == 2 then
            -- Expand: power stroke
            for i = 0, n - 1 do arr[i] = arr[i] * 1.05 end
        elseif stage == 3 then
            -- Exhaust: isochoric rejection
            smooth3(arr, n)
        end
    end
end

function sample(xt, vt_buf, schedule, n, model_fn)
    local mode     = (params and params.cycle_mode)  or "carnot"
    local T_hot    = (params and params.T_hot)       or 2.0
    local T_cold   = (params and params.T_cold)      or 0.2
    local comp     = (params and params.compression) or 2.0
    local pump_on  = (params and params.heat_pump)   or false
    local seed     = math.floor((params and params.seed) or 42)

    local ns = #schedule
    local rng = make_rng(seed)

    -- Work in plain tables (convert from FloatArray)
    local x = {}
    for i = 0, n - 1 do x[i] = xt[i] end

    -- Apply initial heat stage (stage 0 of first cycle)
    local is_carnot_first = (mode == "carnot" or mode == "hybrid")
    apply_stage(x, n, 0, is_carnot_first, T_hot, comp, rng)

    -- Write back
    for i = 0, n - 1 do xt[i] = x[i] end

    local cycle_count = 0

    for step_i = 1, ns do
        local t_curr = schedule[step_i]
        local t_next = (step_i < ns) and schedule[step_i + 1] or 0.0

        -- Model evaluation
        model_fn(xt, t_curr)

        -- Euler step: xt += dt * vt
        local dt = t_next - t_curr
        for i = 0, n - 1 do
            xt[i] = xt[i] + dt * vt_buf[i]
        end

        -- Determine which thermo stage to apply NEXT
        local next_step = step_i  -- 0-based for modular arithmetic
        local num_cycles = ns / 4  -- integer division
        local remaining_start = math.floor(num_cycles) * 4

        if next_step < remaining_start then
            local cycle = math.floor(next_step / 4)
            local stage = next_step % 4

            if stage == 0 then cycle_count = cycle_count + 1 end

            local is_carnot = (mode == "carnot") or
                              (mode == "hybrid" and cycle % 2 == 0)

            -- Read xt into table, apply stage, write back
            for i = 0, n - 1 do x[i] = xt[i] end
            apply_stage(x, n, stage, is_carnot, T_hot, comp, rng)
            for i = 0, n - 1 do xt[i] = x[i] end
        end

        -- Report step
        if step_i < ns then
            if on_step(step_i - 1, t_curr, t_next) then return end
        else
            -- Final step: predict x0
            -- xt already advanced by Euler; for final sigma, subtract residual
            if t_next < EPSILON and t_curr > EPSILON then
                model_fn(xt, t_curr)
                for i = 0, n - 1 do
                    xt[i] = xt[i] - t_curr * vt_buf[i]
                end
            end
        end
    end

    -- Heat pump post-processing
    if pump_on then
        -- COP = T_hot / (T_hot - T_cold)
        local cop = clamp(T_hot / (T_hot - T_cold + EPSILON), 1.0, 5.0)

        -- Quality transfer: blend a tiny amount of the mean signal back
        -- This is a simplified version — Python uses cond_tensor variance delta
        -- Here we use xt's own variance as proxy
        local mean = 0.0
        for i = 0, n - 1 do mean = mean + xt[i] end
        mean = mean / n

        local var = 0.0
        for i = 0, n - 1 do
            local d = xt[i] - mean
            var = var + d * d
        end
        var = var / n

        local quality_transfer = cop * var * 0.01
        for i = 0, n - 1 do
            xt[i] = xt[i] + mean * quality_transfer
        end
    end
end
