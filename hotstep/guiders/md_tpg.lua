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

-- MD TPG Guidance v1.0 — Token Perturbation Guidance
-- MDMAchine | A&E Concepts © 2026
--
-- Port of apply_tpg_core.py shuffle_tokens() to HOT-Step-CPP Lua guidance.
--
-- WHAT THIS DOES:
--   Perturbs the unconditional prediction by shuffling temporal segments,
--   then blending the shuffled uncond with the original. This breaks
--   repetitive patterns in the unconditional prediction that can cause
--   the guidance vector (cond - uncond) to become monotonous across steps.
--
--   HOT-Step-CPP ADAPTATION:
--   The Python TPG operates on attention Q tensors [B, T, C] and shuffles
--   the T (sequence) dimension. In HOT-Step-CPP, we don't have attention
--   access, so we apply the same concept to the flat uncond prediction:
--   shuffle temporal segments per channel, then re-compute guidance.
--
--   ALGORITHM:
--     1. Divide each channel's T frames into segments of segment_size
--     2. Deterministically permute the segments (seeded by step + sigma)
--     3. Blend: uncond_perturbed = lerp(uncond, uncond_shuffled, strength)
--     4. Re-compute guided output with perturbed uncond
--
--   protect_first_segments: skip the first N segments (preserves conditioning
--   anchors like [CLS] tokens or start-of-sequence markers).
--
-- PARAMS:
--   perturbation_strength — blend between original and shuffled uncond
--   segment_size          — temporal frames per shuffled segment
--   protect_first         — number of leading segments to skip
--   seed                  — deterministic RNG seed
-- ============================================================================

guidance = {
    name        = "md_tpg",
    display     = "MD TPG (Token Perturbation Guidance)",
    description = "Shuffles temporal segments of uncond prediction to break repetitive guidance patterns. Deterministic segment permutation with blending. Port of apply_tpg_core v1.0.",
    params      = {
        {
            key     = "perturbation_strength",
            type    = "slider",
            label   = "Strength",
            default = 0.3,
            min     = 0.0,
            max     = 1.0,
            step    = 0.05,
            hint    = "Blend between original (0) and shuffled (1) uncond. 0.3=subtle. 1.0=full shuffle.",
        },
        {
            key     = "segment_size",
            type    = "slider",
            label   = "Segment Size",
            default = 4,
            min     = 1,
            max     = 16,
            step    = 1,
            hint    = "Temporal frames per segment. Larger=coarser shuffle. 4=standard.",
        },
        {
            key     = "protect_first",
            type    = "slider",
            label   = "Protect First",
            default = 1,
            min     = 0,
            max     = 4,
            step    = 1,
            hint    = "Number of leading segments to skip (preserve conditioning anchors). 1=standard.",
        },
        {
            key     = "seed",
            type    = "slider",
            label   = "Seed",
            default = 42,
            min     = 0,
            max     = 999999,
            step    = 1,
            hint    = "RNG seed for deterministic segment permutation.",
        },
    },
}

local EPSILON = 1e-6

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Seeded LCG
local function make_rng(seed)
    local state = math.floor(seed) % 2147483647
    if state <= 0 then state = state + 2147483646 end
    return function()
        state = (state * 1664525 + 1013904223) % 2147483648
        return state / 2147483648.0
    end
end

-- Fisher-Yates shuffle on a 1-indexed table using seeded RNG
local function shuffle_table(t, rng)
    local n = #t
    for i = n, 2, -1 do
        local j = math.floor(rng() * i) + 1
        t[i], t[j] = t[j], t[i]
    end
    return t
end

function guide(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)
    local n      = Oc * T
    local str    = (params and params.perturbation_strength) or 0.3
    local seg_sz = math.max(1, math.floor((params and params.segment_size) or 4))
    local prot   = math.max(0, math.floor((params and params.protect_first) or 1))
    local seed   = math.floor((params and params.seed) or 42)

    -- Base APG
    apg(pred_cond, pred_uncond, guidance_scale, result, Oc, T, norm_threshold)

    if str <= 0.0 then return end

    local step = step_idx or 0
    local sigma = t_curr or 0.5

    -- Deterministic seed per step
    local step_seed = seed + step * 7919 + math.floor(sigma * 1000)

    -- Number of segments per channel
    local num_segs = math.floor(T / seg_sz)
    if num_segs <= prot + 1 then return end  -- not enough to shuffle

    -- Build shuffled uncond, then re-compute guidance
    local uncond_shuf = {}
    for i = 0, n - 1 do uncond_shuf[i] = pred_uncond[i] end

    for ch = 0, Oc - 1 do
        local base = ch * T
        local rng = make_rng(step_seed + ch * 1000003)

        -- Build segment index list (1-indexed, skip protected)
        local seg_indices = {}
        for s = prot + 1, num_segs do
            seg_indices[#seg_indices + 1] = s
        end

        -- Shuffle segment indices
        shuffle_table(seg_indices, rng)

        -- Write shuffled segments back
        for new_pos, orig_idx in ipairs(seg_indices) do
            local dst_seg = prot + new_pos  -- 1-indexed destination
            local src_start = (orig_idx - 1) * seg_sz
            local dst_start = (dst_seg - 1) * seg_sz
            for f = 0, seg_sz - 1 do
                local src_i = base + src_start + f
                local dst_i = base + dst_start + f
                if src_i < base + T and dst_i < base + T then
                    uncond_shuf[dst_i] = pred_uncond[src_i]
                end
            end
        end
    end

    -- Blend: perturbed = lerp(original, shuffled, strength)
    -- Re-compute guided output with perturbed uncond
    for i = 0, n - 1 do
        local perturbed = pred_uncond[i] * (1.0 - str) + uncond_shuf[i] * str
        result[i] = perturbed + (pred_cond[i] - perturbed) * guidance_scale
    end
end
