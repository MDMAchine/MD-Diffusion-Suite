// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace md::clarity {

struct Params {
    float strength        = 0.15f;
    float hf_smooth       = 0.25f;
    float spike_clamp     = 2.5f;
    bool  orthogonal      = true;
    float preserve_energy = 0.0f;
};

inline constexpr float kEpsilon = 1e-8f;

inline void smooth_hf(std::span<float> buf, float blend) {
    const std::size_t n = buf.size();
    if (blend <= 0.0f || n < 3) return;
    float prev = buf[0];
    for (std::size_t i = 0; i < n; ++i) {
        const float next_val = (i + 1 < n) ? buf[i + 1] : buf[i];
        const float curr = buf[i];
        const float smoothed = (prev + curr + next_val) / 3.0f;
        buf[i] = curr * (1.0f - blend) + smoothed * blend;
        prev = curr;
    }
}

inline void clamp_spikes(std::span<float> buf, float threshold) {
    const std::size_t n = buf.size();
    if (threshold <= 0.0f || n == 0) return;
    double mean_abs = 0.0;
    for (float v : buf) mean_abs += std::abs(static_cast<double>(v));
    mean_abs = mean_abs / static_cast<double>(n) + static_cast<double>(kEpsilon);
    const float limit = static_cast<float>(mean_abs * static_cast<double>(threshold));
    for (float& v : buf) {
        v = std::clamp(v, -limit, limit);
    }
}

inline void project_orthogonal(std::span<float> delta, std::span<const float> original) {
    const std::size_t n = std::min(delta.size(), original.size());
    double dot_do = 0.0, dot_oo = 0.0, dot_dd = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot_do += static_cast<double>(delta[i]) * static_cast<double>(original[i]);
        dot_oo += static_cast<double>(original[i]) * static_cast<double>(original[i]);
        dot_dd += static_cast<double>(delta[i]) * static_cast<double>(delta[i]);
    }
    if (dot_oo < static_cast<double>(kEpsilon)) return;
    const double proj_scale = dot_do / dot_oo;
    double ortho_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(delta[i]) - proj_scale * static_cast<double>(original[i]);
        delta[i] = static_cast<float>(v);
        ortho_sq += v * v;
    }
    if (ortho_sq > static_cast<double>(kEpsilon)) {
        const float rescale = static_cast<float>(std::sqrt(dot_dd / ortho_sq));
        for (std::size_t i = 0; i < n; ++i) delta[i] *= rescale;
    }
}

inline void apply_guide(
    std::span<const float> pred_cond,
    std::span<const float> pred_uncond,
    float guidance_scale,
    std::span<float> result,
    const Params& p = {}
) {
    const std::size_t n = std::min({pred_cond.size(), pred_uncond.size(), result.size()});
    if (n == 0) return;

    std::vector<float> cfg(n);
    std::vector<float> cleaned(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = pred_uncond[i] + guidance_scale * (pred_cond[i] - pred_uncond[i]);
        cfg[i] = v;
        cleaned[i] = v;
    }

    smooth_hf(cleaned, p.hf_smooth);
    clamp_spikes(cleaned, p.spike_clamp);

    std::vector<float> delta(n);
    for (std::size_t i = 0; i < n; ++i) delta[i] = cleaned[i] - cfg[i];
    if (p.orthogonal) project_orthogonal(delta, cfg);

    const float eff_strength = std::clamp(p.strength, 0.0f, 1.0f) * (1.0f - std::clamp(p.preserve_energy, 0.0f, 1.0f));
    for (std::size_t i = 0; i < n; ++i) {
        result[i] = cfg[i] + eff_strength * delta[i];
    }
}

} // namespace md::clarity
