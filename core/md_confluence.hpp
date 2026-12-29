// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace md::confluence {

enum class DisagreementMode {
    Damp,
    Amplify,
    Adaptive
};

struct Params {
    double           mix_amount        = 50.0; // 0 = pure STORM, 100 = pure Anchor
    DisagreementMode disagreement_mode = DisagreementMode::Adaptive;
    double           damp_strength     = 0.4;
    double           chaos_strength    = 0.3;
    double           inertia_influence = 0.7;
    double           inertia_gate_low  = 0.15;
    double           inertia_gate_high = 0.60;
};

inline double smoothstep(double edge0, double edge1, double x) {
    if (edge1 <= edge0) return x >= edge1 ? 1.0 : 0.0;
    const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline double blend_candidates(
    std::span<const float> storm_cand,
    std::span<const float> anchor_cand,
    std::span<float> out_latent,
    double sigma,
    double inertia_mag,
    const Params& p = {}
) {
    const std::size_t n = std::min({storm_cand.size(), anchor_cand.size(), out_latent.size()});
    if (n == 0) return 0.5;

    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(anchor_cand[i]) - static_cast<double>(storm_cand[i]);
        diff_sq += d * d;
        ref_sq  += static_cast<double>(storm_cand[i]) * static_cast<double>(storm_cand[i]);
    }
    const double disagreement = std::tanh(std::sqrt(diff_sq / std::max(1e-12, ref_sq)));

    double w = std::clamp(p.mix_amount / 100.0, 0.0, 1.0);
    const double gate = smoothstep(p.inertia_gate_low, p.inertia_gate_high, inertia_mag);
    w = w * (1.0 - p.inertia_influence + p.inertia_influence * gate);

    if (p.disagreement_mode == DisagreementMode::Damp) {
        w = w + (0.5 - w) * disagreement * p.damp_strength;
    } else if (p.disagreement_mode == DisagreementMode::Amplify) {
        const double dir = (w >= 0.5) ? 1.0 : -1.0;
        w = std::clamp(w + dir * disagreement * p.chaos_strength * 0.5, 0.0, 1.0);
    } else {
        // Adaptive: damp during high-sigma structure, amplify during low-sigma detail
        if (sigma >= 0.5) {
            w = w + (0.5 - w) * disagreement * p.damp_strength;
        } else {
            const double dir = (w >= 0.5) ? 1.0 : -1.0;
            w = std::clamp(w + dir * disagreement * p.chaos_strength * 0.5, 0.0, 1.0);
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        out_latent[i] = static_cast<float>((1.0 - w) * static_cast<double>(storm_cand[i]) + w * static_cast<double>(anchor_cand[i]));
    }
    return w;
}

} // namespace md::confluence
