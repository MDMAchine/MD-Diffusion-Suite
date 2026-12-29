// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace md::spectral_guardrail {

struct Params {
    bool   layer1_enabled      = true;
    double entropy_sensitivity = 0.8;
    double entropy_floor       = 0.5;
    double entropy_warning     = 5.0;
    double aos_strength        = 0.5;
    bool   layer2_enabled      = false;
    double spectral_threshold  = 0.3;
};

inline double shannon_entropy(std::span<const float> x) {
    if (x.empty()) return 0.0;
    constexpr std::size_t kBins = 32;
    float lo = x[0], hi = x[0];
    for (float v : x) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const double span = static_cast<double>(hi - lo);
    if (span < 1e-8) return 0.0;

    std::array<std::size_t, kBins> hist{};
    for (float v : x) {
        const double norm = (static_cast<double>(v) - static_cast<double>(lo)) / span;
        const std::size_t b = std::min(kBins - 1, static_cast<std::size_t>(norm * static_cast<double>(kBins)));
        ++hist[b];
    }

    double ent = 0.0;
    const double inv_n = 1.0 / static_cast<double>(x.size());
    for (std::size_t c : hist) {
        if (c > 0) {
            const double p = static_cast<double>(c) * inv_n;
            ent -= p * std::log2(p);
        }
    }
    return ent;
}

inline double aos_angle_deg(std::span<const float> curr, std::span<const float> prev) {
    const std::size_t n = std::min(curr.size(), prev.size());
    if (n == 0) return 0.0;
    double dot = 0.0, nc = 0.0, np = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(curr[i]) * static_cast<double>(prev[i]);
        nc  += static_cast<double>(curr[i]) * static_cast<double>(curr[i]);
        np  += static_cast<double>(prev[i]) * static_cast<double>(prev[i]);
    }
    const double denom = std::sqrt(nc * np);
    if (denom < 1e-12) return 0.0;
    const double cos_a = std::clamp(dot / denom, -1.0, 1.0);
    return std::acos(cos_a) * (180.0 / 3.14159265358979323846);
}

inline double hf_energy_proxy(std::span<const float> x) {
    if (x.size() < 3) return 0.0;
    double acc = 0.0;
    for (std::size_t i = 1; i + 1 < x.size(); ++i) {
        const double d2 = static_cast<double>(x[i - 1]) - 2.0 * static_cast<double>(x[i]) + static_cast<double>(x[i + 1]);
        acc += d2 * d2;
    }
    return std::sqrt(acc / static_cast<double>(x.size() - 2));
}

inline double apply_post_step(
    std::span<float> latent,
    std::span<const float> prev_latent,
    double ref_hf_energy,
    const Params& p = {}
) {
    double scale = 1.0;
    if (p.layer1_enabled) {
        const double ent = shannon_entropy(latent);
        double ent_scale = 1.0;
        if (ent < p.entropy_warning && p.entropy_sensitivity > 0.0) {
            const double deficit = std::clamp((p.entropy_warning - ent) / std::max(1e-6, p.entropy_warning), 0.0, 1.0);
            ent_scale = 1.0 - deficit * p.entropy_sensitivity * (1.0 - p.entropy_floor);
        }
        double aos_scale = 1.0;
        if (!prev_latent.empty() && p.aos_strength > 0.0) {
            const double deg = aos_angle_deg(latent, prev_latent);
            if (deg > 45.0) {
                const double excess = std::clamp((deg - 45.0) / 135.0, 0.0, 1.0);
                aos_scale = 1.0 - excess * p.aos_strength * 0.5;
            }
        }
        scale = std::min(ent_scale, aos_scale);
    }

    if (p.layer2_enabled && ref_hf_energy > 1e-8) {
        const double cur_hf = hf_energy_proxy(latent);
        const double div = std::abs(cur_hf - ref_hf_energy) / ref_hf_energy;
        if (div > p.spectral_threshold) {
            const double nudge = std::clamp(1.0 - 0.25 * (div - p.spectral_threshold), 0.5, 1.0);
            scale = std::min(scale, nudge);
        }
    }

    for (float& v : latent) v = static_cast<float>(static_cast<double>(v) * scale);
    return scale;
}

} // namespace md::spectral_guardrail
