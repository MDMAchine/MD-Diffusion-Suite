// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace md::ht_scheduler {

struct Params {
    double kinetic_energy   = 0.3;
    double damping_friction = 2.2;
    double critical_temp    = 0.6;
    double phase_intensity  = 1.0;
    double well_width       = 0.25;
    double density_floor    = 0.1;
    double shift            = 1.0;
    int    auto_shift_ref   = 0;
    double uniformity_blend = 0.0;
    int    smooth_window    = 1;
};

inline double resolve_shift(int steps, const Params& p) {
    if (p.auto_shift_ref > 0 && steps > 1) {
        const double raw = static_cast<double>(p.auto_shift_ref - 1) / static_cast<double>(steps - 1);
        return std::clamp(raw, 0.5, 8.0);
    }
    return std::clamp(p.shift, 0.1, 10.0);
}

inline std::vector<double> generate_sigmas(int steps, const Params& p = {}) {
    if (steps <= 0) return {};
    if (steps == 1) return {1.0};

    constexpr int kGrid = 256;
    std::vector<double> cdf(kGrid + 1, 0.0);
    for (int i = 1; i <= kGrid; ++i) {
        const double t = static_cast<double>(i - 0.5) / static_cast<double>(kGrid);
        const double sigma = 1.0 - t;
        const double denom_hap = std::max(1e-6, (1.0 + p.kinetic_energy * t) * std::exp(-p.damping_friction * t));
        const double d_hap = 1.0 / denom_hap;
        const double d_tpt = 1.0 / (std::abs(sigma - p.critical_temp) + std::max(1e-4, p.well_width));
        const double density = d_hap + p.phase_intensity * d_tpt + std::max(0.0, p.density_floor);
        cdf[i] = cdf[i - 1] + density;
    }

    const double total = std::max(1e-12, cdf.back());
    for (double& v : cdf) v /= total;

    std::vector<double> sigmas(static_cast<std::size_t>(steps), 0.0);
    for (int s = 0; s < steps; ++s) {
        const double u = static_cast<double>(s) / static_cast<double>(steps);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        std::size_t idx = static_cast<std::size_t>(std::distance(cdf.begin(), it));
        double t = 0.0;
        if (idx == 0) {
            t = 0.0;
        } else if (idx >= static_cast<std::size_t>(kGrid)) {
            t = 1.0;
        } else {
            const double c0 = cdf[idx - 1];
            const double c1 = cdf[idx];
            const double frac = (c1 > c0) ? (u - c0) / (c1 - c0) : 0.0;
            t = (static_cast<double>(idx - 1) + frac) / static_cast<double>(kGrid);
        }
        sigmas[static_cast<std::size_t>(s)] = std::clamp(1.0 - t, 0.0, 1.0);
    }

    // Shift warp
    const double shift = resolve_shift(steps, p);
    if (std::abs(shift - 1.0) > 1e-6) {
        for (double& s : sigmas) {
            s = (shift * s) / (1.0 + (shift - 1.0) * s);
        }
    }

    // Uniformity blend
    if (p.uniformity_blend > 0.0) {
        const double w = std::clamp(p.uniformity_blend, 0.0, 1.0);
        for (int s = 0; s < steps; ++s) {
            const double lin = 1.0 - static_cast<double>(s) / static_cast<double>(steps);
            sigmas[static_cast<std::size_t>(s)] = (1.0 - w) * sigmas[static_cast<std::size_t>(s)] + w * lin;
        }
    }

    // Enforce strict descending start at 1.0
    sigmas[0] = 1.0;
    return sigmas;
}

} // namespace md::ht_scheduler
