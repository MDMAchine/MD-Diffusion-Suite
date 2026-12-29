// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace md::noise_decay {

enum class Algorithm {
    Polynomial,
    Sigmoidal,
    Piecewise,
    Fourier,
    Exponential,
    Gaussian
};

struct Params {
    Algorithm algorithm      = Algorithm::Polynomial;
    double    decay_exponent = 2.0;
    bool      invert_curve   = false;
    int       smooth_window  = 1;
    double    piecewise_p0   = 1.0;
    double    piecewise_p1   = 0.5;
    double    piecewise_p2   = 0.0;
};

inline double eval_curve(double x, const Params& p) {
    x = std::clamp(x, 0.0, 1.0);
    const double k = std::max(0.05, p.decay_exponent);
    switch (p.algorithm) {
        case Algorithm::Polynomial:
            return std::pow(1.0 - x, k);
        case Algorithm::Sigmoidal: {
            const double s0 = 1.0 / (1.0 + std::exp(-k * 0.5));
            const double s1 = 1.0 / (1.0 + std::exp(k * 0.5));
            const double sv = 1.0 / (1.0 + std::exp(k * (x - 0.5)));
            return (sv - s1) / std::max(1e-9, s0 - s1);
        }
        case Algorithm::Piecewise:
            if (x <= 0.5) {
                return p.piecewise_p0 + (p.piecewise_p1 - p.piecewise_p0) * (x * 2.0);
            }
            return p.piecewise_p1 + (p.piecewise_p2 - p.piecewise_p1) * ((x - 0.5) * 2.0);
        case Algorithm::Fourier:
            return 0.5 * (1.0 + std::cos(std::numbers::pi * std::pow(x, k)));
        case Algorithm::Exponential: {
            const double e1 = std::exp(-k);
            return (std::exp(-k * x) - e1) / std::max(1e-9, 1.0 - e1);
        }
        case Algorithm::Gaussian: {
            const double g1 = std::exp(-k);
            return (std::exp(-k * x * x) - g1) / std::max(1e-9, 1.0 - g1);
        }
    }
    return 1.0 - x;
}

inline std::vector<double> generate_sigmas(int steps, const Params& p = {}) {
    if (steps <= 0) return {};
    if (steps == 1) return {1.0};

    std::vector<double> full(static_cast<std::size_t>(steps + 1), 0.0);
    for (int i = 0; i <= steps; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(steps);
        double y = eval_curve(x, p);
        if (p.invert_curve) {
            y = 1.0 - eval_curve(1.0 - x, p);
        }
        full[static_cast<std::size_t>(i)] = std::clamp(y, 0.0, 1.0);
    }

    if (p.smooth_window > 1) {
        const int half = p.smooth_window / 2;
        std::vector<double> tmp = full;
        for (int i = 0; i <= steps; ++i) {
            double acc = 0.0;
            int cnt = 0;
            for (int j = std::max(0, i - half); j <= std::min(steps, i + half); ++j) {
                acc += full[static_cast<std::size_t>(j)];
                ++cnt;
            }
            tmp[static_cast<std::size_t>(i)] = acc / static_cast<double>(cnt);
        }
        full = std::move(tmp);
    }

    full.front() = 1.0;
    full.back()  = 0.0;
    full.resize(static_cast<std::size_t>(steps));
    return full;
}

} // namespace md::noise_decay
