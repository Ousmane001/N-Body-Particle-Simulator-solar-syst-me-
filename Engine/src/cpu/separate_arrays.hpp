#pragma once

#include "state.hpp"
#include <cmath>

namespace nbody::cpu {

inline void prepare_acceleration(const State& state, const Parameters& physics, Acceleration& result) {
    state.validate();
    physics.validate();
    result.x.resize(state.size());
    result.y.resize(state.size());
    result.z.resize(state.size());
}

// Each caller owns its target index, so the same loop works in OpenMP.
inline bool accumulate_target(const State& state, const Parameters& physics,
                              std::size_t i, Acceleration& result) {
    const double* __restrict__ x = state.x.data();
    const double* __restrict__ y = state.y.data();
    const double* __restrict__ z = state.z.data();
    const double* __restrict__ mass = state.mass.data();
    const double xi = x[i], yi = y[i], zi = z[i];
    const double eps2 = physics.softening * physics.softening;
    const double gravity = physics.gravitational_constant;

    double ax = 0.0, ay = 0.0, az = 0.0;
    bool invalid = false;
    const auto accumulate = [&](std::size_t first, std::size_t last) {
#if defined(__clang__)
        #pragma clang loop vectorize(enable) interleave(enable)
#elif defined(__GNUC__)
        #pragma GCC ivdep
#endif
        for (std::size_t j = first; j < last; ++j) {
            const double dx = x[j] - xi, dy = y[j] - yi, dz = z[j] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz + eps2;
            invalid |= !(r2 > 0.0) || !std::isfinite(r2);
            const double inv_r = 1.0 / std::sqrt(r2);
            const double factor = gravity * mass[j] * (inv_r * inv_r * inv_r);
            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }
    };
    accumulate(0, i);
    accumulate(i + 1, state.size());
    result.x[i] = ax;
    result.y[i] = ay;
    result.z[i] = az;
    return invalid;
}

} // namespace nbody::cpu
