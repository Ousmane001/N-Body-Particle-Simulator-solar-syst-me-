// CPU direct N-body force using OpenMP thread-level parallelism.
// Same SoA layout as coalesced_access.cpp; the outer loop over target bodies
// is split across threads with a static schedule (balanced chunks).
// Pass --threads N on the command line to control the thread count.
#include "cpu.hpp"
#include <cmath>
#include <stdexcept>

namespace nbody {

void openmp_acceleration(const State& state, const Parameters& parameters,
                         Acceleration& acceleration, std::size_t threads) {
    state.validate();
    parameters.validate();

    const auto N = static_cast<std::ptrdiff_t>(state.size());
    acceleration.x.resize(static_cast<std::size_t>(N));
    acceleration.y.resize(static_cast<std::size_t>(N));
    acceleration.z.resize(static_cast<std::size_t>(N));

    const double G    = parameters.gravitational_constant;
    const double eps2 = parameters.softening * parameters.softening;

    const double* __restrict__ x    = state.x.data();
    const double* __restrict__ y    = state.y.data();
    const double* __restrict__ z    = state.z.data();
    const double* __restrict__ mass = state.mass.data();
    double* __restrict__ ax_out     = acceleration.x.data();
    double* __restrict__ ay_out     = acceleration.y.data();
    double* __restrict__ az_out     = acceleration.z.data();

    // Cannot throw from inside a parallel region; collect errors via flag.
    int any_invalid = 0;

    #pragma omp parallel for schedule(static) \
        num_threads(static_cast<int>(threads)) \
        reduction(|:any_invalid)
    for (std::ptrdiff_t i = 0; i < N; ++i) {
        const double xi = x[i];
        const double yi = y[i];
        const double zi = z[i];

        double ax = 0.0, ay = 0.0, az = 0.0;
        int invalid = 0;

        // Split around i so neither sub-loop needs a branch for self-interaction.
        // This also lets the compiler auto-vectorize each sub-loop.
        for (std::ptrdiff_t j = 0; j < i; ++j) {
            const double dx = x[j] - xi;
            const double dy = y[j] - yi;
            const double dz = z[j] - zi;
            const double r2 = dx*dx + dy*dy + dz*dz + eps2;
            invalid |= !(r2 > 0.0) || !std::isfinite(r2);
            const double inv_r = 1.0 / std::sqrt(r2);
            const double f = G * mass[j] * (inv_r * inv_r * inv_r);
            ax += f * dx; ay += f * dy; az += f * dz;
        }
        for (std::ptrdiff_t j = i + 1; j < N; ++j) {
            const double dx = x[j] - xi;
            const double dy = y[j] - yi;
            const double dz = z[j] - zi;
            const double r2 = dx*dx + dy*dy + dz*dz + eps2;
            invalid |= !(r2 > 0.0) || !std::isfinite(r2);
            const double inv_r = 1.0 / std::sqrt(r2);
            const double f = G * mass[j] * (inv_r * inv_r * inv_r);
            ax += f * dx; ay += f * dy; az += f * dz;
        }

        any_invalid |= invalid;
        ax_out[i] = ax;
        ay_out[i] = ay;
        az_out[i] = az;
    }

    if (any_invalid)
        throw std::domain_error("Invalid pair distance; use positive softening for coincident bodies.");
}

} // namespace nbody
