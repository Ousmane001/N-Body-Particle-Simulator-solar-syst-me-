#pragma once

#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {

struct PairVector {
    double x, y, z;
};

struct PairBody {
    PairVector position;
    double mass;
};

struct PairSources {
    const double *x, *y, *z, *mass;

    __device__ PairBody body(unsigned int index) const {
        return {{x[index], y[index], z[index]}, mass[index]};
    }
};

__device__ PairVector pair_direction(PairBody first, PairBody second, double gravity,
                                     double softening_squared) {
    const double dx = second.position.x - first.position.x;
    const double dy = second.position.y - first.position.y;
    const double dz = second.position.z - first.position.z;
    const double r2 = dx * dx + dy * dy + dz * dz + softening_squared;
    if (!(r2 > 0.0) || !isfinite(r2)) {
        const double invalid = nan("");
        return {invalid, invalid, invalid};
    }
    const double inv_r = 1.0 / sqrt(r2);
    const double scale = gravity * (inv_r * inv_r * inv_r);
    return {scale * dx, scale * dy, scale * dz};
}

__device__ void add_component(double* component, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    // Older GPUs use compare-and-swap for atomic addition in double precision.
    auto* bits = reinterpret_cast<unsigned long long*>(component);
    auto previous = atomicCAS(bits, 0ULL, 0ULL);
    unsigned long long expected;
    do {
        expected = previous;
        const double sum = __longlong_as_double(expected) + value;
        previous = atomicCAS(bits, expected, __double_as_longlong(sum));
    } while (previous != expected);
#else
    atomicAdd(component, value);
#endif
}

struct PairSums {
    double *x, *y, *z;

    __device__ void add(unsigned int index, PairVector direction, double scale) const {
        add_component(&x[index], scale * direction.x);
        add_component(&y[index], scale * direction.y);
        add_component(&z[index], scale * direction.z);
    }
};

template <typename Launch>
void run_pairwise(const nbody::State& state, const nbody::Parameters& physics,
                  nbody::Acceleration& result, int threads_per_block, Launch launch) {
    using namespace nbody::gpu;
    run_forces(state, physics, result, threads_per_block, 0,
        [launch](Sources in, Components out, unsigned int count, unsigned int threads,
                 double gravity, double softening_squared) {
            check_cuda(cudaMemset(out.x, 0, 3 * static_cast<std::size_t>(count) * sizeof(double)),
                       "Zero GPU accelerations");
            launch(PairSources{in.x, in.y, in.z, in.mass}, PairSums{out.x, out.y, out.z},
                   count, threads, gravity, softening_squared);
        });
}

} // namespace
