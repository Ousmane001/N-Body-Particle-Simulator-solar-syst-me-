// One thread per target. Source coordinates and masses are read from global memory.
#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {
using namespace nbody::gpu;

__global__ void separate_arrays_forces(Sources bodies, Components result, unsigned int count,
                                       double gravity, double softening_squared, int* error) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const double xi = bodies.x[i], yi = bodies.y[i], zi = bodies.z[i];
    double ax = 0.0, ay = 0.0, az = 0.0;
    for (unsigned int j = 0; j < count; ++j) {
        if (j == i) continue;
        const double dx = bodies.x[j] - xi;
        const double dy = bodies.y[j] - yi;
        const double dz = bodies.z[j] - zi;
        const double r2 = dx * dx + dy * dy + dz * dz + softening_squared;
        if (!(r2 > 0.0) || !isfinite(r2)) {
            atomicCAS(error, 0, invalid_distance);
            return;
        }
        const double inv_r = rsqrt(r2);
        const double factor = gravity * bodies.mass[j] * (inv_r * inv_r * inv_r);
        ax += factor * dx;
        ay += factor * dy;
        az += factor * dz;
    }
    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az)) {
        atomicCAS(error, 0, acceleration_overflow);
        return;
    }
    result.x[i] = ax;
    result.y[i] = ay;
    result.z[i] = az;
}
} // namespace

void nbody::gpu_direct_acceleration(const State& state, const Parameters& physics,
                                     Acceleration& result, int threads_per_block) {
    static thread_local auto error_flag = gpu::device_buffer<int>(1);
    gpu::run_forces(state, physics, result, threads_per_block, 0,
        [error = error_flag.get()](gpu::Sources in, gpu::Components out,
                                   unsigned int count, unsigned int threads,
                                   double gravity, double softening_squared) {
            const unsigned int blocks = (count + threads - 1) / threads;
            separate_arrays_forces<<<blocks, threads>>>(in, out, count, gravity, softening_squared, error);
        }, error_flag.get());
}
