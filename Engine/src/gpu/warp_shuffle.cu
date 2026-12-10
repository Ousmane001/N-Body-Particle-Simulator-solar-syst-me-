// One target per thread. Each warp broadcasts source data from its registers.
#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {

__global__ void calculate_acceleration_warp(
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double* __restrict__ z,
    const double* __restrict__ mass,
    double* __restrict__ ax_out,
    double* __restrict__ ay_out,
    double* __restrict__ az_out,
    unsigned int N,
    double G,
    double eps2
) {
    const unsigned int i    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x % warpSize;

    // Load target body (out-of-range threads load zero — their output is ignored).
    const double xi = (i < N) ? x[i] : 0.0;
    const double yi = (i < N) ? y[i] : 0.0;
    const double zi = (i < N) ? z[i] : 0.0;

    double sum_ax = 0.0, sum_ay = 0.0, sum_az = 0.0;

    for (unsigned int base = 0; base < N; base += warpSize) {
        // Each lane loads one source body from global memory (coalesced).
        const unsigned int j = base + lane;
        const double src_x = (j < N) ? x[j]    : 0.0;
        const double src_y = (j < N) ? y[j]    : 0.0;
        const double src_z = (j < N) ? z[j]    : 0.0;
        const double src_m = (j < N) ? mass[j] : 0.0;

        const unsigned int tile_count = (N - base >= warpSize) ? warpSize : (N - base);

        // Broadcast each source body to all lanes via shuffle.
        #pragma unroll 8
        for (unsigned int k = 0; k < tile_count; ++k) {
            const double bx = __shfl_sync(0xffffffffu, src_x, k);
            const double by = __shfl_sync(0xffffffffu, src_y, k);
            const double bz = __shfl_sync(0xffffffffu, src_z, k);
            const double bm = __shfl_sync(0xffffffffu, src_m, k);

            // Skip self-interaction and out-of-range threads.
            if (i >= N || (base + k) == i) continue;

            const double dx = bx - xi;
            const double dy = by - yi;
            const double dz = bz - zi;
            const double r2 = dx*dx + dy*dy + dz*dz + eps2;

            if (!(r2 > 0.0) || !isfinite(r2)) {
                // Keep participating in subsequent shuffles and report the invalid result.
                sum_ax = nan("");
                continue;
            }

            const double inv_r = rsqrt(r2);
            const double f = G * bm * (inv_r * inv_r * inv_r);
            sum_ax += f * dx;
            sum_ay += f * dy;
            sum_az += f * dz;
        }
    }

    if (i < N) {
        ax_out[i] = sum_ax;
        ay_out[i] = sum_ay;
        az_out[i] = sum_az;
    }
}
} // namespace

void nbody::gpu_direct_acceleration(const State& state, const Parameters& physics,
                                     Acceleration& result, int threads_per_block) {
    if (threads_per_block % 32 != 0)
        throw std::invalid_argument("Block size must be a multiple of 32 for warp shuffles.");
    gpu::run_forces(state, physics, result, threads_per_block, 0,
        [](gpu::Sources in, gpu::Components out, unsigned int count, unsigned int threads,
           double gravity, double softening_squared) {
            const unsigned int blocks = (count + threads - 1) / threads;
            calculate_acceleration_warp<<<blocks, threads>>>(
                in.x, in.y, in.z, in.mass, out.x, out.y, out.z, count, gravity, softening_squared);
        });
}
