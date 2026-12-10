#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {
using Vector = nbody::Vec3;
using DeviceState = nbody::gpu::Sources;

__global__ void calculate_acceleration_tiled_reduction(
        const DeviceState bodies,
        Vector* acceleration,
        unsigned int count,
        double G,
        double softening_squared,
        unsigned int tile_size)
    {
        // One block computes the acceleration of one target body.
        const unsigned int i = blockIdx.x;
        const unsigned int tid = threadIdx.x;

        if (i >= count) return;

        // Target body's position.
        const double xi = bodies.x[i];
        const double yi = bodies.y[i];
        const double zi = bodies.z[i];

        // Shared memory layout:
        // 4 arrays for source tiles + 3 arrays for reduction.
        extern __shared__ double shared[];

        double* sx = shared;
        double* sy = sx + tile_size;
        double* sz = sy + tile_size;
        double* sm = sz + tile_size;

        double* rx = sm + tile_size;
        double* ry = rx + blockDim.x;
        double* rz = ry + blockDim.x;

        // Each thread accumulates its own partial acceleration.
        double ax = 0.0;
        double ay = 0.0;
        double az = 0.0;

        // Process all source bodies, tile by tile.
        for (unsigned int base = 0; base < count; base += tile_size)
        {
            // 1. Cooperatively load the current tile.
            for (unsigned int k = tid; k < tile_size; k += blockDim.x)
            {
                const unsigned int j = base + k;

                if (j < count)
                {
                    sx[k] = bodies.x[j];
                    sy[k] = bodies.y[j];
                    sz[k] = bodies.z[j];
                    sm[k] = bodies.mass[j];
                }
                else
                {
                    sx[k] = 0.0;
                    sy[k] = 0.0;
                    sz[k] = 0.0;
                    sm[k] = 0.0;
                }
            }

            // Wait until the complete tile is loaded.
            __syncthreads();

            // 2. Each thread processes its assigned source bodies.
            for (unsigned int k = tid; k < tile_size; k += blockDim.x)
            {
                const unsigned int j = base + k;

                if (j >= count || j == i)
                    continue;

                const double dx = sx[k] - xi;
                const double dy = sy[k] - yi;
                const double dz = sz[k] - zi;

                const double r2 =
                    dx * dx + dy * dy + dz * dz +
                    softening_squared;

                if (!(r2 > 0.0) || !isfinite(r2))
                {
                    ax = nan("");
                    ay = nan("");
                    az = nan("");
                    continue;
                }

                const double inv_r = 1.0 / sqrt(r2);

                const double factor =
                    G * sm[k] *
                    inv_r * inv_r * inv_r;

                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            }

            // 3. Ensure all threads have finished reading this tile
            // before it is overwritten by the next one.
            __syncthreads();
        }

        // 4. Store each thread's partial acceleration in shared memory.
        rx[tid] = ax;
        ry[tid] = ay;
        rz[tid] = az;

        __syncthreads();

        // 5. Tree reduction.
        // blockDim.x must be a power of two.
        for (unsigned int stride = blockDim.x / 2;
            stride > 0;
            stride /= 2)
        {
            if (tid < stride)
            {
                rx[tid] += rx[tid + stride];
                ry[tid] += ry[tid + stride];
                rz[tid] += rz[tid + stride];
            }

            __syncthreads();
        }

        // 6. Thread 0 writes the final acceleration.
        if (tid == 0)
        {
            acceleration[i] = {rx[0], ry[0], rz[0]};
        }
    }
} // namespace

namespace nbody {

void gpu_direct_acceleration(const State& state, const Parameters& physics,
                             Acceleration& result, int threads_per_block) {
    gpu_direct_acceleration(state, physics, result, threads_per_block, configurable_default_tile_size);
}

void gpu_direct_acceleration(const State& state, const Parameters& physics,
                             Acceleration& result, int threads_per_block, unsigned int tile_size) {
    if (tile_size == 0) throw std::invalid_argument("Tile size must be positive.");
    const auto block = static_cast<unsigned int>(threads_per_block);
    if (threads_per_block <= 0 || (block & (block - 1)) != 0)
        throw std::invalid_argument("Block size must be a power of two for block reduction.");
    const std::size_t shared_bytes = (4ULL * tile_size + 3ULL * static_cast<unsigned int>(threads_per_block)) * sizeof(double);
    gpu::run_forces<gpu::VectorForces>(state, physics, result, threads_per_block, shared_bytes,
        [tile_size, shared_bytes](DeviceState bodies, Vector* acceleration, unsigned int count,
                                  unsigned int threads, double gravity, double softening_squared) {
            const unsigned int blocks = count;
            calculate_acceleration_tiled_reduction<<<blocks, threads, shared_bytes>>>(
                bodies, acceleration, count, gravity, softening_squared, tile_size);
        });
}

} // namespace nbody
