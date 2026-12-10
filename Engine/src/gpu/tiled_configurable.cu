// houda -> forces_advanced1.cu

#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {
using Vector = nbody::Vec3;
using DeviceState = nbody::gpu::Sources;

__global__ void calculate_acceleration_tiled(
    const DeviceState bodies,
    Vector* acceleration,
    unsigned int count,
    double gravitational_constant,
    double softening_squared,
    unsigned int tile_size
) {
    // Dynamic shared memory:
    // [sx | sy | sz | sm]
    extern __shared__ double shared[];

    double* sx = shared;
    double* sy = sx + tile_size;
    double* sz = sy + tile_size;
    double* sm = sz + tile_size;

    const unsigned int tid = threadIdx.x;

    // One thread computes the acceleration of one target body.
    const unsigned int i =
        blockIdx.x * blockDim.x + tid;

    const bool valid = i < count;

    // Load target body's position.
    double xi = 0.0;
    double yi = 0.0;
    double zi = 0.0;

    if (valid) {
        xi = bodies.x[i];
        yi = bodies.y[i];
        zi = bodies.z[i];
    }

    // Local acceleration accumulator.
    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    bool invalid_interaction = false;

    // Iterate over all source bodies, tile by tile.
    for (unsigned int base = 0; base < count; base += tile_size) {

        // Cooperative loading of the source tile.
        for (unsigned int k = tid; k < tile_size; k += blockDim.x) {
            const unsigned int j = base + k;

            if (j < count) {
                sx[k] = bodies.x[j];
                sy[k] = bodies.y[j];
                sz[k] = bodies.z[j];
                sm[k] = bodies.mass[j];
            } else {
                sx[k] = 0.0;
                sy[k] = 0.0;
                sz[k] = 0.0;
                sm[k] = 0.0;
            }
        }

        // Wait until the complete tile is loaded.
        __syncthreads();

        // Each thread processes the loaded source tile.
        if (valid && !invalid_interaction) {
            for (unsigned int k = 0; k < tile_size; ++k) {

                const unsigned int j = base + k;

                if (j >= count || j == i) {
                    continue;
                }

                const double dx = sx[k] - xi;
                const double dy = sy[k] - yi;
                const double dz = sz[k] - zi;

                const double r2 =
                    dx * dx +
                    dy * dy +
                    dz * dz +
                    softening_squared;

                if (!(r2 > 0.0) || !isfinite(r2)) {
                    invalid_interaction = true;
                    break;
                }

                const double inverse_r = 1.0 / sqrt(r2);

                const double factor =
                    gravitational_constant * sm[k] *
                    inverse_r * inverse_r * inverse_r;

                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            }
        }

        // All threads must finish reading the tile
        // before it is overwritten by the next tile.
        __syncthreads();
    }

    // Write one acceleration per target body.
    if (valid) {
        if (invalid_interaction) {
            const double invalid = nan("");

            acceleration[i] = {
                invalid, invalid, invalid
            };
        } else {
            acceleration[i] = {ax, ay, az};
        }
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
    const std::size_t shared_bytes = (4ULL * tile_size) * sizeof(double);
    gpu::run_forces<gpu::VectorForces>(state, physics, result, threads_per_block, shared_bytes,
        [tile_size, shared_bytes](DeviceState bodies, Vector* acceleration, unsigned int count,
                                  unsigned int threads, double gravity, double softening_squared) {
            const unsigned int blocks = (count + threads - 1) / threads;
            calculate_acceleration_tiled<<<blocks, threads, shared_bytes>>>(
                bodies, acceleration, count, gravity, softening_squared, tile_size);
        });
}

} // namespace nbody
