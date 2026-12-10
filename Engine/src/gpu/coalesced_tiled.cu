// Group neighboring loads and reuse each source tile in shared memory.
#include "force_workspace.cuh"
#include "gpu.hpp"

namespace {
using nbody::gpu::invalid_distance;
using nbody::gpu::acceleration_overflow;

__global__ void coalesced_tiled_forces(
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double* __restrict__ z,
    const double* __restrict__ mass,
    double* __restrict__ ax_out,
    double* __restrict__ ay_out,
    double* __restrict__ az_out,
    int N,
    double G,
    double epsilon_squared,
    int* __restrict__ error
) {
    // Memoire partagee decoupee en 4 tableaux SoA de taille blockDim.x.
    extern __shared__ double shared[];
    double* sh_x    = shared;
    double* sh_y    = sh_x + blockDim.x;
    double* sh_z    = sh_y + blockDim.x;
    double* sh_mass = sh_z + blockDim.x;

    const int tid = static_cast<int>(threadIdx.x);
    const int i = static_cast<int>(blockIdx.x * blockDim.x) + tid;
    const bool active = (i < N);

    // Lecture coalescente de la cible i en registres avant la boucle sur les tuiles.
    const double xi = active ? x[i] : 0.0;
    const double yi = active ? y[i] : 0.0;
    const double zi = active ? z[i] : 0.0;

    double acc_x = 0.0;
    double acc_y = 0.0;
    double acc_z = 0.0;

    // Parcours des sources par blocs (tuiles) pour reutiliser chaque chargement global.
    for (int tile_start = 0; tile_start < N; tile_start += static_cast<int>(blockDim.x)) {
        const int src = tile_start + tid;

        // Tous les threads du warp lisent des adresses adjacentes (acces coalescent).
        if (src < N) {
            sh_x[tid] = x[src];
            sh_y[tid] = y[src];
            sh_z[tid] = z[src];
            sh_mass[tid] = mass[src];
        }
        __syncthreads();

        if (active) {
            const int remaining = N - tile_start;
            const int tile_count = remaining < static_cast<int>(blockDim.x)
                                   ? remaining
                                   : static_cast<int>(blockDim.x);

            #pragma unroll 8
            for (int k = 0; k < tile_count; ++k) {
                if (i == tile_start + k) continue;

                const double dx = sh_x[k] - xi;
                const double dy = sh_y[k] - yi;
                const double dz = sh_z[k] - zi;

                const double r2 = dx * dx + dy * dy + dz * dz + epsilon_squared;
                if (!(r2 > 0.0) || !isfinite(r2)) {
                    // The thread still needs to reach the barrier at the end of the tile.
                    atomicCAS(error, 0, invalid_distance);
                    continue;
                }
                const double inv_r = rsqrt(r2);
                const double factor = G * sh_mass[k] * (inv_r * inv_r * inv_r);

                acc_x += factor * dx;
                acc_y += factor * dy;
                acc_z += factor * dz;
            }
        }
        __syncthreads();
    }

    if (active) {
        if (!isfinite(acc_x) || !isfinite(acc_y) || !isfinite(acc_z)) {
            atomicCAS(error, 0, acceleration_overflow);
            return;
        }
        // Ecriture coalescente des resultats en memoire globale.
        ax_out[i] = acc_x;
        ay_out[i] = acc_y;
        az_out[i] = acc_z;
    }
}
} // namespace

void nbody::gpu_direct_acceleration(const State& state, const Parameters& physics,
                                     Acceleration& result, int threads_per_block) {
    const std::size_t shared_bytes = 4 * static_cast<std::size_t>(threads_per_block) * sizeof(double);
    static thread_local auto error_flag = gpu::device_buffer<int>(1);
    gpu::run_forces(state, physics, result, threads_per_block, shared_bytes,
        [error = error_flag.get(), shared_bytes](gpu::Sources in, gpu::Components out,
                                                 unsigned int count, unsigned int threads,
                                                 double gravity, double softening_squared) {
            const unsigned int blocks = (count + threads - 1) / threads;
            coalesced_tiled_forces<<<blocks, threads, shared_bytes>>>(
                in.x, in.y, in.z, in.mass, out.x, out.y, out.z, static_cast<int>(count),
                gravity, softening_squared, error);
        }, error_flag.get());
}
