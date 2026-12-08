
#include <cuda_runtime.h>
#include "benchmark.hpp"
#include "gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    using Vector = nbody::Vec3;

    struct DeviceState {
        double* x;
        double* y;
        double* z;
        double* mass;
    };

    // 2. CUDA error handling and memory allocation

    void check_cuda(cudaError_t error, const char* operation) {
        if (error != cudaSuccess) {
            throw std::runtime_error(
                std::string(operation) + ": " +
                cudaGetErrorString(error)
            );
        }
    }

    template <typename T>
    auto device_buffer(unsigned int count) {
        T* buffer = nullptr;

        check_cuda(
            cudaMalloc(&buffer, sizeof(T) * count),
            "Allocate GPU memory"
        );

        return std::unique_ptr<T, decltype(&cudaFree)>(
            buffer, cudaFree
        );
    }

    // 3. 1D tiled acceleration kernel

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
}
namespace nbody {

    // Default overload: uses the default tile size.
    void gpu_direct_acceleration(
        const State& state,
        const Parameters& parameters,
        Acceleration& acceleration,
        int threads_per_block
    ) {
        gpu_direct_acceleration(
            state,
            parameters,
            acceleration,
            threads_per_block,
            pairwise_default_tile_size
        );
    }


    // Overload with configurable tile size.
    void gpu_direct_acceleration(
        const State& state,
        const Parameters& parameters,
        Acceleration& acceleration,
        int threads_per_block,
        unsigned int tile_size
    ) {
        state.validate();

        const std::size_t count = state.size();

        if (count == 0) {
            throw std::invalid_argument(
                "The number of bodies must be positive."
            );
        }

        if (threads_per_block <= 0) {
            throw std::invalid_argument(
                "Block size must be positive."
            );
        }

        if (tile_size == 0) {
            throw std::invalid_argument(
                "Tile size must be positive."
            );
        }

        if (count > std::numeric_limits<unsigned int>::max()) {
            throw std::invalid_argument(
                "Too many bodies for this CUDA kernel."
            );
        }

        const unsigned int n = static_cast<unsigned int>(count);
        const unsigned int block_size =
            static_cast<unsigned int>(threads_per_block);

        // Resize host acceleration vectors.

            acceleration.x.resize(n);
            acceleration.y.resize(n);
            acceleration.z.resize(n);

        // Validate GPU limits.
        int device = 0;
        int max_threads = 0;
        int max_shared_memory = 0;

        check_cuda(cudaGetDevice(&device), "Get CUDA device");

        check_cuda(
            cudaDeviceGetAttribute(
                &max_threads,
                cudaDevAttrMaxThreadsPerBlock,
                device
            ),
            "Get maximum threads per block"
        );

        check_cuda(
            cudaDeviceGetAttribute(
                &max_shared_memory,
                cudaDevAttrMaxSharedMemoryPerBlock,
                device
            ),
            "Get maximum shared memory"
        );

        if (block_size > static_cast<unsigned int>(max_threads)) {
            throw std::invalid_argument(
                "Block size exceeds the GPU limit."
            );
        }

        const std::size_t shared_bytes =
            4ULL * tile_size * sizeof(double);

        if (shared_bytes > static_cast<std::size_t>(max_shared_memory)) {
            throw std::invalid_argument(
                "Tile size requires too much shared memory."
            );
        }

        // Allocate GPU memory.
        auto d_x = device_buffer<double>(count);
        auto d_y = device_buffer<double>(count);
        auto d_z = device_buffer<double>(count);
        auto d_mass = device_buffer<double>(count);

        auto d_acceleration = device_buffer<Vector>(count);

        const DeviceState d_state{
            d_x.get(),
            d_y.get(),
            d_z.get(),
            d_mass.get()
        };

        const std::size_t bytes = count * sizeof(double);

        // Copy input data from CPU to GPU.
        check_cuda(
            cudaMemcpy(d_x.get(), state.x.data(), bytes,
                    cudaMemcpyHostToDevice),
            "Copy x to GPU"
        );

        check_cuda(
            cudaMemcpy(d_y.get(), state.y.data(), bytes,
                    cudaMemcpyHostToDevice),
            "Copy y to GPU"
        );

        check_cuda(
            cudaMemcpy(d_z.get(), state.z.data(), bytes,
                    cudaMemcpyHostToDevice),
            "Copy z to GPU"
        );

        check_cuda(
            cudaMemcpy(d_mass.get(), state.mass.data(), bytes,
                    cudaMemcpyHostToDevice),
            "Copy mass to GPU"
        );

        // Calculate grid size.
        const unsigned int grid_size =
            (n + block_size - 1) / block_size;

        // Launch the original 1D tiled kernel.
        calculate_acceleration_tiled_reduction<<<
            grid_size,
            block_size,
            shared_bytes
        >>>(
            d_state,
            d_acceleration.get(),
            n,
            parameters.gravitational_constant,
            parameters.softening * parameters.softening,
            tile_size
        );

        check_cuda(
            cudaGetLastError(),
            "Launch calculate_acceleration_tiled_reduction"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "Synchronize acceleration kernel"
        );

        // Copy acceleration components from GPU to CPU.
        std::vector<Vector> host_acceleration(n);

        check_cuda(
            cudaMemcpy(
                host_acceleration.data(),
                d_acceleration.get(),
                n * sizeof(Vector),
                cudaMemcpyDeviceToHost
            ),
            "Copy acceleration results"
        );

        for (unsigned int i = 0; i < count; ++i) {
            acceleration.x[i] = host_acceleration[i].x;
            acceleration.y[i] = host_acceleration[i].y;
            acceleration.z[i] = host_acceleration[i].z;
        }
    }

} // namespace nbody
