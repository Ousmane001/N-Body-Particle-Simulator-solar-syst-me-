// GPU direct N-body force using warp-shuffle communication.
//
// Key idea: replace shared memory tiling (optim.cu) with warp registers.
// Each warp of 32 threads collectively holds one tile of 32 source bodies in
// registers. Thread `lane` owns body `base + lane`. For each source k in the
// tile, all 32 threads receive body k's data via __shfl_sync — zero shared
// memory, lower latency than a shared memory load on modern NVIDIA GPUs.
//
// This file implements gpu_direct_acceleration() so it can be dropped into
// the main.cpp runner (NBODY_GPU_FORCE_VARIANT). To benchmark it, either:
//   a) Add "warp_shuffle" to cuda_variants in CMakeLists.txt, OR
//   b) Copy the kernel into optim.cu and replace calculate_acceleration_tiled.
//
// Compilation note: __shfl_sync requires compute capability >= 3.0.
// Add -arch=sm_70 (or higher) for best performance.

#include "benchmark.hpp"
#include "gpu.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

template <typename T>
auto device_buffer(std::size_t count) {
    T* p = nullptr;
    check_cuda(cudaMalloc(&p, sizeof(T) * count), "cudaMalloc");
    return std::unique_ptr<T, decltype(&cudaFree)>(p, cudaFree);
}

// ---------------------------------------------------------------------------
// Warp-shuffle acceleration kernel
// ---------------------------------------------------------------------------
// Each thread computes the full acceleration for one target body i.
// Source bodies are processed in tiles of warpSize (32).
// Within each tile, thread `lane` holds the source body at index `base+lane`.
// __shfl_sync broadcasts each source body's (x,y,z,mass) to all lanes — no
// shared memory, no __syncthreads().
// ---------------------------------------------------------------------------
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
                // The host energy check will detect and report NaN propagation.
                sum_ax = __longlong_as_double(0xfff8000000000000ULL); // NaN
                return;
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

// ---------------------------------------------------------------------------
// Persistent GPU workspace (avoids cudaMalloc on every force call).
// ---------------------------------------------------------------------------
struct Workspace {
    double *d_x = nullptr, *d_y = nullptr, *d_z = nullptr, *d_mass = nullptr;
    double *d_ax = nullptr, *d_ay = nullptr, *d_az = nullptr;
    int capacity = 0;

    ~Workspace() { release(); }

    void release() noexcept {
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        if (d_z) cudaFree(d_z);
        if (d_mass) cudaFree(d_mass);
        if (d_ax) cudaFree(d_ax);
        if (d_ay) cudaFree(d_ay);
        if (d_az) cudaFree(d_az);
        d_x = d_y = d_z = d_mass = d_ax = d_ay = d_az = nullptr;
        capacity = 0;
    }

    void ensure(int N) {
        if (N <= capacity) return;
        release();
        const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(N);
        check_cuda(cudaMalloc(&d_x,    bytes), "malloc x");
        check_cuda(cudaMalloc(&d_y,    bytes), "malloc y");
        check_cuda(cudaMalloc(&d_z,    bytes), "malloc z");
        check_cuda(cudaMalloc(&d_mass, bytes), "malloc mass");
        check_cuda(cudaMalloc(&d_ax,   bytes), "malloc ax");
        check_cuda(cudaMalloc(&d_ay,   bytes), "malloc ay");
        check_cuda(cudaMalloc(&d_az,   bytes), "malloc az");
        capacity = N;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Public interface: called by main.cpp when NBODY_GPU_FORCE_VARIANT is set.
// ---------------------------------------------------------------------------
namespace nbody {

void gpu_direct_acceleration(
    const State& state,
    const Parameters& parameters,
    Acceleration& acceleration,
    int threads_per_block
) {
    state.validate();
    parameters.validate();
    if (threads_per_block <= 0 || threads_per_block > 1024)
        throw std::invalid_argument("Invalid block size.");

    // Block size must be a multiple of warpSize (32) for the shuffle to work
    // correctly — the kernel assumes warpSize-aligned tiles.
    if (threads_per_block % 32 != 0)
        throw std::invalid_argument("Block size must be a multiple of 32 for warp shuffles.");

    const int N = static_cast<int>(state.size());
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(N);
    const int blocks = (N + threads_per_block - 1) / threads_per_block;

    acceleration.x.resize(N);
    acceleration.y.resize(N);
    acceleration.z.resize(N);

    static Workspace ws;
    ws.ensure(N);

    cudaEvent_t t0, t1, k0, k1;
    check_cuda(cudaEventCreate(&t0), "event");
    check_cuda(cudaEventCreate(&t1), "event");
    check_cuda(cudaEventCreate(&k0), "event");
    check_cuda(cudaEventCreate(&k1), "event");

    check_cuda(cudaEventRecord(t0), "record");

    check_cuda(cudaMemcpy(ws.d_x,    state.x.data(),    bytes, cudaMemcpyHostToDevice), "upload x");
    check_cuda(cudaMemcpy(ws.d_y,    state.y.data(),    bytes, cudaMemcpyHostToDevice), "upload y");
    check_cuda(cudaMemcpy(ws.d_z,    state.z.data(),    bytes, cudaMemcpyHostToDevice), "upload z");
    check_cuda(cudaMemcpy(ws.d_mass, state.mass.data(), bytes, cudaMemcpyHostToDevice), "upload mass");

    check_cuda(cudaEventRecord(k0), "record");
    calculate_acceleration_warp<<<blocks, threads_per_block>>>(
        ws.d_x, ws.d_y, ws.d_z, ws.d_mass,
        ws.d_ax, ws.d_ay, ws.d_az,
        static_cast<unsigned int>(N),
        parameters.gravitational_constant,
        parameters.softening * parameters.softening
    );
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaEventRecord(k1), "record");
    check_cuda(cudaEventSynchronize(k1), "sync");

    check_cuda(cudaMemcpy(acceleration.x.data(), ws.d_ax, bytes, cudaMemcpyDeviceToHost), "download ax");
    check_cuda(cudaMemcpy(acceleration.y.data(), ws.d_ay, bytes, cudaMemcpyDeviceToHost), "download ay");
    check_cuda(cudaMemcpy(acceleration.z.data(), ws.d_az, bytes, cudaMemcpyDeviceToHost), "download az");

    check_cuda(cudaEventRecord(t1), "record");
    check_cuda(cudaEventSynchronize(t1), "sync");

    float ms_kernel = 0.f, ms_total = 0.f;
    check_cuda(cudaEventElapsedTime(&ms_kernel, k0, k1), "elapsed kernel");
    check_cuda(cudaEventElapsedTime(&ms_total,  t0, t1), "elapsed total");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaEventDestroy(k0); cudaEventDestroy(k1);

    record_gpu_force_timings(ms_kernel / 1000.0, ms_total / 1000.0);
}

} // namespace nbody
