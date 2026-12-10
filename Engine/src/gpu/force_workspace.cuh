#pragma once

#include "benchmark.hpp"
#include "cuda_support.cuh"

#include <cmath>
#include <limits>
#include <utility>

namespace nbody::gpu {

struct Sources {
    double *x, *y, *z, *mass;
};

struct Components {
    double *x, *y, *z;
};

inline constexpr int invalid_distance = 1;
inline constexpr int acceleration_overflow = 2;

struct ComponentForces {
    void reserve(std::size_t count) { buffer = device_buffer<double>(3 * count); }

    Components data(std::size_t count) const {
        auto* x = buffer.get();
        return {x, x + count, x + 2 * count};
    }

    void read(Acceleration& result, std::size_t count) const {
        const auto values = data(count);
        download(result.x.data(), values.x, count);
        download(result.y.data(), values.y, count);
        download(result.z.data(), values.z, count);
    }

    DeviceBuffer<double> buffer;
};

// Houda's kernels write one Vec3 per target. Convert to the engine's arrays on the host.
struct VectorForces {
    void reserve(std::size_t count) {
        host.resize(count);
        buffer = device_buffer<Vec3>(count);
    }

    Vec3* data(std::size_t) const { return buffer.get(); }

    void read(Acceleration& result, std::size_t count) {
        download(host.data(), buffer.get(), count);
        for (std::size_t i = 0; i < count; ++i) {
            result.x[i] = host[i].x;
            result.y[i] = host[i].y;
            result.z[i] = host[i].z;
        }
    }

    DeviceBuffer<Vec3> buffer;
    std::vector<Vec3> host;
};

template <typename Output>
struct ForceWorkspace {
    Sources prepare(std::size_t count) {
        if (count > capacity) {
            auto storage = device_buffer<double>(4 * count);
            output.reserve(count);
            input = std::move(storage);
            capacity = count;
        }
        auto* x = input.get();
        return {x, x + count, x + 2 * count, x + 3 * count};
    }

    DeviceBuffer<double> input;
    Output output;
    std::size_t capacity = 0;
    Event start, compute_start, compute_end, end;
};

template <typename Output = ComponentForces, typename Launch>
void run_forces(const State& state, const Parameters& physics, Acceleration& result,
                int threads, std::size_t shared_bytes, Launch launch, int* error_flag = nullptr) {
    state.validate();
    physics.validate();
    validate_launch(threads, shared_bytes);

    if (state.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many bodies for this CUDA kernel.");
    const auto count = static_cast<unsigned int>(state.size());
    const auto block = static_cast<unsigned int>(threads);
    result.x.resize(count);
    result.y.resize(count);
    result.z.resize(count);

    static thread_local ForceWorkspace<Output> workspace;
    const auto sources = workspace.prepare(count);

    workspace.start.record();
    upload(sources.x, state.x.data(), count);
    upload(sources.y, state.y.data(), count);
    upload(sources.z, state.z.data(), count);
    upload(sources.mass, state.mass.data(), count);
    if (error_flag) check_cuda(cudaMemset(error_flag, 0, sizeof(int)), "Clear GPU error flag");

    workspace.compute_start.record();
    launch(sources, workspace.output.data(count), count, block,
           physics.gravitational_constant, physics.softening * physics.softening);
    check_cuda(cudaGetLastError(), "Launch acceleration kernel");
    workspace.compute_end.record();

    if (error_flag) {
        int error = 0;
        download(&error, error_flag, 1);
        if (error == invalid_distance)
            throw std::domain_error("Invalid pair distance; use positive softening for coincident bodies.");
        if (error == acceleration_overflow) throw std::overflow_error("Acceleration overflow.");
    }
    workspace.output.read(result, count);
    workspace.end.record();
    workspace.end.wait();
    record_gpu_force_timings(workspace.compute_end.seconds_since(workspace.compute_start),
                             workspace.end.seconds_since(workspace.start));

    for (const auto* axis : {&result.x, &result.y, &result.z}) {
        for (double value : *axis) {
            if (!std::isfinite(value))
                throw std::domain_error("GPU acceleration is non-finite (invalid distance or overflow).");
        }
    }
}

} // namespace nbody::gpu
