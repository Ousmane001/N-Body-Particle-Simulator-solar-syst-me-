#pragma once

#include "state.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace nbody::gpu {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct DeviceFree {
    void operator()(void* buffer) const noexcept { cudaFree(buffer); }
};

template <typename T>
using DeviceBuffer = std::unique_ptr<T, DeviceFree>;

template <typename T>
DeviceBuffer<T> device_buffer(std::size_t count) {
    if (count == 0) return {};
    T* buffer = nullptr;
    check_cuda(cudaMalloc(&buffer, count * sizeof(T)), "Allocate GPU memory");
    return DeviceBuffer<T>(buffer);
}

template <typename T>
void upload(T* device, const T* host, std::size_t count) {
    check_cuda(cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice), "Copy to GPU");
}

template <typename T>
void download(T* host, const T* device, std::size_t count) {
    check_cuda(cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost), "Copy to CPU");
}

struct StateArrays {
    double *x, *y, *z, *vx, *vy, *vz, *mass;
};

inline void upload_state(const State& state, StateArrays device) {
    const auto count = state.size();
    upload(device.x, state.x.data(), count);
    upload(device.y, state.y.data(), count);
    upload(device.z, state.z.data(), count);
    upload(device.vx, state.vx.data(), count);
    upload(device.vy, state.vy.data(), count);
    upload(device.vz, state.vz.data(), count);
    upload(device.mass, state.mass.data(), count);
}

inline void download_state(State& state, StateArrays device) {
    const auto count = state.size();
    download(state.x.data(), device.x, count);
    download(state.y.data(), device.y, count);
    download(state.z.data(), device.z, count);
    download(state.vx.data(), device.vx, count);
    download(state.vy.data(), device.vy, count);
    download(state.vz.data(), device.vz, count);
    download(state.mass.data(), device.mass, count);
}

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "Create CUDA event"); }
    ~Event() { cudaEventDestroy(event_); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void record() const { check_cuda(cudaEventRecord(event_), "Record CUDA event"); }
    void wait() const { check_cuda(cudaEventSynchronize(event_), "Wait for CUDA event"); }

    double seconds_since(const Event& start) const {
        float milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(&milliseconds, start.event_, event_), "Read CUDA event time");
        return milliseconds / 1000.0;
    }

private:
    cudaEvent_t event_ = nullptr;
};

inline int device_limit(cudaDeviceAttr attribute) {
    int device = 0, limit = 0;
    check_cuda(cudaGetDevice(&device), "Get CUDA device");
    check_cuda(cudaDeviceGetAttribute(&limit, attribute, device), "Get CUDA device limit");
    return limit;
}

inline void validate_launch(int threads, std::size_t shared_bytes) {
    if (threads <= 0 || threads > device_limit(cudaDevAttrMaxThreadsPerBlock))
        throw std::invalid_argument("Invalid GPU block size.");
    if (shared_bytes > static_cast<std::size_t>(device_limit(cudaDevAttrMaxSharedMemoryPerBlock)))
        throw std::invalid_argument("Tile requires too much shared memory.");
}

} // namespace nbody::gpu
