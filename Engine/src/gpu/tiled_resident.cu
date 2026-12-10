// Tiled forces and leapfrog integration with the simulation state resident on the GPU.
#include "benchmark.hpp"
#include "cuda_support.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
using Vector = nbody::Vec3;
using namespace nbody::gpu;

struct DevicePhysics {
    double gravitational_constant;
    double softening_squared;
    double dt;
};

struct KernelConfig {
    unsigned int tile_size = 256;
    unsigned int block_size = 256;
    unsigned int grid_size = 0; // 0 means automatic
};

using DeviceState = StateArrays;

// In the constant memory
__constant__ DevicePhysics physics_const;

__global__ void calculate_acceleration_tiled(
    const DeviceState bodies,
    Vector* acceleration,
    unsigned int count,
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
        // This also works when tile_size != blockDim.x.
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

        // Each thread processes the loaded source tile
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
                    physics_const.softening_squared;

                if (!(r2 > 0.0) || !isfinite(r2)) {
                    invalid_interaction = true;
                    break;
                }

                const double inverse_r = 1.0 / sqrt(r2);

                const double factor =
                    physics_const.gravitational_constant * sm[k] *
                    inverse_r * inverse_r * inverse_r;

                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            }
        }
        // All threads must finish reading the tile before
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

// 4. First half of kick and drift

__global__ void kick_and_drift(
    DeviceState bodies,
    const Vector* acceleration,
    unsigned int count
) {
    const unsigned int i =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= count) {
        return;
    }
    const double dt = physics_const.dt;
    const double half_dt = 0.5 * dt;

    // First half-kick.
    bodies.vx[i] += half_dt * acceleration[i].x;
    bodies.vy[i] += half_dt * acceleration[i].y;
    bodies.vz[i] += half_dt * acceleration[i].z;

    // Drift.
    bodies.x[i] += dt * bodies.vx[i];
    bodies.y[i] += dt * bodies.vy[i];
    bodies.z[i] += dt * bodies.vz[i];
}

// 5. Second half of kick

__global__ void finish_kick(
    DeviceState bodies,
    const Vector* acceleration,
    unsigned int count
) {
    const unsigned int i =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= count) {
        return;
    }

    const double half_dt = 0.5 * physics_const.dt;

    bodies.vx[i] += half_dt * acceleration[i].x;
    bodies.vy[i] += half_dt * acceleration[i].y;
    bodies.vz[i] += half_dt * acceleration[i].z;
}

class GpuSimulation {

public:

    GpuSimulation(unsigned int count, nbody::Parameters physics, KernelConfig config)
        : count_(count), config_(config), physics_(physics),
          x_(device_buffer<double>(count)), y_(device_buffer<double>(count)),
          z_(device_buffer<double>(count)), vx_(device_buffer<double>(count)),
          vy_(device_buffer<double>(count)), vz_(device_buffer<double>(count)),
          mass_(device_buffer<double>(count)), acceleration_(device_buffer<Vector>(count)) {
        if (count_ == 0 || config_.tile_size == 0)
            throw std::invalid_argument("Body count and tile size must be positive.");
        validate_launch(static_cast<int>(config_.block_size), 4ULL * config_.tile_size * sizeof(double));
        const auto minimum_grid = (count_ + config_.block_size - 1) / config_.block_size;
        if (config_.grid_size == 0) config_.grid_size = minimum_grid;
        if (config_.grid_size < minimum_grid)
            throw std::invalid_argument("Grid size is too small to process all bodies.");
    }

    void upload(const nbody::State& state) {
        state.validate();
        if (state.size() != count_)
            throw std::invalid_argument("State size does not match GPU simulation size.");
        upload_state(state, device_state());
    }

    void upload_physics() {
        DevicePhysics physics_data{
            physics_.gravitational_constant,
            physics_.softening * physics_.softening,
            physics_.dt
        };

        check_cuda(
            cudaMemcpyToSymbol(
                physics_const,
                &physics_data,
                sizeof(DevicePhysics)
            ),
            "Copy physics parameters to constant memory"
        );
    }

    // Initialize acceleration

    void initialize_acceleration() {
        update_acceleration();
    }

    // Advance simulation

    void advance(std::uint64_t steps) {

        for (std::uint64_t step = 0; step < steps; ++step) {

            // First half-kick + drift.
            kick_and_drift<<<
                config_.grid_size,
                config_.block_size
            >>>(
                device_state(),
                acceleration_.get(),
                count_
            );

            check_cuda(
                cudaGetLastError(),
                "Launch kick and drift"
            );

            // Recalculate acceleration at new positions.
            update_acceleration();

            // Second half-kick.
            finish_kick<<<
                config_.grid_size,
                config_.block_size
            >>>(
                device_state(),
                acceleration_.get(),
                count_
            );

            check_cuda(
                cudaGetLastError(),
                "Launch finish kick"
            );
        }
    }

    void download(nbody::State& state) const {
        download_state(state, device_state());
    }

private:

   // Return GPU SoA structure

    DeviceState device_state() const {
        return {
            x_.get(),
            y_.get(),
            z_.get(),
            vx_.get(),
            vy_.get(),
            vz_.get(),
            mass_.get()
        };
    }

    // Update acceleration using 1D tiling

    void update_acceleration() {

        const std::size_t shared_bytes =
            4ULL * config_.tile_size * sizeof(double);

        calculate_acceleration_tiled<<<
            config_.grid_size,
            config_.block_size,
            shared_bytes
        >>>(
            device_state(),
            acceleration_.get(),
            count_,
            config_.tile_size
        );

        check_cuda(
            cudaGetLastError(),
            "Launch acceleration calculation"
        );
    }

    // Members

    unsigned int count_;

    KernelConfig config_;

    nbody::Parameters physics_;

    DeviceBuffer<double> x_, y_, z_, vx_, vy_, vz_, mass_;
    DeviceBuffer<Vector> acceleration_;
};

} // namespace


int main(int argc, char** argv) {
    using namespace nbody;
    try {
        const auto options = parse_options(argc, argv, true, false, KernelConfig{}.tile_size);
        KernelConfig config;
        config.block_size = options.block_size;
        config.tile_size = options.tile_size;

        const auto initial = make_initial_conditions(options.initial, options.physics);
        EnergyReport report(diagnostics(initial.state, options.physics).total_energy());

        GpuSimulation simulation(static_cast<unsigned int>(initial.state.size()), options.physics, config);
        State checkpoint(initial.state.size());
        Timings timings;
        Event gpu_start, compute_start, compute_end;
        gpu_start.record();
        simulation.upload(initial.state);
        simulation.upload_physics();
        compute_start.record();
        simulation.initialize_acceleration();

        const auto interval = options.energy_every == 0 ? options.steps : options.energy_every;
        for (std::uint64_t step = 0; step < options.steps;) {
            const auto batch = std::min(interval, options.steps - step);
            if (step != 0) compute_start.record();
            simulation.advance(batch);
            compute_end.record();
            compute_end.wait();
            const double compute = compute_end.seconds_since(compute_start);
            timings.compute += compute;
            timings.with_transfer += step == 0 ? compute_end.seconds_since(gpu_start) : compute;

            // We check this run's state after stopping the timer.
            simulation.download(checkpoint);
            check_cuda(cudaStreamSynchronize(nullptr), "Wait for the energy checkpoint");
            report.observe(diagnostics(checkpoint, options.physics).total_energy());
            step += batch;
        }
        return print_benchmark("gpu-tiled-resident", options, timings, report);
    } catch (const std::exception& error) {
        std::cerr << "nbody_gpu_tiled_resident: " << error.what() << '\n';
        return 1;
    }
}
