// #include <cuda_runtime.h>
// #include "benchmark.hpp"
// #include "gpu.hpp"

// #include <algorithm>
// #include <cmath>
// #include <cstdint>
// #include <iostream>
// #include <limits>
// #include <memory>
// #include <stdexcept>
// #include <string>
// #include <vector>

// namespace {

// using Vector = nbody::Vec3;

// struct DevicePhysics {
//     double gravitational_constant;
//     double softening_squared;
//     double dt;
// };

// struct KernelConfig {
//     unsigned int tile_size = 256;
//     unsigned int block_size = 256;
//     unsigned int grid_size = 0; // 0 means automatic
// };

// struct DeviceState {
//     double* x;
//     double* y;
//     double* z;
//     double* vx;
//     double* vy;
//     double* vz;
//     double* mass;
// };
// // In the constant memory
// __constant__ DevicePhysics physics_const;

// // 2. CUDA error handling and memory allocation

// void check_cuda(cudaError_t error, const char* operation) {
//     if (error != cudaSuccess) {
//         throw std::runtime_error(
//             std::string(operation) + ": " +
//             cudaGetErrorString(error)
//         );
//     }
// }

// template <typename T>
// auto device_buffer(unsigned int count) {
//     T* buffer = nullptr;

//     check_cuda(
//         cudaMalloc(&buffer, sizeof(T) * count),
//         "Allocate GPU memory"
//     );

//     return std::unique_ptr<T, decltype(&cudaFree)>(
//         buffer, cudaFree
//     );
// }

// // 3. 1D tiled acceleration kernel

// __global__ void calculate_acceleration_tiled_reduction(
//     const DeviceState bodies,
//     Vector* acceleration,
//     unsigned int count,
//     unsigned int tile_size)
// {
//     // One block computes the acceleration of one target body.
//     const unsigned int i = blockIdx.x;
//     const unsigned int tid = threadIdx.x;

//     if (i >= count) return;

//     // Target body's position.
//     const double xi = bodies.x[i];
//     const double yi = bodies.y[i];
//     const double zi = bodies.z[i];

//     // Shared memory layout:
//     // 4 arrays for source tiles + 3 arrays for reduction.
//     extern __shared__ double shared[];

//     double* sx = shared;
//     double* sy = sx + tile_size;
//     double* sz = sy + tile_size;
//     double* sm = sz + tile_size;

//     double* rx = sm + tile_size;
//     double* ry = rx + blockDim.x;
//     double* rz = ry + blockDim.x;

//     // Each thread accumulates its own partial acceleration.
//     double ax = 0.0;
//     double ay = 0.0;
//     double az = 0.0;

//     // Process all source bodies, tile by tile.
//     for (unsigned int base = 0; base < count; base += tile_size)
//     {
//         // 1. Cooperatively load the current tile.
//         for (unsigned int k = tid; k < tile_size; k += blockDim.x)
//         {
//             const unsigned int j = base + k;

//             if (j < count)
//             {
//                 sx[k] = bodies.x[j];
//                 sy[k] = bodies.y[j];
//                 sz[k] = bodies.z[j];
//                 sm[k] = bodies.mass[j];
//             }
//             else
//             {
//                 sx[k] = 0.0;
//                 sy[k] = 0.0;
//                 sz[k] = 0.0;
//                 sm[k] = 0.0;
//             }
//         }

//         // Wait until the complete tile is loaded.
//         __syncthreads();

//         // 2. Each thread processes its assigned source bodies.
//         for (unsigned int k = tid; k < tile_size; k += blockDim.x)
//         {
//             const unsigned int j = base + k;

//             if (j >= count || j == i)
//                 continue;

//             const double dx = sx[k] - xi;
//             const double dy = sy[k] - yi;
//             const double dz = sz[k] - zi;

//             const double r2 =
//                 dx * dx + dy * dy + dz * dz +
//                 physics_const.softening_squared;

//             if (!(r2 > 0.0) || !isfinite(r2))
//             {
//                 ax = nan("");
//                 ay = nan("");
//                 az = nan("");
//                 continue;
//             }

//             const double inv_r = 1.0 / sqrt(r2);

//             const double factor =
//                 physics_const.gravitational_constant * sm[k] *
//                 inv_r * inv_r * inv_r;

//             ax += factor * dx;
//             ay += factor * dy;
//             az += factor * dz;
//         }

//         // 3. Ensure all threads have finished reading this tile
//         // before it is overwritten by the next one.
//         __syncthreads();
//     }

//     // 4. Store each thread's partial acceleration in shared memory.
//     rx[tid] = ax;
//     ry[tid] = ay;
//     rz[tid] = az;

//     __syncthreads();

//     // 5. Tree reduction.
//     // blockDim.x must be a power of two.
//     for (unsigned int stride = blockDim.x / 2;
//          stride > 0;
//          stride /= 2)
//     {
//         if (tid < stride)
//         {
//             rx[tid] += rx[tid + stride];
//             ry[tid] += ry[tid + stride];
//             rz[tid] += rz[tid + stride];
//         }

//         __syncthreads();
//     }

//     // 6. Thread 0 writes the final acceleration.
//     if (tid == 0)
//     {
//         acceleration[i] = {rx[0], ry[0], rz[0]};
//     }
// }

// // 4. First half of kick and drift

// __global__ void kick_and_drift(
//     DeviceState bodies,
//     const Vector* acceleration,
//     unsigned int count
// ) {
//     const unsigned int i =
//         blockIdx.x * blockDim.x + threadIdx.x;

//     if (i >= count) {
//         return;
//     }
//     const double dt = physics_const.dt;
//     const double half_dt = 0.5 * dt;

//     // First half-kick.
//     bodies.vx[i] += half_dt * acceleration[i].x;
//     bodies.vy[i] += half_dt * acceleration[i].y;
//     bodies.vz[i] += half_dt * acceleration[i].z;

//     // Drift.
//     bodies.x[i] += dt * bodies.vx[i];
//     bodies.y[i] += dt * bodies.vy[i];
//     bodies.z[i] += dt * bodies.vz[i];
// }

// // 5. Second half of kick

// __global__ void finish_kick(
//     DeviceState bodies,
//     const Vector* acceleration,
//     unsigned int count
// ) {
//     const unsigned int i =
//         blockIdx.x * blockDim.x + threadIdx.x;

//     if (i >= count) {
//         return;
//     }

//     const double half_dt = 0.5 * physics_const.dt;

//     bodies.vx[i] += half_dt * acceleration[i].x;
//     bodies.vy[i] += half_dt * acceleration[i].y;
//     bodies.vz[i] += half_dt * acceleration[i].z;
// }

// // 6. CUDA event wrapper

// class Event {
// public:
//     Event() {
//         check_cuda(
//             cudaEventCreate(&event_),
//             "Create CUDA event"
//         );
//     }

//     ~Event() {
//         cudaEventDestroy(event_);
//     }

//     Event(const Event&) = delete;
//     Event& operator=(const Event&) = delete;

//     void record() const {
//         check_cuda(
//             cudaEventRecord(event_),
//             "Record CUDA event"
//         );
//     }

//     void wait() const {
//         check_cuda(
//             cudaEventSynchronize(event_),
//             "Wait for CUDA event"
//         );
//     }

//     double seconds_since(const Event& start) const {
//         float milliseconds = 0.0f;

//         check_cuda(
//             cudaEventElapsedTime(
//                 &milliseconds,
//                 start.event_,
//                 event_
//             ),
//             "Read CUDA event time"
//         );

//         return milliseconds / 1000.0;
//     }

// private:
//     cudaEvent_t event_ = nullptr;
// };

// // 7. GPU simulation

// class GpuSimulation {

// public:

//     GpuSimulation(
//         unsigned int count,
//         nbody::Parameters physics,
//         KernelConfig config
//     )
//         : count_(count),
//           config_(config),
//           physics_(physics),

//           x_(device_buffer<double>(count)),
//           y_(device_buffer<double>(count)),
//           z_(device_buffer<double>(count)),

//           vx_(device_buffer<double>(count)),
//           vy_(device_buffer<double>(count)),
//           vz_(device_buffer<double>(count)),

//           mass_(device_buffer<double>(count)),

//           acceleration_(device_buffer<Vector>(count))
//     {
//         if (count_ == 0) {
//             throw std::invalid_argument(
//                 "The number of bodies must be positive."
//             );
//         }

//         if (config_.tile_size == 0 ||
//             config_.block_size == 0) {
//             throw std::invalid_argument(
//                 "Tile size and block size must be positive."
//             );
//         }

//         if ((config_.block_size & (config_.block_size - 1)) != 0) {
//             throw std::invalid_argument(
//                 "Block size must be a power of two."
//             );
//         }

//         // Automatically calculate grid size if not specified.
//         const unsigned int minimum_grid =
//             (count_ + config_.block_size - 1)
//             / config_.block_size;

//         if (config_.grid_size == 0) {
//             config_.grid_size = minimum_grid;
//         }

//         if (config_.grid_size < minimum_grid) {
//             throw std::invalid_argument(
//                 "Grid size is too small to process all bodies."
//             );
//         }

//         // Validate block size against GPU limits.
//         int device = 0;
//         int max_threads = 0;
//         int max_shared_memory = 0;

//         check_cuda(cudaGetDevice(&device), "Get CUDA device");

//         check_cuda(
//             cudaDeviceGetAttribute(
//                 &max_threads,
//                 cudaDevAttrMaxThreadsPerBlock,
//                 device
//             ),
//             "Get maximum threads per block"
//         );

//         check_cuda(
//             cudaDeviceGetAttribute(
//                 &max_shared_memory,
//                 cudaDevAttrMaxSharedMemoryPerBlock,
//                 device
//             ),
//             "Get maximum shared memory"
//         );

//         if (config_.block_size > static_cast<unsigned int>(max_threads)) {
//             throw std::invalid_argument(
//                 "Block size exceeds the GPU limit."
//             );
//         }

//         const std::size_t shared_bytes =
//             (4ULL * config_.tile_size +
//             3ULL * config_.block_size) * sizeof(double);

//         if (shared_bytes > max_shared_memory) {
//             throw std::invalid_argument(
//                 "Tile size requires too much shared memory."
//             );
//         }
//     }

//     // Upload initial state: CPU SoA -> GPU SoA

//     void upload(const nbody::State& state) {

//         state.validate();

//         if (state.size() != count_) {
//             throw std::invalid_argument(
//                 "State size does not match GPU simulation size."
//             );
//         }

//         const std::size_t bytes =
//             count_ * sizeof(double);

//         check_cuda(
//             cudaMemcpy(x_.get(), state.x.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload x"
//         );

//         check_cuda(
//             cudaMemcpy(y_.get(), state.y.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload y"
//         );

//         check_cuda(
//             cudaMemcpy(z_.get(), state.z.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload z"
//         );

//         check_cuda(
//             cudaMemcpy(vx_.get(), state.vx.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload vx"
//         );

//         check_cuda(
//             cudaMemcpy(vy_.get(), state.vy.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload vy"
//         );

//         check_cuda(
//             cudaMemcpy(vz_.get(), state.vz.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload vz"
//         );

//         check_cuda(
//             cudaMemcpy(mass_.get(), state.mass.data(), bytes,
//                        cudaMemcpyHostToDevice),
//             "Upload mass"
//         );
//     }

//     void upload_physics() {
//         DevicePhysics physics_data{
//             physics_.gravitational_constant,
//             physics_.softening * physics_.softening,
//             physics_.dt
//         };

//         check_cuda(
//             cudaMemcpyToSymbol(
//                 physics_const,
//                 &physics_data,
//                 sizeof(DevicePhysics)
//             ),
//             "Copy physics parameters to constant memory"
//         );
//     }

//     // Initialize acceleration

//     void initialize_acceleration() {
//         update_acceleration();
//     }

//     // Advance simulation

//     void advance(std::uint64_t steps) {

//         for (std::uint64_t step = 0; step < steps; ++step) {

//             // First half-kick + drift.
//             kick_and_drift<<<
//                 config_.grid_size,
//                 config_.block_size
//             >>>(
//                 device_state(),
//                 acceleration_.get(),
//                 count_
//             );

//             check_cuda(
//                 cudaGetLastError(),
//                 "Launch kick and drift"
//             );

//             // Recalculate acceleration at new positions.
//             update_acceleration();

//             // Second half-kick.
//             finish_kick<<<
//                 config_.grid_size,
//                 config_.block_size
//             >>>(
//                 device_state(),
//                 acceleration_.get(),
//                 count_
//             );

//             check_cuda(
//                 cudaGetLastError(),
//                 "Launch finish kick"
//             );
//         }
//     }

//     // Download GPU -> CPU

//     void download(nbody::State& state) const {

//         if (state.size() != count_) {
//             throw std::invalid_argument(
//                 "State size does not match GPU simulation size."
//             );
//         }
        
//         const std::size_t bytes =
//             count_ * sizeof(double);

//         check_cuda(
//             cudaMemcpy(state.x.data(), x_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download x"
//         );

//         check_cuda(
//             cudaMemcpy(state.y.data(), y_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download y"
//         );

//         check_cuda(
//             cudaMemcpy(state.z.data(), z_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download z"
//         );

//         check_cuda(
//             cudaMemcpy(state.vx.data(), vx_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download vx"
//         );

//         check_cuda(
//             cudaMemcpy(state.vy.data(), vy_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download vy"
//         );

//         check_cuda(
//             cudaMemcpy(state.vz.data(), vz_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download vz"
//         );

//         check_cuda(
//             cudaMemcpy(state.mass.data(), mass_.get(), bytes,
//                        cudaMemcpyDeviceToHost),
//             "Download mass"
//         );
//     }

// private:

//    // Return GPU SoA structure

//     DeviceState device_state() const {
//         return {
//             x_.get(),
//             y_.get(),
//             z_.get(),
//             vx_.get(),
//             vy_.get(),
//             vz_.get(),
//             mass_.get()
//         };
//     }

//     // Update acceleration using 1D tiling

//     void update_acceleration() {
//         const unsigned int grid_size = count_;

//         const size_t shared_bytes =
//             (4ULL * config_.tile_size + 3ULL * config_.block_size)
//             * sizeof(double);

//         calculate_acceleration_tiled_reduction
//             <<<grid_size, config_.block_size, shared_bytes>>>(
//                 device_state(),
//                 acceleration_.get(),
//                 count_,
//                 config_.tile_size
//             );


//         check_cuda(
//             cudaGetLastError(),
//             "Launch acceleration calculation"
//         );
//     }

//     // Members

//     unsigned int count_;

//     KernelConfig config_;

//     nbody::Parameters physics_;

//     std::unique_ptr<double, decltype(&cudaFree)> x_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> y_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> z_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> vx_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> vy_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> vz_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<double, decltype(&cudaFree)> mass_{
//         device_buffer<double>(0)
//     };

//     std::unique_ptr<Vector, decltype(&cudaFree)> acceleration_{
//         device_buffer<Vector>(0)
//     };
// };

// } // namespace


// int main(int argc, char** argv) {
//     using namespace nbody;

//     try {
//         const auto options = parse_options(argc, argv, true, false, KernelConfig{}.tile_size);

//         // Configure the CUDA kernel.
//         KernelConfig config;
//         config.block_size = options.block_size;
//         config.tile_size = options.tile_size;

//         // Build initial conditions.
//         const auto initial =
//             make_initial_conditions(options.initial, options.physics);

//         EnergyReport report(
//             diagnostics(initial.state, options.physics).total_energy()
//         );

//         // Create GPU simulation.
//         GpuSimulation simulation(
//             static_cast<unsigned int>(initial.state.size()),
//             options.physics,
//             config
//         );

//         State checkpoint(initial.state.size());

//         Timings timings;
//         Event gpu_start, compute_start, compute_end;

//         // Upload initial state and physics parameters.
//         gpu_start.record();

//         simulation.upload(initial.state);
//         simulation.upload_physics();

//         compute_start.record();

//         // Compute initial acceleration.
//         simulation.initialize_acceleration();

//         // Energy checkpoint interval.
//         const auto interval =
//             options.energy_every == 0
//                 ? options.steps
//                 : options.energy_every;

//         for (std::uint64_t step = 0; step < options.steps;) {

//             const auto batch =
//                 std::min(interval, options.steps - step);

//             if (step != 0) {
//                 compute_start.record();
//             }

//             // Execute simulation steps.
//             simulation.advance(batch);

//             compute_end.record();
//             compute_end.wait();

//             // Measure GPU computation time.
//             const double compute =
//                 compute_end.seconds_since(compute_start);

//             timings.compute += compute;

//             timings.with_transfer +=
//                 step == 0
//                     ? compute_end.seconds_since(gpu_start)
//                     : compute;

//             // Download state for energy evaluation.
//             simulation.download(checkpoint);

//             report.observe(
//                 diagnostics(checkpoint, options.physics).total_energy()
//             );

//             step += batch;
//         }

//         return print_benchmark("gpu-advanced-optim", options, timings, report);

//     } catch (const std::exception& error) {

//         std::cerr << "nbody_gpu_advanced_optim: "
//                   << error.what() << '\n';

//         return 1;
//     }
// }




//-------------------------------------------------------------------
// #include <cuda_runtime.h>

// #include <cmath>
// #include <memory>
// #include <stdexcept>
// #include <string>
// #include <vector>
// #include <limits>

// #include "gpu.hpp"
// #include "benchmark.hpp"

// namespace {

// using Vector = nbody::Vec3;

// struct DeviceState {
//     double* x;
//     double* y;
//     double* z;
//     double* mass;
// };

// void check_cuda(cudaError_t error, const char* operation)
// {
//     if (error != cudaSuccess) {
//         throw std::runtime_error(
//             std::string(operation) + ": " +
//             cudaGetErrorString(error)
//         );
//     }
// }

// template <typename T>
// auto device_buffer(unsigned int count)
// {
//     T* buffer = nullptr;

//     check_cuda(
//         cudaMalloc(
//             reinterpret_cast<void**>(&buffer),
//             sizeof(T) * count
//         ),
//         "Allocate GPU memory"
//     );

//     return std::unique_ptr<T, decltype(&cudaFree)>(
//         buffer, cudaFree
//     );
// }

// // ============================================================
// // 1. CUDA kernel
// // ============================================================

// __global__ void calculate_acceleration_tiled_reduction(
//     const DeviceState bodies,
//     Vector* acceleration,
//     unsigned int count,
//     double G,
//     double softening_squared,
//     unsigned int tile_size)
// {
//     const unsigned int i = blockIdx.x;
//     const unsigned int tid = threadIdx.x;

//     if (i >= count)
//         return;

//     const double xi = bodies.x[i];
//     const double yi = bodies.y[i];
//     const double zi = bodies.z[i];

//     extern __shared__ double shared[];

//     double* sx = shared;
//     double* sy = sx + tile_size;
//     double* sz = sy + tile_size;
//     double* sm = sz + tile_size;

//     double* rx = sm + tile_size;
//     double* ry = rx + blockDim.x;
//     double* rz = ry + blockDim.x;

//     double ax = 0.0;
//     double ay = 0.0;
//     double az = 0.0;

//     // Process source bodies tile by tile.
//     for (unsigned int base = 0; base < count; base += tile_size)
//     {
//         // Load source bodies into shared memory.
//         for (unsigned int k = tid;
//              k < tile_size;
//              k += blockDim.x)
//         {
//             const unsigned int j = base + k;

//             if (j < count) {
//                 sx[k] = bodies.x[j];
//                 sy[k] = bodies.y[j];
//                 sz[k] = bodies.z[j];
//                 sm[k] = bodies.mass[j];
//             }
//             else {
//                 sx[k] = 0.0;
//                 sy[k] = 0.0;
//                 sz[k] = 0.0;
//                 sm[k] = 0.0;
//             }
//         }

//         __syncthreads();

//         // Compute partial accelerations.
//         for (unsigned int k = tid; k < tile_size; k += blockDim.x)
//         {
//             const unsigned int j = base + k;

//             if (j >= count || j == i)
//                 continue;

//             const double dx = sx[k] - xi;
//             const double dy = sy[k] - yi;
//             const double dz = sz[k] - zi;

//             const double r2 =
//                 dx * dx + dy * dy + dz * dz +
//                 softening_squared;

//             if (!(r2 > 0.0) || !isfinite(r2)) {
//                 ax = nan("");
//                 ay = nan("");
//                 az = nan("");
//                 continue;
//             }

//             const double inv_r = 1.0 / sqrt(r2);

//             const double factor =
//                 G * sm[k] * inv_r * inv_r * inv_r;

//             ax += factor * dx;
//             ay += factor * dy;
//             az += factor * dz;
//         }

//         __syncthreads();
//     }

//     // Store partial results.
//     rx[tid] = ax;
//     ry[tid] = ay;
//     rz[tid] = az;

//     __syncthreads();

//     // Tree reduction.
//     for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2)
//     {
//         if (tid < stride) {
//             rx[tid] += rx[tid + stride];
//             ry[tid] += ry[tid + stride];
//             rz[tid] += rz[tid + stride];
//         }

//         __syncthreads();
//     }

//     // Write final acceleration.
//     if (tid == 0) {
//         acceleration[i] = {
//             rx[0],
//             ry[0],
//             rz[0]
//         };
//     }
// }

// } // namespace


// // ============================================================
// // 2. GPU acceleration function
// // ============================================================

// namespace nbody {

// void gpu_direct_acceleration(
//     const State& state,
//     const Parameters& physics,
//     Acceleration& result,
//     int threads_per_block)
// {
//     gpu_direct_acceleration(
//         state,
//         physics,
//         result,
//         threads_per_block,
//         pairwise_default_tile_size
//     );
// }

// void gpu_direct_acceleration(
//     const State& state,
//     const Parameters& parameters,
//     Acceleration& acceleration,
//     int threads_per_block,
//     unsigned int tile_size)
// {
//     state.validate();
//     parameters.validate();

//     if (threads_per_block <= 0 ||
//         threads_per_block > 1024)
//     {
//         throw std::invalid_argument("Invalid block size");
//     }

//     if ((threads_per_block & (threads_per_block - 1)) != 0) {
//         throw std::invalid_argument(
//             "Block size must be a power of two"
//         );
//     }

//     const std::size_t n = state.size();

//     if (n > std::numeric_limits<unsigned int>::max()) {
//         throw std::invalid_argument("Too many bodies");
//     }

//     const unsigned int count = static_cast<unsigned int>(n);

//     acceleration.x.resize(n);
//     acceleration.y.resize(n);
//     acceleration.z.resize(n);

//     if (count == 0)
//         return;

//     // Tile size must be supplied by the script.
//     // Replace this with the value received through your
//     // existing configuration/benchmark mechanism.

//     // Allocate GPU memory.
//     auto d_x = device_buffer<double>(count);
//     auto d_y = device_buffer<double>(count);
//     auto d_z = device_buffer<double>(count);
//     auto d_mass = device_buffer<double>(count);
//     auto d_acceleration = device_buffer<Vector>(count);

//     // Copy input data to GPU.
//     check_cuda(
//         cudaMemcpy(d_x.get(), state.x.data(),
//                    count * sizeof(double), cudaMemcpyHostToDevice),
//         "Copy x positions"
//     );

//     check_cuda(
//         cudaMemcpy(d_y.get(), state.y.data(),
//                    count * sizeof(double), cudaMemcpyHostToDevice),
//         "Copy y positions"
//     );

//     check_cuda(
//         cudaMemcpy(d_z.get(), state.z.data(),
//                    count * sizeof(double), cudaMemcpyHostToDevice),
//         "Copy z positions"
//     );

//     check_cuda(
//         cudaMemcpy(d_mass.get(), state.mass.data(),
//                    count * sizeof(double), cudaMemcpyHostToDevice),
//         "Copy masses"
//     );

//     DeviceState d_bodies {
//         d_x.get(),
//         d_y.get(),
//         d_z.get(),
//         d_mass.get()
//     };

//     const unsigned int block_size =
//         static_cast<unsigned int>(threads_per_block);

//     dim3 grid(count);
//     dim3 threads(block_size);

//     const size_t shared_memory_size =
//         (4ULL * tile_size + 3ULL * block_size) * sizeof(double);

//     // Launch kernel directly.
//     calculate_acceleration_tiled_reduction
//         <<<grid, threads, shared_memory_size>>>(
//             d_bodies,
//             d_acceleration.get(),
//             count,
//             parameters.gravitational_constant,
//             parameters.softening * parameters.softening,
//             static_cast<unsigned int>(tile_size)
//         );

//     check_cuda(cudaGetLastError(), "Launch tiled acceleration kernel");
//     check_cuda(cudaDeviceSynchronize(), "Execute tiled acceleration kernel");

//     // Copy results back to CPU.
//     std::vector<Vector> host_acceleration(count);

//     check_cuda(
//         cudaMemcpy(
//             host_acceleration.data(),
//             d_acceleration.get(),
//             count * sizeof(Vector),
//             cudaMemcpyDeviceToHost
//         ),
//         "Copy acceleration results"
//     );

//     // Convert Vec3 array to Acceleration structure.
//     for (unsigned int i = 0; i < count; ++i) {
//         acceleration.x[i] = host_acceleration[i].x;
//         acceleration.y[i] = host_acceleration[i].y;
//         acceleration.z[i] = host_acceleration[i].z;
//     }
// }

// } // namespace nbody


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


#include <cuda_runtime.h>

#include "gpu.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

// Structure contenant uniquement les données nécessaires au kernel.
struct DeviceState {
    double* x;
    double* y;
    double* z;
    double* mass;
};

// Gestion des erreurs CUDA.
void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(error)
        );
    }
}

// Allocation mémoire GPU.
template <typename T>
auto device_buffer(std::size_t count) {
    T* buffer = nullptr;

    if (count > 0) {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&buffer),
                sizeof(T) * count
            ),
            "Allocate GPU memory"
        );
    }

    return std::unique_ptr<T, decltype(&cudaFree)>(
        buffer, cudaFree
    );
}

// ------------------------------------------------------------
// 1D TILED ACCELERATION KERNEL
// ------------------------------------------------------------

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

} // anonymous namespace


// ------------------------------------------------------------
// HOST FUNCTION
// ------------------------------------------------------------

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
    acceleration.resize(count);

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
    calculate_acceleration_tiled<<<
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
        "Launch calculate_acceleration_tiled"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Synchronize acceleration kernel"
    );

    // Copy acceleration components from GPU to CPU.
    check_cuda(
        cudaMemcpy(
            acceleration.data(),
            d_acceleration.get(),
            count * sizeof(Vector),
            cudaMemcpyDeviceToHost
        ),
        "Copy acceleration to CPU"
    );
}

} // namespace nbody
