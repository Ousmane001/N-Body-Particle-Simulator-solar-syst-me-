# Simulation engine

This is the C++ and CUDA part of our simulator. The browser uses the CPU engine
for the live view. For benchmarks, we run each CPU or GPU variant on the same
star cluster for a fixed number of steps.

## Build

The build requires CMake 3.21 or later and a C++17 compiler. The commands run
from the root of `nbody-gpu`.

```sh
cmake -S Engine -B build
cmake --build build --parallel
```

The CPU executable is `build/nbody_cpu`. CMake adds the GPU executables when
it finds a CUDA compiler. Running a GPU variant requires the CUDA toolkit
and an NVIDIA GPU.

## Main files

- The state holds positions, velocities, masses and physics settings. [state.hpp](include/state.hpp)
- The CPU and CUDA force functions calculate gravitational acceleration. [CPU](src/cpu/naive.cpp) · [CUDA](src/gpu/naive.cu)
- The integrator advances the system using those accelerations. [Integration with separate arrays](src/common/simulation.cpp) · [Integration with one object per body](include/naive_benchmark.hpp)
- The initial conditions define how bodies start in each scenario. [initial_conditions.cpp](src/common/initial_conditions.cpp)
- The diagnostics calculate energy, momentum and center of mass. [diagnostics.cpp](src/common/diagnostics.cpp)
- The main program selects live mode or a benchmark. [main.cpp](src/main.cpp)

## 1. The state

`State` stores one array per quantity.

```text
x[i], y[i], z[i]       position of body i
vx[i], vy[i], vz[i]    velocity of body i
mass[i]               mass of body i
```

All arrays have the same length and use double precision. A separate
`Acceleration` stores ax, ay and az for each body. The model uses normalized
units with G set to 1 by default.

## 2. Gravity calculation

For each body `i`, we sum the acceleration caused by the other bodies `j`.

```text
d = position[j] - position[i]
r2 = dot(d, d) + epsilon * epsilon
acceleration[i] += G * mass[j] * d / (r2 * sqrt(r2))
```

The loop skips `j = i`. The target mass cancels when we divide the force by
that mass. A positive `epsilon` keeps the denominator away from zero when
bodies are close together. The calculation visits N(N−1) pairs in total, so
its cost is O(N²). In the simplest CUDA version, each thread writes the
acceleration for one body.

## 3. Leapfrog integration

`CpuSimulation::step()` advances the system in three stages.

```text
KICK    velocity += 0.5 * dt * old_acceleration
DRIFT   position += dt * velocity
        compute acceleration using ALL new positions
KICK    velocity += 0.5 * dt * new_acceleration
```

The first kick uses the acceleration at the initial positions. Each step
recalculates the accelerations after all positions have changed and keeps
them for the next step. At the end of a step, positions and velocities
describe the same time. The default values are `dt = 0.001`, `epsilon = 0.02`
and `G = 1`.

## 4. Initial conditions

We shift the initial positions and velocities so the center of mass starts
at the origin with zero net momentum. Random scenarios use seed 42 by default.

- `binary` starts two equal masses on a circular orbit with softening.
- `solar` uses nine bodies with normalized masses and orbital radii.
- `cluster` samples positions uniformly in a sphere, sets the total mass to 100 and scales the velocities so `2K / |U| = 1`.
- `galaxy` places a thick spiral disk around a dominant central mass.
- `merger` starts two to four tilted disks moving toward each other.

## 5. Live communication

Without `--steps`, the executable writes a JSON `ready` message to stdout and
then reads one command per line from stdin.

```text
step 10
step 10
quit
```

`step N` performs N fixed integration steps and immediately emits a JSON
`state` message containing the current positions, time, step count, group
centers and compute duration. N must be between 1 and 1000. Messages are
flushed so the display receives them immediately. Nothing is saved to disk.

The relay requests only one batch at a time. Pause means that no new batch
is requested. Restart replaces the process with the same initial conditions.

To try the live protocol from the project root, send a couple of steps to the CPU engine.

```sh
printf 'step 10\nstep 10\nquit\n' | build/nbody_cpu --scenario solar
```

The live engine runs on the local CPU. The browser receives positions from
the relay. [live.cpp](src/common/live.cpp)

## 6. Benchmark variants

The benchmark script builds and runs the selected variant on `cluster`.
These examples use the same body count and number of steps.

```sh
scripts/benchmark.sh cpu-naive --body 1024 --steps 20
scripts/benchmark.sh cpu-separate-arrays --body 1024 --steps 20
scripts/benchmark.sh cpu-openmp --body 1024 --steps 20 --threads 4
scripts/benchmark.sh cpu-pairwise --body 1024 --steps 20 --threads 4
scripts/benchmark.sh gpu-naive --body 1024 --steps 20
scripts/benchmark.sh gpu-separate-arrays --body 1024 --steps 20
scripts/benchmark.sh gpu-coalesced-tiled --body 1024 --steps 20
scripts/benchmark.sh gpu-tiled-configurable --body 1024 --steps 20 --tile-size 32
scripts/benchmark.sh gpu-tiled-resident --body 1024 --steps 20
scripts/benchmark.sh gpu-block-reduction --body 1024 --steps 20 --tile-size 32
scripts/benchmark.sh gpu-pairwise --body 1024 --steps 20
scripts/benchmark.sh gpu-pairwise-tiled --body 1024 --steps 20
scripts/benchmark.sh gpu-warp-shuffle --body 1024 --steps 20
scripts/benchmark.sh gpu-barnes-hut --body 1024 --steps 20
```

### CPU variants

- `cpu-naive` stores each body as one object and calculates all its interactions. [Source](src/cpu/naive.cpp)
- `cpu-separate-arrays` stores each coordinate and mass in its own array. The live view uses this version. [Source](src/cpu/separate_arrays.cpp)
- `cpu-openmp` uses the same loop and splits the target bodies across threads. If OpenMP is missing, it runs on one thread. [Source](src/cpu/openmp.cpp)
- `cpu-pairwise` visits each pair once using `i < j`. Each thread keeps its own sums, and we add those sums at the end. On Slurm, request at least as many CPUs per task as you pass to `--threads`. [Source](src/cpu/pairwise.cpp)

### GPU variants

- `gpu-naive` uses one object per body and one thread per target. Each force call sends the body array to the GPU and copies the accelerations back. [Source](src/gpu/naive.cu)
- `gpu-separate-arrays` reads positions and masses from separate arrays in global memory, with one thread per target. [Source](src/gpu/separate_arrays.cu)
- `gpu-coalesced-tiled` uses the same arrays and transfers, then loads each tile into shared memory so threads can reuse it. The tile size equals the block size. Compare it with `gpu-separate-arrays` to see the effect of tiling. [Source](src/gpu/coalesced_tiled.cu)
- `gpu-tiled-configurable` uses Houda Rachidi's force kernel, previously named `forces_advanced1.cu`. You can change the tile size while keeping the block size fixed. [Source](src/gpu/tiled_configurable.cu)
- `gpu-tiled-resident` uses Houda's tiled force kernel, keeps the state on the GPU between steps and also runs the integration there. [Source](src/gpu/tiled_resident.cu)
- `gpu-block-reduction` uses Houda's reduction kernel. A whole block works on one target and adds up its partial accelerations. Use a power of two for the block size. [Source](src/gpu/block_reduction.cu)
- `gpu-pairwise` calculates each pair once and uses atomic additions to update both bodies. [Source](src/gpu/pairwise.cu)
- `gpu-pairwise-tiled` groups pairs in 2D tiles, 16 × 16 by default. Each block adds up contributions in shared memory before writing them with atomics. [Source](src/gpu/pairwise_tiled.cu)
- `gpu-warp-shuffle` shares source positions and masses between the threads in a warp using their registers. Use a block size divisible by 32. [Source](src/gpu/warp_shuffle.cu)
- `gpu-barnes-hut` groups distant bodies in an octree to approximate their effect. The opening angle is fixed at 0.5. Compare the accelerations with an all-pairs solver before comparing speeds. Use a block size divisible by 32. [Source](src/gpu/barnes_hut.cu)

CUDA runs use 256 threads per block by default. `--tiles` tries tile sizes
8, 16 and 32 where the tile size can be set. `--blocks` tries block sizes
256, 512 and 1024. Use `--dry-run` with the sweep form to preview the result
files without a CUDA build.

### Results and timing

Each run replaces `results/<variant>.json`. The summary contains `algo`,
`nbodies`, `steps`, `compute_seconds`, `compute_with_transfer_seconds`,
`simulated_time_per_step` and `energy_delta`.

- **CPU variants.** Both timing fields cover the first force calculation and the integration steps.
- **GPU forces with CPU integration.** `compute_seconds` adds up the force calls on the GPU. The transfer field also counts copies to and from the GPU. The two pairwise variants include the time spent clearing their output arrays in both fields.
- **Tiled resident.** The compute field includes the initial force calculation and GPU integration. The second field adds the first upload. We download the checkpoints for energy checks outside these intervals.
- **Barnes–Hut.** The compute field times the steps after the initial tree and forces are set up. The second field spans the initial upload through the last energy check, including the checkpoint downloads and energy diagnostics.

### Energy checks

Total energy is the sum of kinetic and potential energy. The potential
energy uses the same softening as the forces and counts each body pair once.
`energy_delta` is the final energy minus the initial energy.

The default checks run at the start and end. `--energy-every K` adds a check
every K steps when K is positive. `--max-energy-drift X` applies
a relative limit to the largest measured change from the initial energy.
For example, `--max-energy-drift 0.001` sets a limit of 0.1%. A run that
exceeds the limit saves its JSON and exits with status 2.

## 7. Plot benchmark results

```sh
scripts/plot_benchmarks.py results/gpu-separate-arrays.json results/gpu-coalesced-tiled.json

# Compare the reported timings for the two tiled variants
scripts/plot_benchmarks.py results/gpu-coalesced-tiled.json results/gpu-tiled-resident.json
```

For these plots, use files with the same `nbodies` and `steps`. The script
writes one PNG per JSON in `results/plots/`. It shows both timing fields on
the same y-axis scale across all the plots. Plotting requires Python 3
and gnuplot, available via `brew install gnuplot` on macOS or
`sudo apt install gnuplot` on Debian/Ubuntu.

To plot one curve per algorithm, use `--x-axis nbodies` with JSONs that
share the same `steps`, or `--x-axis steps` with JSONs that share the same
`nbodies`. This produces one image per timing metric.
[Example commands](../README.md#plot-runtime-as-the-number-of-bodies-grows)
