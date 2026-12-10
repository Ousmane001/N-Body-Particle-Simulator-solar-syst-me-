# N-Body Simulation

We built an N-body simulator to see how bodies move under gravity and to compare
CPU and CUDA implementations. The browser shows the CPU simulation live.
For our benchmarks, we start from the same star cluster and save the timings
and energy change in JSON files.

## 1. Install the tools

The engine needs a C++17 compiler and CMake 3.21 or later. The live interface
uses Node.js 24 and npm. The plot script uses Python 3 and gnuplot.

### macOS

On a fresh Mac, the first command opens the installer for the compiler and
Git. After it finishes, the second command installs Homebrew. [Homebrew installation](https://docs.brew.sh/Installation)

```sh
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

If `brew` is missing from the terminal after installation, the installer prints
a `brew shellenv` command to add it to the path. [Homebrew setup](https://docs.brew.sh/Installation)

```sh
brew install cmake node@24 python gnuplot
export PATH="$(brew --prefix node@24)/bin:$PATH"
```

### Ubuntu 24.04

```sh
sudo apt update
sudo apt install git build-essential cmake curl ca-certificates python3 gnuplot
```

For the frontend, nvm installs Node.js 24 and npm in the current user's home
directory. [nvm installation](https://github.com/nvm-sh/nvm#install--update-script)

```sh
export NVM_DIR="$HOME/.nvm"
mkdir -p "$NVM_DIR"
curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.41.0/install.sh | bash
. "$NVM_DIR/nvm.sh"
nvm install 24
```

## 2. Clone and run the CPU benchmark

```sh
git clone https://github.com/Ousmane001/N-Body-Particle-Simulator-solar-syst-me-.git nbody-gpu
cd nbody-gpu

scripts/benchmark.sh cpu-naive --body 1024 --steps 20
```

This builds the CPU baseline, runs the cluster scenario and saves
`results/cpu-naive.json`. Try the same setup with separate arrays, OpenMP or
the pairwise calculation. The pairwise version calculates each pair once.

```sh
scripts/benchmark.sh cpu-separate-arrays --body 1024 --steps 20
scripts/benchmark.sh cpu-openmp --body 1024 --steps 20 --threads 4
scripts/benchmark.sh cpu-pairwise --body 1024 --steps 20 --threads 4
```

CMake prints a warning if it builds the single-thread fallback for OpenMP.

For a manual build, the executables go into `build/`.

```sh
cmake -S Engine -B build
cmake --build build --parallel
```

## 3. Start the live interface

From the repository root, go into `front/` and start the app.

```sh
cd front
npm ci
npm run dev
```

The startup command builds the engine and starts the relay and frontend. You
can choose a solar system, a star cluster, a spiral galaxy or a galaxy
collision. The time shown is the number of simulation steps multiplied by the
length of each step. [Open the live interface](http://127.0.0.1:5173/)

### Optional frontend checks

These commands run from `front/` after `npm ci` and once `../build/nbody_cpu`
exists. The `npm test` command runs the live relay and
browser interaction checks. [Relay checks](front/scripts/test-live.mjs) · [Browser checks](front/scripts/test-ui.mjs)

```sh
npm run lint
npm run build
npm test
```

## 4. Run the CUDA benchmarks

CUDA benchmarks require a compatible NVIDIA GPU, driver and CUDA toolkit.
On Ubuntu, NVIDIA provides the driver instructions and the APT repository
setup for the installed OS version. [NVIDIA Linux setup guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)

Once the NVIDIA APT repository is configured, these commands install the
toolkit and check that the driver and compiler are available.

```sh
sudo apt update
sudo apt install cuda-toolkit
export PATH="/usr/local/cuda/bin:$PATH"
nvidia-smi
nvcc --version
```

From the repository root, start with these three. Keep the body count and
number of steps the same so you can compare the runs.

```sh
scripts/benchmark.sh gpu-naive --body 1024 --steps 20
scripts/benchmark.sh gpu-separate-arrays --body 1024 --steps 20
scripts/benchmark.sh gpu-coalesced-tiled --body 1024 --steps 20
```

The second and third runs use the same data layout, transfers and CPU
integration, so we can see what tiling changes. The engine guide lists all
ten GPU variants, including Barnes–Hut and warp shuffle. [Benchmark variants](Engine/README.md#6-benchmark-variants)

To see which files a sweep would create, try the preview command.

```sh
scripts/benchmark.sh gpu tiled-configurable --tiles --blocks --dry-run
```

## 5. Plot the results

From the repository root, this command plots the result from the CPU benchmark.

```sh
scripts/plot_benchmarks.py results/cpu-naive.json
```

After the CUDA runs, the same script can compare the results. The JSON
files must have the same body count and step count.

```sh
scripts/plot_benchmarks.py results/gpu-separate-arrays.json results/gpu-coalesced-tiled.json
```

The script saves one PNG per input in `results/plots/`. Each plot shows the
compute time and the time with transfers. The plots use the same y-axis scale,
and the exact timing interval depends on the variant. [What we time](Engine/README.md#results-and-timing)

### Plot runtime as the number of bodies grows

Keep the step count fixed and save each JSON before the next benchmark of
that algorithm replaces it.

```sh
mkdir -p results/scaling
for count in 1024 2048 4096; do
  for algo in gpu-pairwise gpu-pairwise-tiled; do
    scripts/benchmark.sh "$algo" --body "$count" --steps 50 &&
      cp "results/$algo.json" "results/scaling/$algo-n$count-s50.json"
  done
done
scripts/plot_benchmarks.py --x-axis nbodies results/scaling/*-s50.json
```

The script writes two PNGs in `results/plots/`, one for compute time and one
for compute time with transfers. Each image has one curve per algorithm.
Use `--x-axis steps` to vary the number of steps at a fixed body count.
Repeat runs with the same settings to plot their median at each point.

## Project layout

- `Engine/` contains the force calculations, integration and benchmark output. [Engine guide](Engine/README.md)
- `front/` contains the React interface and the relay that starts the CPU engine. [Frontend guide](front/README.md)
- `scripts/` contains the benchmark runner and the plot script.

The engine guide explains how we calculate gravity and move the bodies at each
step. [Gravity calculation](Engine/README.md#2-gravity-calculation)

## Attribution

The interface was adapted from Adi's Neural Gravity Lab under the MIT
license. [Original project](https://github.com/researchingadi/N-Body-Particle-Simulator)

Planet textures are by Solar System Scope / INOVE under CC BY 4.0.
[Texture credits](front/public/textures/ATTRIBUTION.md)
