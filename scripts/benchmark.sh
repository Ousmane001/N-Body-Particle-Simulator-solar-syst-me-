#!/usr/bin/env bash
# Benchmark runner for the CPU and GPU variants.
set -euo pipefail

usage() {
    cat <<'EOF'

Usage: scripts/benchmark.sh <cpu|gpu> <algorithm> [--tiles] [--blocks] [--threads N] [--dry-run]
       scripts/benchmark.sh <variant> [engine options]

CPU algorithms: naive, separate-arrays, pairwise, openmp
GPU algorithms: naive, separate-arrays, coalesced-tiled, tiled-configurable, tiled-resident,
                block-reduction, pairwise, pairwise-tiled, warp-shuffle, barnes-hut

The first form runs 1k, 10k, 50k and 100k bodies for 10 and 50 steps.
It checks energy every 1 and 5 steps, respectively.
  --tiles       Try tile sizes 8, 16 and 32 (GPU tiled-configurable, tiled-resident,
                block-reduction and pairwise-tiled).
  --blocks      Try 256, 512 and 1024 threads per block. 2048 exceeds the CUDA limit.
  --threads N   Set CPU threads for pairwise and openmp (default: 1).
  --dry-run     List the result files without building or running the engine.

Sweeps save one JSON file per setting in results/.

For a single run, use for example:
  scripts/benchmark.sh cpu-naive --body 1000 --steps 20

Single runs replace results/<variant>.json and also accept --dt, --energy-every,
--max-energy-drift, --block-size, --tile-size and --threads where supported.

EOF
}

if (($# == 0)); then
    usage >&2
    exit 1
fi
for argument in "$@"; do
    if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
        usage
        exit 0
    fi
done

variant=$1
shift
sweep=false
if [[ "$variant" == cpu || "$variant" == gpu ]]; then
    [[ $# -gt 0 ]] || { usage >&2; exit 1; }
    sweep=true
    variant="$variant-$1"
    shift
fi
case "$variant" in
    cpu-naive-aos|gpu-naive-aos) variant="${variant%-aos}" ;;
    cpu-coalesced-access|cpu-optim|cpu-direct-separate-arrays) variant=cpu-separate-arrays ;;
    gpu-coalesced-access|gpu-direct-tiled) variant=gpu-coalesced-tiled ;;
    gpu-optim|gpu-direct-tiled-resident) variant=gpu-tiled-resident ;;
    gpu-advanced-optim|gpu-advanced_optim|gpu-direct-block-reduction) variant=gpu-block-reduction ;;
esac
case "$variant" in
    cpu-separate-arrays) target=nbody_cpu ;;
    cpu-naive|cpu-pairwise|cpu-openmp|gpu-naive|gpu-separate-arrays|gpu-coalesced-tiled|    gpu-tiled-configurable|gpu-tiled-resident|gpu-block-reduction|gpu-pairwise|    gpu-pairwise-tiled|gpu-warp-shuffle|gpu-barnes-hut)
        target="nbody_${variant//-/_}"
        ;;
    *)
        printf 'Unknown benchmark variant: %s\n' "$variant" >&2
        exit 1
        ;;
esac

blocks=(none)
tiles=(none)
threaded=false
threads=1
dry_run=false
case "$variant" in
    gpu-*) blocks=(256) ;;
    cpu-pairwise|cpu-openmp) threaded=true ;;
esac
case "$variant" in
    gpu-tiled-resident) tiles=(256) ;;
    gpu-tiled-configurable|gpu-block-reduction|gpu-pairwise-tiled) tiles=(16) ;;
esac

if "$sweep"; then
    while (($#)); do
        case "$1" in
            --tiles)
                [[ "${tiles[0]}" != none ]] || { echo "This algorithm has no tile size option." >&2; exit 1; }
                tiles=(8 16 32) ;;
            --blocks)
                [[ "$variant" == gpu-* ]] || { echo "--blocks needs a GPU algorithm." >&2; exit 1; }
                echo "Skipping block size 2048. CUDA allows up to 1024 threads per block." >&2
                blocks=(256 512 1024) ;;
            --threads)
                if ! "$threaded" || [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
                    echo "--threads needs CPU pairwise or openmp and a positive thread count." >&2
                    exit 1
                fi
                threads=$2
                shift ;;
            --dry-run) dry_run=true ;;
            *) printf 'Unknown sweep option: %s\n' "$1" >&2; exit 1 ;;
        esac
        shift
    done
else
    for argument in "$@"; do
        case "$argument" in
            --scenario|--scenario=*|--galaxies|--galaxies=*)
                echo "Benchmarks use the cluster scenario." >&2
                exit 1 ;;
        esac
    done
fi

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir="$project_dir/build"
results_dir="$project_dir/results"

if ! "$dry_run"; then
    cmake -S "$project_dir/Engine" -B "$build_dir" >&2
    cmake --build "$build_dir" --config Release --target "$target" --parallel >&2
    mkdir -p -- "$results_dir"
fi

run_benchmark() (
    local name=$1 status=0 temporary_file
    shift
    if "$dry_run"; then
        printf 'results/%s.json\n' "$name"
        return
    fi

    # Keep the old result if the engine fails before writing a report.
    temporary_file=$(mktemp "$results_dir/.$name-XXXXXX") || return
    trap 'rm -f -- "$temporary_file"' EXIT
    "$build_dir/$target" --scenario cluster "$@" --json > "$temporary_file" || status=$?
    # Exit 2 still has a report, but the energy drift is over the limit.
    ((status == 0 || status == 2)) || return "$status"
    mv -- "$temporary_file" "$results_dir/$name.json" || return
    if ! "$sweep"; then cat -- "$results_dir/$name.json" || return; fi
    printf 'Results saved in results/%s.json\n' "$name"
    return "$status"
)

if ! "$sweep"; then
    run_benchmark "$variant" --steps 20 "$@"
    exit
fi

exit_status=0
for bodies in 1000 10000 50000 100000; do
    for steps in 10 50; do
        energy_every=$((steps / 10))
        for tile in "${tiles[@]}"; do
            for block in "${blocks[@]}"; do
                name="$variant-n$bodies-s$steps-e$energy_every"
                args=(--body "$bodies" --steps "$steps" --energy-every "$energy_every")
                if [[ "$tile" != none ]]; then args+=(--tile-size "$tile"); name+="-tile$tile"; fi
                if [[ "$block" != none ]]; then args+=(--block-size "$block"); name+="-block$block"; fi
                if "$threaded"; then args+=(--threads "$threads"); name+="-threads$threads"; fi
                run_benchmark "$name" "${args[@]}" || {
                    status=$?
                    printf 'Run failed (%s): %s\n' "$status" "$name" >&2
                    ((status < 128)) || exit "$status"
                    exit_status=1
                }
            done
        done
    done
done
exit "$exit_status"
