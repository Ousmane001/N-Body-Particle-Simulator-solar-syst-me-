#!/usr/bin/env bash
# Scalability sweep: run one or more variants over a range of N values and
# print a CSV suitable for plotting (throughput vs. N).
#
# Usage:
#   scripts/scalability.sh [--variants LIST] [--counts LIST] [--steps N]
#                          [--threads T] [--block-size B]
#
# Examples:
#   # Compare sequential vs OpenMP (8 threads) vs GPU naive:
#   scripts/scalability.sh \
#       --variants "cpu-coalesced-access,cpu-openmp,gpu-naive" \
#       --counts "256,512,1024,2048,4096,8192" \
#       --steps 50 --threads 8
#
#   # Quick GPU-only sweep:
#   scripts/scalability.sh --variants "gpu-naive,gpu-optim" \
#       --counts "1024,2048,4096,8192,16384" --steps 20
#
# Output columns:
#   variant, nbodies, steps, compute_seconds, interactions_per_second
#
# interactions_per_second = N^2 * steps / compute_seconds
# (For O(N^2) algorithms; BH would use N*log2(N)*steps instead.)
set -euo pipefail

# ---------- defaults --------------------------------------------------------
VARIANTS="cpu-coalesced-access,cpu-openmp,gpu-naive,gpu-optim"
COUNTS="256,512,1024,2048,4096,8192"
STEPS=50
THREADS=1
BLOCK_SIZE=256
EXTRA_ARGS=()

# ---------- argument parsing ------------------------------------------------
while (($# > 0)); do
    case "$1" in
        --variants)   VARIANTS="$2";    shift 2 ;;
        --counts)     COUNTS="$2";      shift 2 ;;
        --steps)      STEPS="$2";       shift 2 ;;
        --threads)    THREADS="$2";     shift 2 ;;
        --block-size) BLOCK_SIZE="$2";  shift 2 ;;
        --help|-h)
            sed -n '2,/^set -/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bench="$project_dir/scripts/benchmark.sh"

IFS=',' read -ra variant_list <<< "$VARIANTS"
IFS=',' read -ra count_list   <<< "$COUNTS"

# Print CSV header.
printf 'variant,nbodies,steps,compute_seconds,interactions_per_second\n'

for variant in "${variant_list[@]}"; do
    for N in "${count_list[@]}"; do
        # Build extra args per variant type.
        run_args=(--count "$N" --steps "$STEPS" --json)

        case "$variant" in
            cpu-openmp|cpu-pairwise)
                run_args+=(--threads "$THREADS") ;;
            gpu-*)
                run_args+=(--block-size "$BLOCK_SIZE") ;;
        esac

        run_args+=("${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}")

        # Run via benchmark.sh; capture JSON output (stdout); build log to stderr.
        json=$("$bench" "$variant" "${run_args[@]}" 2>/dev/null) || {
            printf '%s,%s,%s,ERROR,ERROR\n' "$variant" "$N" "$STEPS"
            continue
        }

        # Parse JSON fields with basic shell text processing.
        compute=$(printf '%s' "$json" | grep '"compute_seconds"' \
                  | sed 's/.*: *\([0-9eE.+-]*\).*/\1/')
        nbodies=$(printf '%s' "$json" | grep '"nbodies"' \
                  | sed 's/.*: *\([0-9]*\).*/\1/')
        steps_out=$(printf '%s' "$json" | grep '"steps"' \
                    | sed 's/.*: *\([0-9]*\).*/\1/')

        if [[ -z "$compute" || "$compute" == "null" || $(echo "$compute <= 0" | bc -l) -eq 1 ]]; then
            printf '%s,%s,%s,%s,N/A\n' "$variant" "$nbodies" "$steps_out" "$compute"
        else
            # interactions = N^2 * steps (valid for O(N^2) algorithms)
            iops=$(echo "scale=2; $nbodies * $nbodies * $steps_out / $compute" | bc -l)
            printf '%s,%s,%s,%s,%s\n' "$variant" "$nbodies" "$steps_out" "$compute" "$iops"
        fi
    done
done
