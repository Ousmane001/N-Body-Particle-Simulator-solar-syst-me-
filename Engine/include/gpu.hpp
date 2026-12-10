// GPU force calculation for a single simulation state.
#pragma once

#include "state.hpp"

namespace nbody {

void gpu_direct_acceleration(
    const State& state,
    const Parameters& parameters,
    Acceleration& acceleration,
    int threads_per_block
);

inline constexpr unsigned int pairwise_default_tile_size = 16;
inline constexpr unsigned int configurable_default_tile_size = 16;
void gpu_direct_acceleration(const State& state, const Parameters& parameters,
                             Acceleration& acceleration, int threads_per_block, unsigned int tile_size);

} // namespace nbody
