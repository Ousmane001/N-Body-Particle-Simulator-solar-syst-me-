// Same force loop as separate_arrays.cpp, with one OpenMP iteration per target.
#include "cpu.hpp"
#include "separate_arrays.hpp"
#include <stdexcept>

namespace nbody {

void openmp_acceleration(const State& state, const Parameters& physics,
                         Acceleration& result, [[maybe_unused]] std::size_t threads) {
    cpu::prepare_acceleration(state, physics, result);
    const auto count = static_cast<std::ptrdiff_t>(state.size());
    // An exception cannot leave an OpenMP region.
    int invalid = 0;
    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(threads)) reduction(|:invalid)
    for (std::ptrdiff_t i = 0; i < count; ++i)
        invalid |= cpu::accumulate_target(state, physics, static_cast<std::size_t>(i), result);

    if (invalid)
        throw std::domain_error("Invalid pair distance; use positive softening for coincident bodies.");
}

} // namespace nbody
