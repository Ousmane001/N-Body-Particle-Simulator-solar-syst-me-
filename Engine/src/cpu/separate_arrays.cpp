// Sequential force calculation with one array per quantity.
#include "cpu.hpp"
#include "separate_arrays.hpp"
#include <stdexcept>

namespace nbody {

void direct_acceleration(const State& state, const Parameters& physics, Acceleration& result) {
    cpu::prepare_acceleration(state, physics, result);
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (cpu::accumulate_target(state, physics, i, result))
            throw std::domain_error("Invalid pair distance; use positive softening for coincident bodies.");
        if (!std::isfinite(result.x[i]) || !std::isfinite(result.y[i]) || !std::isfinite(result.z[i]))
            throw std::overflow_error("Acceleration overflow.");
    }
}

} // namespace nbody
