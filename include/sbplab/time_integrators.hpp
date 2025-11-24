#pragma once

#include <vector>
#include <functional>

namespace sbplab {

// Simple 1D state type for diffusion and similar problems
using State1D   = std::vector<double>;
using RhsFunc1D = std::function<void(const State1D&, double, State1D&)>;

// Advance u(t) from t0 to t_final using classic RK4 with num_steps steps.
//
// - rhs(u, t, dudt) should compute dudt = f(u,t)
// - u is updated in-place
// - dt = (t_final - t0) / num_steps
//
// This is designed to be generic enough for 1D diffusion, TGV-like toy
// problems, etc., while staying simple and readable.
void rk4_evolve_1d(const RhsFunc1D& rhs,
                   State1D&         u,
                   double           t0,
                   double           t_final,
                   int              num_steps);

} // namespace sbplab
