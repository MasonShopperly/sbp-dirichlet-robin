#pragma once

#include "sbplab/sbp1d.hpp"
#include "sbplab/time_integrators.hpp"

#include <functional>
#include <vector>

namespace sbplab {

// Configuration for 1D diffusion with SBP–SAT on [0,1].
struct Diffusion1DConfig {
    double nu    = 0.1;  // diffusion coefficient
    int    degree = 1;   // SBP degree for D2 (1 or 2 once implemented)

    // SAT penalty parameters at left/right boundaries.
    // For now these are placeholders; the exact energy-stable choices
    // will follow from the energy analysis.
    double tauL  = 0.0;
    double tauR  = 0.0;
};

// Exact solution / manufactured solution data for diffusion.
struct Diffusion1DExact {
    // Initial condition u(x,0)
    std::function<double(double)> u0;

    // Exact solution u(x,t)
    std::function<double(double,double)> u_exact;

    // Dirichlet boundary data at x=0 and x=1
    std::function<double(double)> gL;
    std::function<double(double)> gR;
};

// Result container for a 1D diffusion run.
struct Diffusion1DRunResult {
    std::vector<double> x;       // grid points in [0,1]
    std::vector<double> u_final; // numerical solution at t_final

    double t_final = 0.0;

    // Error measures against u_exact (if provided).
    double error_H  = 0.0; // SBP H-norm error
    double error_L2 = 0.0; // standard h-weighted L2 error
};

// Build the SBP–SAT RHS for 1D diffusion on [0,1].
//
// For now this is declared but implemented as a stub in the .cpp, so
// calling it will throw std::runtime_error until the SBP–SAT D2 operator
// with boundaries is implemented.
RhsFunc1D make_diffusion1d_sbp_sat_rhs(const Diffusion1DConfig& cfg,
                                       const SbpOperator1D&     D2,
                                       const Diffusion1DExact&  prob);

// High-level driver: build grid, operator, RHS, integrate in time, and
// return the final state and error norms.
//
// This is also a stub for now and will throw if called, so that the
// interface is visible and documented without silently doing the wrong
// thing before the SBP–SAT details are in place.
Diffusion1DRunResult run_diffusion1d_sbp_sat(const Diffusion1DConfig& cfg,
                                             const Diffusion1DExact&  prob,
                                             int                      N,
                                             double                   t_final);

// Canonical smooth test: diffusion of a single Fourier mode
//   u(x,t) = exp(-lambda t) sin(2 pi x) on [0,1],
// with lambda = nu (2 pi)^2,
// and Dirichlet boundary data taken from the exact solution.
//
// This is safe to implement immediately and can be used both for
// periodic and non-periodic variants of the diffusion solver.
Diffusion1DExact make_diffusion1d_sine_exact(double nu);

} // namespace sbplab

