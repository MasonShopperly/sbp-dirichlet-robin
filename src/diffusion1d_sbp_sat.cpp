#include "sbplab/diffusion1d_sbp_sat.hpp"

#include <cmath>
#include <stdexcept>

namespace sbplab {

namespace {
inline double pi()
{
    return 3.14159265358979323846;
}
} // namespace

Diffusion1DExact make_diffusion1d_sine_exact(double nu)
{
    Diffusion1DExact prob;

    const double k  = 2.0 * pi();
    const double lam = nu * k * k; // lambda = nu (2 pi)^2

    // u(x,0) = sin(2 pi x)
    prob.u0 = [k](double x) {
        return std::sin(k * x);
    };

    // u(x,t) = exp(-lambda t) sin(2 pi x)
    prob.u_exact = [k, lam](double x, double t) {
        return std::exp(-lam * t) * std::sin(k * x);
    };

    // Dirichlet boundary data from the exact solution:
    // g_L(t) = u(0,t) = 0
    // g_R(t) = u(1,t) = 0  (since sin(2 pi * 1) = 0)
    prob.gL = [](double /*t*/) {
        return 0.0;
    };
    prob.gR = [](double /*t*/) {
        return 0.0;
    };

    return prob;
}

RhsFunc1D make_diffusion1d_sbp_sat_rhs(const Diffusion1DConfig& cfg,
                                       const SbpOperator1D&     D2,
                                       const Diffusion1DExact&  /*prob*/)
{
    (void)cfg;
    (void)D2;

    // Placeholder until SBP–SAT diffusion on [0,1] is fully designed
    // and implemented. We fail loudly instead of silently doing the
    // wrong thing.
    throw std::runtime_error(
        "make_diffusion1d_sbp_sat_rhs: not yet implemented.");
}

Diffusion1DRunResult run_diffusion1d_sbp_sat(const Diffusion1DConfig& cfg,
                                             const Diffusion1DExact&  prob,
                                             int                      N,
                                             double                   t_final)
{
    (void)cfg;
    (void)prob;
    (void)N;
    (void)t_final;

    // Same story: we expose the interface, but the actual SBP–SAT
    // diffusion solver will be implemented in a later step once the
    // boundary-compatible D2 and energy analysis are in place.
    throw std::runtime_error(
        "run_diffusion1d_sbp_sat: not yet implemented.");
}

} // namespace sbplab

