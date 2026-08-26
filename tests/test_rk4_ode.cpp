// CLASSIFICATION: correctness test.
//
// A pass means: rk4_evolve_1d is a genuine 4th-order method. It is verified
// against a problem with a closed-form solution and no spatial discretisation
// at all, u_t = lambda u with u(t) = exp(lambda t), so the only error present
// is the time-integration error and the observed rate is unambiguous.
//
// This matters because every PDE convergence result in SBPLab uses this
// integrator: if it were secretly RK3 or a broken RK4, the spatial rates would
// be contaminated and no other test in the suite would say so.
//
#include "sbplab/time_integrators.hpp"
#include "check.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>

using namespace sbplab;

int main()
{
    const double lambda  = -1.0;
    const double u0      =  1.0;
    const double t0      =  0.0;
    const double t_final =  1.0;

    const int steps_list[] = {10, 20, 40, 80, 160};
    const int n_cases = static_cast<int>(sizeof(steps_list) / sizeof(steps_list[0]));

    std::cout << "test_rk4_ode: u_t = lambda u, lambda = " << lambda
              << ", exact u(t) = exp(lambda t), t_final = " << t_final << "\n";

    double prev_err = 0.0;
    double order    = 0.0;

    for (int k = 0; k < n_cases; ++k) {
        const int    num_steps = steps_list[k];
        const double dt = (t_final - t0) / static_cast<double>(num_steps);

        State1D u(1);
        u[0] = u0;

        RhsFunc1D rhs = [lambda](const State1D& u_in, double, State1D& dudt) {
            dudt.resize(1);
            dudt[0] = lambda * u_in[0];
        };

        rk4_evolve_1d(rhs, u, t0, t_final, num_steps);

        const double err = std::abs(u[0] - std::exp(lambda * t_final));

        std::cout << "steps = " << std::setw(4) << num_steps
                  << ", dt = " << std::scientific << std::setprecision(3) << dt
                  << ", abs error = " << std::setprecision(8) << err;
        if (k > 0) {
            order = std::log(prev_err / err) / std::log(2.0);
            std::cout << ", observed order = " << std::fixed << std::setprecision(3) << order;
        }
        std::cout << "\n";
        prev_err = err;
    }

    std::cout << "\nChecks:\n";

    // Classical RK4 is 4th-order accurate. The observed rate approaches 4 from
    // above (4.060, 4.030, 4.015, 4.007) as the higher-order terms decay, so a
    // window of [3.8, 4.2] admits the pre-asymptotic drift while excluding both
    // RK3 (3) and any accidental 5th-order behaviour that would signal a wrong
    // reference solution.
    sbplab_test::check_ge(order, 3.8, "RK4 convergence order (lower bound)",
                          "classical 4-stage RK is 4th-order accurate");
    sbplab_test::check_le(order, 4.2, "RK4 convergence order (upper bound)",
                          "a rate above 4 would mean the exact solution or the error norm "
                          "is wrong, not that the integrator is better than RK4");

    // Absolute accuracy at the finest step, as an independent scale check:
    // the leading RK4 error for this problem is dt^4 |lambda|^5 / 120 per unit
    // time, i.e. ~ (1/160)^4 / 120 = 1.3e-11 at 160 steps. Allow 10x.
    sbplab_test::check_le(prev_err, 1.3e-10, "absolute error at 160 steps",
                          "leading RK4 term dt^4 |lambda|^5 / 120 = 1.3e-11, with a 10x margin");

    return sbplab_test::report("test_rk4_ode");
}
