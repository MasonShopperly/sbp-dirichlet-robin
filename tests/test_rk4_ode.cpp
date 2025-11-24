#include "sbplab/time_integrators.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>

using namespace sbplab;

// Simple scalar ODE u_t = lambda * u, exact solution u(t) = exp(lambda * t)
//
// We embed it in a 1D state of length 1 to reuse State1D / RhsFunc1D.

double exact_solution(double lambda, double t)
{
    return std::exp(lambda * t);
}

int main()
{
    const double lambda   = -1.0;   // decay
    const double u0       = 1.0;    // initial condition
    const double t0       = 0.0;
    const double t_final  = 1.0;    // integrate from 0 to 1

    // Time-step counts to test (refinement)
    int steps_list[] = {10, 20, 40, 80, 160};
    const int n_cases = static_cast<int>(sizeof(steps_list) / sizeof(steps_list[0]));

    std::cout << "test_rk4_ode: u_t = lambda * u with lambda = " << lambda << std::endl;
    std::cout << "Exact solution u(t) = exp(lambda * t), t_final = " << t_final << std::endl;

    double prev_err = 0.0;

    for (int k = 0; k < n_cases; ++k) {
        int num_steps = steps_list[k];
        double dt = (t_final - t0) / static_cast<double>(num_steps);

        State1D u(1);
        u[0] = u0;

        RhsFunc1D rhs = [lambda](const State1D& u_in, double /*t*/, State1D& dudt) {
            dudt.resize(1);
            dudt[0] = lambda * u_in[0];
        };

        rk4_evolve_1d(rhs, u, t0, t_final, num_steps);

        double u_exact = exact_solution(lambda, t_final);
        double err = std::abs(u[0] - u_exact);

        std::cout << "steps = " << std::setw(4) << num_steps
                  << ", dt = " << std::setw(10) << dt
                  << ", abs error = " << std::setprecision(8) << std::scientific << err;

        if (k > 0) {
            double p_obs = std::log(prev_err / err) / std::log(2.0);
            std::cout << ", observed p = " << std::setprecision(3) << p_obs;
        }

        std::cout << std::endl;

        prev_err = err;
    }

    return 0;
}
