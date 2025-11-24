#include "sbplab/time_integrators.hpp"
#include <stdexcept>

namespace sbplab {

void rk4_evolve_1d(const RhsFunc1D& rhs,
                   State1D&         u,
                   double           t0,
                   double           t_final,
                   int              num_steps)
{
    if (num_steps <= 0) {
        throw std::runtime_error("rk4_evolve_1d: num_steps must be > 0");
    }
    if (u.empty()) {
        return; // nothing to do
    }

    const std::size_t N = u.size();
    State1D k1(N), k2(N), k3(N), k4(N), u_tmp(N);

    const double dt = (t_final - t0) / static_cast<double>(num_steps);
    double t = t0;

    for (int step = 0; step < num_steps; ++step) {
        // k1 = f(u, t)
        rhs(u, t, k1);

        // k2 = f(u + 0.5*dt*k1, t + 0.5*dt)
        for (std::size_t i = 0; i < N; ++i) {
            u_tmp[i] = u[i] + 0.5 * dt * k1[i];
        }
        rhs(u_tmp, t + 0.5 * dt, k2);

        // k3 = f(u + 0.5*dt*k2, t + 0.5*dt)
        for (std::size_t i = 0; i < N; ++i) {
            u_tmp[i] = u[i] + 0.5 * dt * k2[i];
        }
        rhs(u_tmp, t + 0.5 * dt, k3);

        // k4 = f(u + dt*k3, t + dt)
        for (std::size_t i = 0; i < N; ++i) {
            u_tmp[i] = u[i] + dt * k3[i];
        }
        rhs(u_tmp, t + dt, k4);

        // Update u
        const double dt_over_6 = dt / 6.0;
        for (std::size_t i = 0; i < N; ++i) {
            u[i] += dt_over_6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }

        t += dt;
    }
}

} // namespace sbplab
