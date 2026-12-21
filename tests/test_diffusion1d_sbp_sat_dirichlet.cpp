// CLASSIFICATION: correctness test (grid convergence and energy), p = 1.
//
// A pass means: the default Dirichlet SBP-SAT diffusion scheme (boundary term E D1 restored,
// symmetric SAT with tau = 2.4/h) converges at second order on u_t = nu u_xx, u = 0 at both
// ends, u(x, 0) = sin 2 pi x, and its discrete energy does not grow.
//
// Reference: tests/study_dirichlet_diffusion.py, cell C2, advances the same semi-discrete
// system exactly in time (expm). Its recorded output gives
// ||e||_H = 4.3413e-05 at N = 129 and order 2.00. Here RK4 with dt = 0.4 h^2/nu adds a time
// error of order dt^4, far below that, so the two must agree to a few parts in a thousand.
//
#include "sbplab/diffusion1d_sbp_sat.hpp"
#include "check.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace sbplab;

int main()
{
    const double nu = 0.1, t_final = 1.0;
    std::cout << "test_diffusion1d_sbp_sat_dirichlet: symmetric SAT with the boundary term, p = 1\n";

    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);
    Diffusion1DConfig cfg;
    cfg.nu = nu;
    cfg.degree = 1;  // cfg.sat defaults to Symmetric

    double prev = 0.0, order = 0.0, err129 = 0.0;
    for (int N : {17, 33, 65, 129}) {
        const double err = run_diffusion1d_sbp_sat(cfg, exact, N, t_final).error_H;
        std::cout << "  N = " << std::setw(4) << N << "  ||e||_H = " << std::scientific
                  << std::setprecision(4) << err;
        if (prev > 0.0) {
            order = std::log2(prev / err);
            std::cout << "  order = " << std::fixed << std::setprecision(3) << order;
        }
        std::cout << "\n";
        prev = err;
        err129 = err;
    }

    // Energy: E(t) = (1/2) u^T H u at t = 0.25, 0.5, 0.75, 1 must not increase.
    const int N = 65;
    bool monotone = true;
    double Eprev = 1e300;
    for (double tf : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        Diffusion1DRunResult r = run_diffusion1d_sbp_sat(cfg, exact, N, tf);
        const double h = 1.0 / (N - 1);
        double E = 0.0;
        for (int i = 0; i < N; ++i) {
            const double w = (i == 0 || i == N - 1) ? h / 2 : h;
            E += 0.5 * w * r.u_final[i] * r.u_final[i];
        }
        if (E > Eprev * (1.0 + 1e-12)) monotone = false;
        Eprev = E;
    }

    std::cout << "\n  Checks:\n";
    sbplab_test::check_ge(order, 1.95, "observed order, N = 65 to 129, is at least 1.95",
                          "second-order operator, boundary term and 1/h symmetric SAT");
    sbplab_test::check_near(err129, 4.3413e-05, 4.3413e-05 * 5e-3,
                            "||e||_H at N = 129 matches the exact-in-time study (C2)",
                            "RK4 time error is O(dt^4) with dt = 0.4 h^2/nu");
    sbplab_test::check(monotone, "discrete energy is non-increasing, N = 65",
                       "dE/dt <= 0 for tau >= 2/h with the symmetric SAT");
    return sbplab_test::report("test_diffusion1d_sbp_sat_dirichlet");
}
