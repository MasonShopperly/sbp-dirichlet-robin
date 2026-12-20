// CLASSIFICATION: DIAGNOSTIC. Not registered with CTest, deliberately.
//
// This program measures the grid convergence of the SBP-SAT Dirichlet diffusion
// prototype. It does not converge, so there is no honest pass criterion and it
// is not a test. It was previously registered as test_diffusion1d_sbp_sat_conv
// and reported "Passed" while printing an observed convergence order of 0.001.
//
// Renaming it is the point: a green suite that passes broken physics is worse
// than no suite. The behaviour it measures is real and worth keeping visible, so
// the program is still built and still runnable:
//
//     ./diag_diffusion1d_sbp_sat_conv
//
// WHAT IT SHOWS, and why (measured, not asserted):
//
//   tau = nu (as configured):   observed order 0.017, 0.004, 0.001
//                               ||e||_H stays at 0.149 from N = 17 to N = 129,
//                               while the exact solution's own amplitude at
//                               t = 1 is only 0.019. The error is 8x the signal
//                               and does not shrink.
//
// Two independent defects produce this, both traceable to the prototype being a
// documented-incomplete baseline rather than a finished scheme:
//
//   1. The SAT penalty does not scale with h. For a Dirichlet SBP-SAT diffusion
//      scheme the penalty must grow as the grid refines; a fixed tau = nu
//      enforces u(0) = u(1) = 0 ever more weakly as h -> 0. The surviving
//      solution is a Neumann-like mode with u(0) = 0.96 max|u|, i.e. the
//      boundary condition is effectively not imposed. Re-running this sweep with
//      tau = nu/h does converge, at order 1.08 to 1.25.
//
//   2. The operator itself is inconsistent at the closure rows. D2 =
//      -H^{-1} D1^T H D1 omits the boundary term B S, leaving row 0 with a
//      first moment of 2/h instead of 0; see the header of
//      tests/test_sbp1d_d2_boundary_stub.cpp, which asserts that defect
//      quantitatively. This is what caps the tau = nu/h result at first order
//      instead of the second order a correct p = 1 scheme would give.
//
// Both readings were tested. The missing boundary
// term is the whole cause: the scheme converges to the Robin problem nu u_x(0) = tau u(0),
// and 0.149 is that problem's distance from the Dirichlet one. Restoring the term with a
// 1/h symmetric SAT gives order 2 on this wide operator; a narrow stencil is not needed.
// That scheme is now the default (Diffusion1DConfig::Sat::Symmetric), asserted in
// tests/test_diffusion1d_sbp_sat_dirichlet.cpp. This program pins Sat::Prototype.
//
#include "sbplab/diffusion1d_sbp_sat.hpp"
#include "sbplab/sbp1d.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace sbplab;

int main()
{
    const double nu      = 0.1;
    const double t_final = 1.0;
    const int    degree  = 1;

    std::cout << "diag_diffusion1d_sbp_sat_conv: DIAGNOSTIC, not a test\n";
    std::cout << "PDE: u_t = nu u_xx on [0,1], homogeneous Dirichlet BCs\n";
    std::cout << "Exact: u(x,t) = exp(-nu (2 pi)^2 t) sin(2 pi x)\n\n";

    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);

    // Two penalty scalings, to show that the first defect is the tau scaling.
    struct Scaling { const char* label; bool scale_with_h; };
    const Scaling scalings[] = {
        {"tau_L = tau_R = nu     (as configured in the prototype)", false},
        {"tau_L = tau_R = nu / h (penalty scaled with the grid)",   true},
    };

    for (const auto& s : scalings) {
        std::cout << "------------------------------------------------------------\n";
        std::cout << s.label << "\n";

        double prev_h = 0.0, prev_err = 0.0;

        for (int N : {17, 33, 65, 129}) {
            const double h   = 1.0 / static_cast<double>(N - 1);
            const double tau = s.scale_with_h ? nu / h : nu;

            Sbp1DConfig sbp_cfg;
            sbp_cfg.kind      = DerivativeKind::Second;
            sbp_cfg.family    = OperatorFamily::DiagonalFDClassical;
            sbp_cfg.degree    = degree;
            sbp_cfg.d2_domain = SbpD2Domain::Dirichlet01;
            SbpOperator1D D2 = makeSbp1D(sbp_cfg, N, h);

            Diffusion1DConfig cfg;
            cfg.nu     = nu;
            cfg.sat    = Diffusion1DConfig::Sat::Prototype;
            cfg.degree = degree;
            cfg.tauL   = tau;
            cfg.tauR   = tau;

            Diffusion1DRunResult run = run_diffusion1d_sbp_sat(cfg, exact, N, t_final);

            double err2 = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = run.u_final[i] - exact.u_exact(i * h, t_final);
                err2 += D2.H[i] * e * e;
            }
            const double err = std::sqrt(err2);

            std::cout << "  N = " << std::setw(4) << N
                      << ", h = " << std::scientific << std::setprecision(3) << h
                      << ", tau = " << std::setprecision(3) << tau
                      << ", ||e||_H = " << std::setprecision(6) << err;
            if (prev_err > 0.0) {
                std::cout << ", observed order = " << std::fixed << std::setprecision(3)
                          << std::log(prev_err / err) / std::log(prev_h / h);
            }
            std::cout << "\n";

            prev_h   = h;
            prev_err = err;
        }
        std::cout << "\n";
    }

    std::cout << "For scale: the exact solution amplitude at t = 1 is exp(-nu (2 pi)^2) = "
              << std::scientific << std::setprecision(6)
              << std::exp(-nu * std::pow(2.0 * 3.14159265358979323846, 2)) << "\n";
    std::cout << "\nThis program always exits 0. It reports; it does not verify.\n";

    return 0;
}
