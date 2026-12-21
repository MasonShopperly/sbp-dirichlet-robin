// CLASSIFICATION: DIAGNOSTIC. Not registered with CTest, deliberately.
//
// This program measures the grid convergence of the SBP-SAT Dirichlet diffusion
// prototype beside the default scheme. The prototype does not converge, so there is
// no honest pass criterion and it is not a test (the default's order is asserted by
// tests/test_diffusion1d_sbp_sat_dirichlet.cpp). It was previously registered as test_diffusion1d_sbp_sat_conv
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
// The cause, tested in tests/study_dirichlet_diffusion.py (each semi-discrete system advanced
// exactly in time, so no time error enters a rate):
//
//   The prototype's D2 = -H^{-1} D1^T H D1 omits the boundary term H^{-1} E D1 of an SBP second
//   derivative (row 0 has a first moment of 2/h instead of 0; tests/test_sbp1d_d2_boundary_stub.cpp
//   asserts that defect). Without it the discrete energy has no boundary flux, which is the
//   natural condition of a Neumann problem, and the penalty tau (u_0 - g) turns that into the
//   Robin condition nu u_x(0) = tau u(0). The scheme converges to the Robin problem: 0.149 is
//   that problem's distance from the Dirichlet one, and the error against the Robin solution
//   falls at order 2.00.
//
//   Scaling the penalty, tau = nu/h, makes the Robin coefficient 1/h, so the Dirichlet error
//   falls only like h (order 1.08 here, 1.02 on finer grids). It is not a fix.
//
//   Restoring the term gives order 2: with the symmetric SAT and tau = 2.4/h (the default,
//   Diffusion1DConfig::Sat::Symmetric, asserted in tests/test_diffusion1d_sbp_sat_dirichlet.cpp),
//   and also with the prototype's own penalty-only SAT at tau = nu. A narrow stencil is not
//   needed at p = 1.
//
// This program prints the three cases side by side; it always exits 0.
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

    std::cout << "diag_diffusion1d_sbp_sat_conv: Dirichlet diffusion, three boundary treatments\n";
    std::cout << "PDE: u_t = nu u_xx on [0,1], homogeneous Dirichlet BCs\n";
    std::cout << "Exact: u(x,t) = exp(-nu (2 pi)^2 t) sin(2 pi x)\n\n";

    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);

    // The prototype at two penalty scalings, then the default with the boundary term restored. sigma is the
    // penalty made dimensionless: the SAT at x = 0 is -(nu sigma / h) H^{-1} e_0 (u_0 - g), so the prototype's
    // tau is nu sigma / h.
    struct Scaling { const char* label; bool scale_with_h; Diffusion1DConfig::Sat sat; };
    const Scaling scalings[] = {
        {"prototype, no boundary term, sigma = h (tau = nu)", false, Diffusion1DConfig::Sat::Prototype},
        {"prototype, no boundary term, sigma = 1 (tau = nu / h)", true, Diffusion1DConfig::Sat::Prototype},
        {"default: boundary term and symmetric SAT, sigma = 2.4", false, Diffusion1DConfig::Sat::Symmetric},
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
            cfg.sat    = s.sat;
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
