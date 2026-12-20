// CLASSIFICATION: correctness test (energy estimate), with a reported
// diagnostic that deliberately is NOT asserted.
//
// A pass means: the discrete energy of the SBP-SAT Dirichlet diffusion
// prototype is non-increasing, which is the one thing this prototype is
// actually proved to do.
//
// The estimate. With  u_t = nu D2 u + H^{-1} tau_L e_0 (g_L - u_0)
//                                   + H^{-1} tau_R e_{N-1} (g_R - u_{N-1}),
// homogeneous data g_L = g_R = 0, and H D2 = -D1^T H D1 (verified in
// tests/test_sbp1d_d2_boundary_stub.cpp),
//
//   dE/dt = nu u^T H D2 u - tau_L u_0^2 - tau_R u_{N-1}^2
//         = -nu ||D1 u||_H^2 - tau_L u_0^2 - tau_R u_{N-1}^2  <=  0
//
// for any tau_L, tau_R >= 0. So E_H(t) must decrease monotonically, and it does.
//
// What is NOT asserted, and why. The test also reports the decay rate recovered
// from the energy history, lambda_num = -(1/2t) log(E(t)/E(0)), against the
// physical rate lambda = nu (2 pi)^2. They do not agree: lambda_num/lambda is
// about 0.29 with no SAT and 0.38 with tau = nu. The scheme is dissipative but
// dissipates at the wrong rate, because the SAT penalty tau = nu is O(1) in h
// and therefore enforces the Dirichlet condition ever more weakly as the grid is
// refined; the solution that survives is a Neumann-like mode that does not
// satisfy u(0) = u(1) = 0 at all. Asserting lambda_num ~ lambda would require
// inventing a tolerance of 3x to make it pass, which would make the pass
// meaningless. It is printed and left visible instead. See the "Current
// limitations" section of README.md and diag_diffusion1d_sbp_sat_conv.cpp.
//
#include "sbplab/diffusion1d_sbp_sat.hpp"
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace sbplab;

static double pi() { return 3.14159265358979323846; }

static double energy_H(const std::vector<double>& u, const SbpOperator1D& D2)
{
    double E = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        E += D2.H[i] * u[i] * u[i];
    }
    return 0.5 * E;
}

int main()
{
    const double nu      = 0.1;
    const double t_final = 1.0;
    const int    degree  = 1;
    const int    N       = 129;
    const double h       = 1.0 / static_cast<double>(N - 1);
    const double lambda_exact = nu * std::pow(2.0 * pi(), 2);

    std::cout << "test_diffusion1d_sbp_sat_energy: SBP-SAT 1D diffusion energy estimate\n";
    std::cout << "PDE: u_t = nu u_xx on [0,1], homogeneous Dirichlet BCs, nu = " << nu
              << ", N = " << N << "\n";

    Sbp1DConfig sbp_cfg;
    sbp_cfg.kind      = DerivativeKind::Second;
    sbp_cfg.family    = OperatorFamily::DiagonalFDClassical;
    sbp_cfg.degree    = degree;
    sbp_cfg.d2_domain = SbpD2Domain::Dirichlet01;
    SbpOperator1D D2 = makeSbp1D(sbp_cfg, N, h);

    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);

    std::vector<double> u0(N);
    for (int i = 0; i < N; ++i) u0[i] = exact.u0(i * h);
    const double E0 = energy_H(u0, D2);

    // Rayleigh quotient of D2 on the initial mode: sets the decay rate that the
    // spatial operator alone would produce. Convergence of this quantity is
    // asserted separately in tests/test_sbp1d_d2_mode.cpp.
    {
        std::vector<double> D2u0(N);
        D2.apply(u0, D2u0);
        double num = 0.0, den = 0.0;
        for (int i = 0; i < N; ++i) {
            num += D2.H[i] * u0[i] * D2u0[i];
            den += D2.H[i] * u0[i] * u0[i];
        }
        std::cout << std::scientific << std::setprecision(6);
        std::cout << "\nRayleigh quotient of D2 on the sine mode: " << num / den
                  << "  (exact -(2 pi)^2 = " << -std::pow(2.0 * pi(), 2) << ")\n";
    }

    struct TauCase { double tauL, tauR; const char* label; };
    const std::vector<TauCase> tau_cases = {
        {0.0, 0.0, "tau_L = tau_R = 0   (no SAT; dissipation from the compatible D2 alone)"},
        {nu,  nu,  "tau_L = tau_R = nu  (positive Dirichlet penalty at both ends)"}
    };

    const std::vector<double> times = {0.25, 0.5, 0.75, 1.0};

    for (const auto& tc : tau_cases) {
        std::cout << "\n------------------------------------------------------------\n";
        std::cout << tc.label << "\n";

        double prev_E    = E0;
        bool   monotone  = true;
        double E_final   = 0.0;

        std::cout << "  t = 0.00,  E_H = " << std::scientific << std::setprecision(6) << E0 << "\n";
        for (double tf : times) {
            Diffusion1DConfig cfg;
            cfg.nu     = nu;
            cfg.sat    = Diffusion1DConfig::Sat::Prototype;
            cfg.degree = degree;
            cfg.tauL   = tc.tauL;
            cfg.tauR   = tc.tauR;

            const double E = energy_H(run_diffusion1d_sbp_sat(cfg, exact, N, tf).u_final, D2);
            std::cout << "  t = " << std::fixed << std::setprecision(2) << tf
                      << ",  E_H = " << std::scientific << std::setprecision(6) << E << "\n";

            // Allow one part in 1e-12 of slack for the accumulated roundoff of
            // ~4000 RK4 steps; the actual decrease per interval is ~40%.
            if (E > prev_E * (1.0 + 1e-12)) monotone = false;
            prev_E  = E;
            E_final = E;
        }

        const double lambda_num = -0.5 / t_final * std::log(E_final / E0);
        std::cout << "\n  DIAGNOSTIC (not asserted): lambda_num = " << std::scientific
                  << std::setprecision(6) << lambda_num
                  << ", lambda_exact = " << lambda_exact
                  << ", ratio = " << std::fixed << std::setprecision(4)
                  << lambda_num / lambda_exact << "\n";

        std::cout << "\n  Checks:\n";
        sbplab_test::check(monotone, "discrete energy is non-increasing",
                           "dE/dt = -nu ||D1 u||_H^2 - tau_L u_0^2 - tau_R u_N^2 <= 0 "
                           "for homogeneous Dirichlet data and tau >= 0");
        sbplab_test::check_le(E_final, E0,
                              "E_H(t_final) <= E_H(0)",
                              "same energy estimate, integrated over [0, t_final]");
    }

    return sbplab_test::report("test_diffusion1d_sbp_sat_energy");
}
