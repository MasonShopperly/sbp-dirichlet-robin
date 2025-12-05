#include "sbplab/diffusion1d_sbp_sat.hpp"
#include "sbplab/sbp1d.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using sbplab::Diffusion1DConfig;
using sbplab::Diffusion1DExact;
using sbplab::Diffusion1DRunResult;
using sbplab::DerivativeKind;
using sbplab::OperatorFamily;
using sbplab::Sbp1DConfig;
using sbplab::SbpD2Domain;
using sbplab::SbpOperator1D;
using sbplab::makeSbp1D;
using sbplab::make_diffusion1d_sine_exact;
using sbplab::run_diffusion1d_sbp_sat;

// Simple helper for pi.
static double pi()
{
    return 3.14159265358979323846;
}

// Compute the discrete SBP energy
//   E_H(t) = 1/2 u(t)^T H u(t)
// using the norm H from the second-derivative SBP operator D2.
static double compute_energy_H(const std::vector<double>& u,
                               const SbpOperator1D&       D2)
{
    const auto& H = D2.H;

    if (u.size() != H.size()) {
        throw std::runtime_error(
            "compute_energy_H: size mismatch between u and H.");
    }

    double energy = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        energy += H[i] * u[i] * u[i];
    }
    return 0.5 * energy;
}

int main()
{
    using std::cout;
    using std::endl;

    cout << "test_diffusion1d_sbp_sat_energy: SBP–SAT 1D diffusion energy diagnostics\n";
    cout << "PDE: u_t = nu u_xx on [0,1], homogeneous Dirichlet BCs\n";
    cout << "Exact mode: u(x,t) = exp(-lambda t) sin(2 pi x), "
         << "lambda = nu (2 pi)^2\n";
    cout << "This test monitors the discrete energy E_H(t) and\n"
         << "estimates the numerical decay rate lambda_num from E_H(t).\n\n";

    const double nu       = 0.1;
    const double t_final  = 1.0;
    const int    degree   = 1;
    const int    N        = 129;
    const double L        = 1.0;
    const double h        = L / static_cast<double>(N - 1);
    const double k        = 2.0 * pi();
    const double lambda_exact = nu * k * k; // nu (2 pi)^2

    // Build the SBP D2 operator used for the H-norm (Dirichlet [0,1]).
    Sbp1DConfig sbp_cfg;
    sbp_cfg.kind      = DerivativeKind::Second;
    sbp_cfg.family    = OperatorFamily::DiagonalFDClassical;
    sbp_cfg.degree    = degree;
    sbp_cfg.d2_domain = SbpD2Domain::Dirichlet01;

    SbpOperator1D D2 = makeSbp1D(sbp_cfg, N, h);

    // Exact sine-mode diffusion problem on [0,1] with homogeneous Dirichlet BCs.
    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);

    // Build the initial condition u0(x) on the SBP grid and compute E_H(0).
    std::vector<double> u0(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * h;
        if (exact.u0) {
            u0[static_cast<std::size_t>(i)] = exact.u0(x);
        } else if (exact.u_exact) {
            u0[static_cast<std::size_t>(i)] = exact.u_exact(x, 0.0);
        } else {
            u0[static_cast<std::size_t>(i)] = 0.0;
        }
    }
    const double E_H_initial = compute_energy_H(u0, D2);

    // -----------------------------------------------------------------
    // Rayleigh-quotient check for the compatible D2 on the sine mode.
    //
    // Let
    //   lambda_D2 = (u0^T H (D2 u0)) / (u0^T H u0),
    // which approximates the eigenvalue of D2 for the sine mode:
    //   u_xx = -(2 pi)^2 u  =>  lambda_D2 ≈ -(2 pi)^2.
    //
    // The corresponding discrete amplitude decay rate predicted purely
    // from D2 is
    //   lambda_D2_amp = -nu * lambda_D2,
    //
    // to be compared with
    //   lambda_exact = nu (2 pi)^2
    // from the continuous analysis.
    // -----------------------------------------------------------------
    std::vector<double> D2u0(static_cast<std::size_t>(N), 0.0);
    D2.apply(u0, D2u0);

    double num = 0.0;
    double den = 0.0;

    for (int i = 0; i < N; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        const double Hi       = D2.H[idx];
        const double ui       = u0[idx];
        const double D2ui     = D2u0[idx];

        num += Hi * ui * D2ui;
        den += Hi * ui * ui;
    }

    cout << std::scientific << std::setprecision(9);

    cout << "Rayleigh-quotient check for compatible D2 (Dirichlet [0,1]):\n";
    cout << "  lambda_exact (amplitude decay rate) = " << lambda_exact << "\n";

    if (den > 0.0) {
        const double lambda_D2      = num / den;          // eigenvalue of D2 (≈ -(2 pi)^2)
        const double lambda_D2_amp  = -nu * lambda_D2;    // predicted amplitude decay rate
        const double lambda_D2_ratio = lambda_D2_amp / lambda_exact;

        cout << "  lambda_D2 (eigenvalue of D2)       = " << lambda_D2 << "\n";
        cout << "  -nu * lambda_D2 (from D2)          = " << lambda_D2_amp << "\n";
        cout << "  (-nu * lambda_D2) / lambda_exact   = " << lambda_D2_ratio << "\n\n";
    } else {
        cout << "  WARNING: denominator in D2 Rayleigh quotient is non-positive; "
             << "skipping D2-based rate estimate.\n\n";
    }

    struct TauCase {
        double      tauL;
        double      tauR;
        const char* label;
    };

    // Two illustrative SAT choices:
    //  - no SAT penalties (tauL = tauR = 0),
    //  - mild penalties (tauL = tauR = nu).
    std::vector<TauCase> tau_cases = {
        {0.0, 0.0, "tauL = tauR = 0   (no SAT; energy from compatible D2 only)"},
        {nu,  nu,  "tauL = tauR = nu  (simple positive penalty at both ends)"}
    };

    const std::vector<double> times = {0.25, 0.5, 0.75, 1.0};

    for (const auto& tc : tau_cases) {
        cout << "------------------------------------------------------------\n";
        cout << tc.label << "\n";
        cout << "tauL = " << tc.tauL << ", tauR = " << tc.tauR << "\n";
        cout << "time,        E_H(t)\n";

        double E_H_final = 0.0;

        for (double tf : times) {
            Diffusion1DConfig cfg;
            cfg.nu     = nu;
            cfg.degree = degree;
            cfg.tauL   = tc.tauL;
            cfg.tauR   = tc.tauR;

            // Run the SBP–SAT diffusion solver to time t = tf.
            Diffusion1DRunResult result =
                run_diffusion1d_sbp_sat(cfg, exact, N, tf);

            const double EH = compute_energy_H(result.u_final, D2);

            cout << "t = " << std::setw(10) << tf
                 << ",  E_H = " << std::setw(13) << EH << "\n";

            // Record the energy at the final time of interest to estimate lambda_num.
            if (std::fabs(tf - t_final) < 1e-12) {
                E_H_final = EH;
            }
        }

        cout << "\n";
        cout << "Discrete energy at t = 0:   E_H(0)   = " << E_H_initial << "\n";
        cout << "Discrete energy at t = 1:   E_H(1)   = " << E_H_final  << "\n";

        // Estimate an effective numerical decay rate lambda_num from
        //
        //   E_H(t) ~ E_H(0) exp(-2 lambda_num t),
        //
        // i.e.
        //
        //   lambda_num = -(1 / (2 t)) log(E_H(t) / E_H(0)).
        //
        double lambda_num = std::numeric_limits<double>::quiet_NaN();
        if (E_H_initial > 0.0 && E_H_final > 0.0) {
            const double ratio = E_H_final / E_H_initial;
            lambda_num = -0.5 / t_final * std::log(ratio);
        }

        cout << "Analytic decay rate:        lambda_exact = " << lambda_exact << "\n";
        cout << "Estimated numerical rate:   lambda_num   = " << lambda_num   << "\n";

        if (lambda_exact > 0.0 && std::isfinite(lambda_num)) {
            const double ratio = lambda_num / lambda_exact;
            cout << "lambda_num / lambda_exact = " << ratio << "\n";
        }

        cout << "\n";
    }

    return 0;
}
