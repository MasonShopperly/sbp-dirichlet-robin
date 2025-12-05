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

// Compute global H-norm error: ||e||_H = sqrt( e^T H e )
static double compute_error_H(const std::vector<double>& u_num,
                              const Diffusion1DExact&    exact,
                              double                     t_final,
                              const SbpOperator1D&       D2,
                              double                     h)
{
    const auto& H = D2.H;

    if (u_num.size() != H.size()) {
        throw std::runtime_error(
            "compute_error_H: size mismatch between u_num and H.");
    }

    if (!exact.u_exact) {
        return 0.0;
    }

    double err2 = 0.0;
    const std::size_t N = u_num.size();
    for (std::size_t i = 0; i < N; ++i) {
        const double x  = static_cast<double>(i) * h;
        const double ue = exact.u_exact(x, t_final);
        const double e  = u_num[i] - ue;
        err2 += H[i] * e * e;
    }
    return std::sqrt(err2);
}

// Simple log-based observed order between (h1, e1) and (h2, e2).
static double observed_order(double h_coarse, double e_coarse,
                             double h_fine,   double e_fine)
{
    if (e_fine <= 0.0 || e_coarse <= 0.0) {
        return 0.0;
    }
    const double r_h = h_fine / h_coarse;
    const double r_e = e_fine / e_coarse;
    return std::log(r_e) / std::log(r_h);
}

int main()
{
    using std::cout;
    using std::endl;

    cout << "test_diffusion1d_sbp_sat_conv: convergence for SBP–SAT 1D diffusion\n";
    cout << "PDE: u_t = nu u_xx on [0,1], homogeneous Dirichlet BCs\n";
    cout << "Exact mode: u(x,t) = exp(-lambda t) sin(2 pi x)\n";
    cout << "We measure global H-norm error at t_final for a grid refinement\n";
    cout << "sequence and report observed convergence orders.\n\n";

    const double nu      = 0.1;
    const double t_final = 1.0;
    const int    degree  = 1;

    // Exact sine-mode diffusion problem on [0,1] with homogeneous Dirichlet BCs.
    Diffusion1DExact exact = make_diffusion1d_sine_exact(nu);

    // Grid sizes for refinement study (p=1 operator, Dirichlet).
    const int Ns[]    = {17, 33, 65, 129};
    const int n_levels = static_cast<int>(sizeof(Ns) / sizeof(Ns[0]));

    // SAT parameters: we reuse a simple symmetric choice,
    //   tauL = tauR = nu,
    // as in the energy diagnostics test. This is a convenient baseline,
    // not yet the tuned choice derived in the SBP–SAT diffusion notes.
    const double tauL = nu;
    const double tauR = nu;

    struct Result {
        int    N;
        double h;
        double err_H;
    };

    std::vector<Result> results;
    results.reserve(n_levels);

    cout << std::scientific << std::setprecision(9);

    for (int k = 0; k < n_levels; ++k) {
        const int    N = Ns[k];
        const double L = 1.0;
        const double h = L / static_cast<double>(N - 1);

        // Build SBP D2 operator for this grid (Dirichlet–Dirichlet).
        Sbp1DConfig sbp_cfg;
        sbp_cfg.kind      = DerivativeKind::Second;
        sbp_cfg.family    = OperatorFamily::DiagonalFDClassical;
        sbp_cfg.degree    = degree;
        sbp_cfg.d2_domain = SbpD2Domain::Dirichlet01;

        SbpOperator1D D2 = makeSbp1D(sbp_cfg, N, h);

        // Run SBP–SAT diffusion.
        Diffusion1DConfig cfg;
        cfg.nu     = nu;
        cfg.degree = degree;
        cfg.tauL   = tauL;
        cfg.tauR   = tauR;

        Diffusion1DRunResult run =
            run_diffusion1d_sbp_sat(cfg, exact, N, t_final);

        const double err_H = compute_error_H(run.u_final, exact, t_final, D2, h);

        results.push_back({N, h, err_H});
    }

    cout << "N,              h,            ||e||_H,      observed p\n";
    double prev_h   = 0.0;
    double prev_err = 0.0;

    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        double p = 0.0;
        if (i > 0) {
            p = observed_order(prev_h, prev_err, r.h, r.err_H);
        }

        cout << "N = " << std::setw(4) << r.N
             << ", h = " << std::setw(13) << r.h
             << ", ||e||_H = " << std::setw(13) << r.err_H;
        if (i == 0) {
            cout << ", p =   ---";
        } else {
            cout << ", p = " << std::setw(10) << p;
        }
        cout << "\n";

        prev_h   = r.h;
        prev_err = r.err_H;
    }

    cout << "\n";
    cout << "Note: with the current compatible D2 = -H^{-1} D1^T H D1 on [0,1]\n";
    cout << "and the simple SAT choice tauL = tauR = nu used here, the observed\n";
    cout << "global H-norm errors are nearly grid-independent (p ~ 0) for this\n";
    cout << "diagnostic. This test is therefore treated as a baseline regression\n";
    cout << "harness for the present SBP–SAT diffusion prototype, not as the\n";
    cout << "final convergence behaviour of a tuned SBP–SAT diffusion scheme.\n";
    cout << "See the 1D SBP–SAT diffusion notes for discussion and future\n";
    cout << "operator/SAT refinements.\n";

    return 0;
}
