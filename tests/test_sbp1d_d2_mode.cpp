// CLASSIFICATION: correctness test.
//
// A pass means: the Rayleigh quotient of the compatible second derivative
// D2 = -H^{-1} D1^T H D1 in the H-inner-product converges at second order to the
// continuous eigenvalue of the sine mode,
//
//     lambda_h = (u^T H D2 u) / (u^T H u)  ->  -(2 pi)^2   as h -> 0.
//
// This is a genuine convergence statement even though D2 itself is inconsistent
// at its boundary rows (see tests/test_sbp1d_d2_boundary_stub.cpp), and the
// reason is worth stating: the test mode u = sin(2 pi x) vanishes at x = 0 and
// x = 1, so the numerator term u_0 H_0 (D2 u)_0 is identically zero and the bad
// rows do not enter the quotient. A single smooth mode that respects the
// Dirichlet data is exactly the case in which this operator behaves.
//
// The quotient also fixes the timescale the SBP-SAT diffusion energy test then
// measures: the amplitude decay rate predicted by D2 alone is -nu lambda_h.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
double pi() { return 3.14159265358979323846; }
} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_d2_mode: Rayleigh quotient of the compatible D2 for the sine mode\n"
              << "  p = 1, Dirichlet [0,1], D2 = -H^{-1} D1^T H D1\n\n";

    const double lambda_exact = -std::pow(2.0 * pi(), 2);
    std::cout << "Continuous eigenvalue: lambda_exact = "
              << std::setprecision(10) << std::scientific << lambda_exact << "\n\n";

    const std::vector<int> Ns = {17, 33, 65, 129, 257};

    double prev_diff = 0.0;
    double order     = 0.0;
    double last_ratio = 0.0;

    for (std::size_t k = 0; k < Ns.size(); ++k) {
        const int    N = Ns[k];
        const double h = 1.0 / static_cast<double>(N - 1);

        Sbp1DConfig cfg;
        cfg.degree    = 1;
        cfg.kind      = DerivativeKind::Second;
        cfg.family    = OperatorFamily::DiagonalFDClassical;
        cfg.d2_domain = SbpD2Domain::Dirichlet01;

        SbpOperator1D D2 = makeSbp1D(cfg, N, h);

        if (static_cast<int>(D2.H.size()) != N ||
            static_cast<int>(D2.D2_dense.size()) != N * N) {
            std::cerr << "ERROR: operator has unexpected dimensions.\n";
            return 1;
        }

        std::vector<double> u(N), Du(N);
        for (int i = 0; i < N; ++i) {
            u[i] = std::sin(2.0 * pi() * i * h);   // u(0) = u(1) = 0
        }
        D2.apply(u, Du);

        double num = 0.0, den = 0.0;
        for (int i = 0; i < N; ++i) {
            num += D2.H[i] * u[i] * Du[i];
            den += D2.H[i] * u[i] * u[i];
        }
        if (den <= 0.0) {
            std::cerr << "ERROR: non-positive denominator in the Rayleigh quotient.\n";
            return 1;
        }

        const double lambda_h = num / den;
        const double diff     = std::fabs(lambda_h - lambda_exact);
        last_ratio            = lambda_h / lambda_exact;

        std::cout << "N = " << std::setw(4) << N
                  << ", h = " << std::scientific << std::setprecision(3) << h
                  << ", lambda_h = " << std::setprecision(10) << lambda_h
                  << ", |error| = " << std::setprecision(4) << diff
                  << ", ratio = " << std::fixed << std::setprecision(6) << last_ratio;
        if (k > 0) {
            order = std::log(prev_diff / diff) / std::log(2.0);
            std::cout << ", observed order = " << std::setprecision(3) << order;
        }
        std::cout << "\n";
        prev_diff = diff;
    }

    std::cout << "\nChecks:\n";

    // The interior rows of D2 are the wide stencil
    // (u_{i+2} - 2 u_i + u_{i-2}) / (4 h^2), whose symbol for a mode e^{i k x}
    // is -sin^2(k h) / h^2 = -k^2 (1 - (k h)^2/3 + ...), i.e. second-order
    // accurate. Margin 0.1 below 2, as elsewhere in the suite.
    sbplab_test::check_ge(order, 1.9,
                          "Rayleigh quotient convergence order",
                          "wide-stencil symbol -sin^2(kh)/h^2 is a second-order approximation "
                          "of -k^2, and the boundary rows drop out because u_0 = u_{N-1} = 0");

    // On the finest grid the quotient must actually be the eigenvalue, not just
    // converging towards something. Predicted relative error at N = 257 from the
    // second-order rate is ~8e-3 of the N = 17 error (0.05), i.e. ~2e-4; 1e-3
    // leaves a 5x margin.
    sbplab_test::check_near(last_ratio, 1.0, 1e-3,
                            "lambda_h / lambda_exact on the finest grid",
                            "second-order convergence from a 5% error at N = 17 puts the "
                            "N = 257 relative error near 2e-4");

    return sbplab_test::report("test_sbp1d_d2_mode");
}
