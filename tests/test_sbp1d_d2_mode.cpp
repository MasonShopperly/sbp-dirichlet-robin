#include "sbplab/sbp1d.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }

double u_sine(double x)
{
    return std::sin(2.0 * pi() * x);
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_d2_mode: Rayleigh quotient for sine mode\n"
              << "  - p = 1 compatible SBP D2 on [0,1] with Dirichlet boundaries\n"
              << "  - D2 built via D2 = -H^{-1} D1^T H D1\n\n";

    // Continuous eigenvalue for u(x) = sin(2 pi x) with u_xx = -(2 pi)^2 u.
    const double lambda_exact = -std::pow(2.0 * pi(), 2);

    std::cout << "Continuous eigenvalue for the mode: lambda_exact = "
              << std::setprecision(10) << std::scientific << lambda_exact << "\n\n";

    std::vector<int> Ns = {17, 33, 65, 129};

    std::cout << "N,              h,           lambda_h,      lambda_h - lambda_exact,  "
                 "lambda_h / lambda_exact\n";

    for (int k = 0; k < static_cast<int>(Ns.size()); ++k) {
        const int    N = Ns[k];
        const double h = 1.0 / static_cast<double>(N - 1);

        Sbp1DConfig cfg;
        cfg.degree    = 1;
        cfg.kind      = DerivativeKind::Second;
        cfg.family    = OperatorFamily::DiagonalFDClassical;
        cfg.d2_domain = SbpD2Domain::Dirichlet01;

        SbpOperator1D D2 = makeSbp1D(cfg, N, h);

        if (static_cast<int>(D2.H.size()) != N) {
            std::cerr << "ERROR: D2.H has unexpected size; expected N.\n";
            return 1;
        }

        if (static_cast<int>(D2.D2_dense.size()) != N * N) {
            std::cerr << "ERROR: D2.D2_dense has unexpected size; expected N*N.\n";
            return 1;
        }

        std::vector<double> x(N), u(N), Du(N);

        for (int i = 0; i < N; ++i) {
            x[i] = static_cast<double>(i) * h;
            u[i] = u_sine(x[i]); // satisfies u(0) = u(1) = 0 automatically
        }

        D2.apply(u, Du);

        // Rayleigh quotient in the H-inner-product:
        //
        //   lambda_h = (u^T H (D2 u)) / (u^T H u).
        //
        double num = 0.0;
        double den = 0.0;

        for (int i = 0; i < N; ++i) {
            const double Hi = D2.H[i];
            num += Hi * u[i] * Du[i];
            den += Hi * u[i] * u[i];
        }

        if (den == 0.0) {
            std::cerr << "ERROR: denominator in Rayleigh quotient is zero.\n";
            return 1;
        }

        const double lambda_h      = num / den;
        const double lambda_diff   = lambda_h - lambda_exact;
        const double lambda_ratio  = lambda_h / lambda_exact;

        std::cout << "N = " << std::setw(4) << N
                  << ", h = " << std::setprecision(10) << std::scientific << h
                  << ", lambda_h = " << std::setprecision(10) << std::scientific << lambda_h
                  << ", lambda_h - lambda_exact = " << std::setprecision(10) << std::scientific << lambda_diff
                  << ",  ratio = " << std::setprecision(6) << std::fixed << lambda_ratio
                  << "\n";
    }

    std::cout << "\n"
              << "Note: lambda_h is the Rayleigh-quotient estimate of the discrete\n"
              << "eigenvalue of D2 for the sine mode in the H-inner-product. It\n"
              << "connects directly to the decay rate observed in the SBP–SAT\n"
              << "diffusion energy test for this mode.\n";

    return 0;
}
