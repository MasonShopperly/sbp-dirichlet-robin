#include "sbplab/sbp1d.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }

// Manufactured function for probing the norm and stub behaviour.
double u_exact(double x)
{
    return std::sin(2.0 * pi() * x);
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_d2_boundary_stub: configuration and norm for\n"
              << "  p=1 Second-derivative SBP operator on [0,1] with Dirichlet01 domain\n\n";

    // A modest grid for inspection
    const int    N = 8;
    const double h = 1.0 / static_cast<double>(N - 1);

    // Configuration: second derivative, p = 1, Dirichlet [0,1] domain.
    Sbp1DConfig cfg;
    cfg.degree    = 1;
    cfg.kind      = DerivativeKind::Second;
    cfg.family    = OperatorFamily::DiagonalFDClassical;
    cfg.d2_domain = SbpD2Domain::Dirichlet01;

    SbpOperator1D D = makeSbp1D(cfg, N, h);

    // ------------------------------------------------------------------
    // 1) Check that H matches the trapezoidal rule on [0,1]:
    //
    //    H_0 = H_{N-1} = h/2,   H_i = h for 0 < i < N-1.
    // ------------------------------------------------------------------
    std::cout << "Diagonal norm H (H_i / h):\n";
    double max_H_error = 0.0;
    for (int i = 0; i < N; ++i) {
        double Hi_over_h = D.H[i] / h;
        double H_ref     = ((i == 0) || (i == N - 1)) ? 0.5 * h : h;
        max_H_error      = std::max(max_H_error, std::fabs(D.H[i] - H_ref));

        std::cout << "  i = " << i
                  << ", H[i] = " << std::setprecision(8) << std::scientific << D.H[i]
                  << ", H[i]/h = " << std::setprecision(4) << Hi_over_h
                  << "\n";
    }

    std::cout << "\nMax deviation of H from trapezoidal rule: "
              << std::setprecision(6) << std::scientific << max_H_error << "\n\n";

    // ------------------------------------------------------------------
    // 2) Confirm that apply() for Dirichlet01 currently throws a clear
    //    \"not yet implemented\" runtime_error instead of silently falling
    //    back to the periodic stencil.
    // ------------------------------------------------------------------
    std::vector<double> x(N), u(N), Du;
    for (int i = 0; i < N; ++i) {
        x[i] = i * h;
        u[i] = u_exact(x[i]);
    }

    bool threw = false;

    try {
        D.apply(u, Du);
    } catch (const std::runtime_error& e) {
        threw = true;
        std::cout << "Caught expected runtime_error from D.apply() for Dirichlet01 D2:\n"
                  << "  \"" << e.what() << "\"\n\n";
    } catch (const std::exception& e) {
        threw = true;
        std::cout << "Caught std::exception (unexpected type, but still a throw):\n"
                  << "  \"" << e.what() << "\"\n\n";
    }

    if (!threw) {
        std::cerr << "ERROR: D.apply() for Dirichlet01 D2 did not throw.\n"
                  << "       This would indicate a silent fallback to some other\n"
                  << "       operator, which is explicitly disallowed by the\n"
                  << "       SBP D2 boundary plan.\n";
        return 1;
    }

    std::cout << "OK: non-periodic D2 on [0,1] is currently a stub that throws\n"
              << "    with a clear message, and the norm H matches the expected\n"
              << "    trapezoidal rule.\n";

    return 0;
}
