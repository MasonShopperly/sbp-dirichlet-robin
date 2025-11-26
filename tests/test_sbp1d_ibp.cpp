#include "sbplab/sbp1d.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace {

double dot_weighted(const std::vector<double>& a,
                    const std::vector<double>& b,
                    const std::vector<double>& H)
{
    const std::size_t N = a.size();
    double s = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        s += a[i] * H[i] * b[i];
    }
    return s;
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_ibp: discrete integration-by-parts for p=1 SBP D1\n";

    // Use a modest grid on [0,1].
    const int    N = 17; // number of grid points
    const double h = 1.0 / static_cast<double>(N - 1);

    Sbp1DConfig cfg;
    cfg.degree = 1;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D D = makeSbp1D(cfg, N, h);

    // Build grid and two smooth test vectors u, v.
    std::vector<double> x(N), u(N), v(N), dudx(N), dvdx(N);
    for (int i = 0; i < N; ++i) {
        x[i] = static_cast<double>(i) * h;
    }

    // Example choices:
    //   u(x) = sin(2*pi*x),
    //   v(x) = cos(2*pi*x) + x.
    const double two_pi = 2.0 * M_PI;
    for (int i = 0; i < N; ++i) {
        double xi = x[i];
        u[i] = std::sin(two_pi * xi);
        v[i] = std::cos(two_pi * xi) + xi;
    }

    // Compute numerical derivatives D1 u and D1 v.
    D.apply(u, dudx);
    D.apply(v, dvdx);

    // Discrete integration-by-parts identity:
    //
    //   v^T H D1 u = - (D1 v)^T H u + v_N u_N - v_0 u_0.
    //
    const double lhs = dot_weighted(v, dudx, D.H);

    const double boundary_term = v[N - 1] * u[N - 1] - v[0] * u[0];
    const double rhs = -dot_weighted(dvdx, u, D.H) + boundary_term;

    const double diff = lhs - rhs;
    const double abs_diff = std::fabs(diff);

    std::cout << std::setprecision(16) << std::scientific;
    std::cout << "\nDiscrete IBP check on [0,1] with N = " << N << ":\n";
    std::cout << "  lhs = v^T H D1 u        = " << lhs << "\n";
    std::cout << "  rhs = -(D1 v)^T H u + v_N u_N - v_0 u_0 = " << rhs << "\n";
    std::cout << "  lhs - rhs = " << diff << "\n";
    std::cout << "  |lhs - rhs| = " << abs_diff << "\n\n";

    std::cout << "If |lhs - rhs| is near machine precision, the discrete\n"
              << "integration-by-parts identity holds for this SBP operator.\n";

    return 0;
}
