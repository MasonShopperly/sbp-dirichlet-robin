// CLASSIFICATION: correctness test.
//
// A pass means: the discrete integration-by-parts identity implied by the SBP
// property holds to roundoff for arbitrary grid functions u, v:
//
//     v^T H D1 u = -(D1 v)^T H u + v_{N-1} u_{N-1} - v_0 u_0.
//
// This is the discrete mirror of  \int u_x v = [u v] - \int u v_x  and follows
// directly from H D1 + (H D1)^T = E. It is checked separately from the matrix
// identity because it is the form the energy method actually uses.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <vector>

namespace {

double dot_weighted(const std::vector<double>& a,
                    const std::vector<double>& b,
                    const std::vector<double>& H)
{
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * H[i] * b[i];
    }
    return s;
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_ibp: discrete integration by parts for the p = 1 SBP D1\n";

    const int    N = 17;
    const double h = 1.0 / static_cast<double>(N - 1);

    Sbp1DConfig cfg;
    cfg.degree = 1;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D D = makeSbp1D(cfg, N, h);

    // Two unrelated smooth test functions. The identity is algebraic, so it must
    // hold for any u and v; these are chosen only so that no term is trivially
    // zero (v is not periodic, so the boundary term does not vanish).
    std::vector<double> x(N), u(N), v(N), dudx(N), dvdx(N);
    const double two_pi = 2.0 * M_PI;
    for (int i = 0; i < N; ++i) {
        x[i] = static_cast<double>(i) * h;
        u[i] = std::sin(two_pi * x[i]);
        v[i] = std::cos(two_pi * x[i]) + x[i];
    }

    D.apply(u, dudx);
    D.apply(v, dvdx);

    const double lhs           = dot_weighted(v, dudx, D.H);
    const double boundary_term = v[N - 1] * u[N - 1] - v[0] * u[0];
    const double rhs           = -dot_weighted(dvdx, u, D.H) + boundary_term;
    const double abs_diff      = std::fabs(lhs - rhs);

    std::cout << std::setprecision(16) << std::scientific;
    std::cout << "\nDiscrete IBP check on [0,1] with N = " << N << ":\n";
    std::cout << "  lhs = v^T H D1 u                        = " << lhs << "\n";
    std::cout << "  rhs = -(D1 v)^T H u + v_N u_N - v_0 u_0 = " << rhs << "\n";
    std::cout << "  |lhs - rhs| = " << abs_diff << "\n\n";

    // Tolerance: both sides are sums of N products accumulated in sequence, so
    // the rounding is bounded by roughly N * eps * |lhs|. With N = 17 and
    // |lhs| ~ 3.06 that is 1.2e-14; the observed difference is 4.4e-16 (2 ulp).
    // A broken SBP closure would violate the identity at O(1).
    const double tol = static_cast<double>(N) * std::numeric_limits<double>::epsilon()
                       * std::fabs(lhs);

    std::cout << "Checks:\n";
    sbplab_test::check_le(abs_diff, tol,
                          "discrete integration by parts",
                          "algebraic consequence of H D1 + (H D1)^T = E; admissible error is "
                          "the accumulated roundoff of an N-term dot product");

    return sbplab_test::report("test_sbp1d_ibp");
}
