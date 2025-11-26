#include "sbplab/sbp1d.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using sbplab::DerivativeKind;
using sbplab::OperatorFamily;
using sbplab::Sbp1DConfig;
using sbplab::SbpOperator1D;
using sbplab::makeSbp1D;

namespace {

double max_abs(double a, double b)
{
    return (std::abs(a) > std::abs(b)) ? std::abs(a) : std::abs(b);
}

void check_p1()
{
    std::cout << "p = 1: diagonal-norm SBP D1 (trapezoidal H)\n";

    const int    N = 17;
    const double h = 1.0 / (N - 1);

    Sbp1DConfig cfg;
    cfg.kind   = DerivativeKind::First;
    cfg.degree = 1;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D op = makeSbp1D(cfg, N, h);

    double max_err = 0.0;

    for (int i = 0; i < N; ++i) {
        double H_ref = h;
        if (i == 0 || i == N - 1) {
            H_ref = 0.5 * h;
        }
        double diff = op.H[i] - H_ref;
        max_err     = max_abs(max_err, diff);

        std::cout << "  i = " << i
                  << ", H[i] = " << op.H[i]
                  << ", H[i]/h = " << op.H[i] / h << '\n';
    }

    std::cout << "  max |H - H_ref| = " << max_err << " (tol ~ 1e-14)\n\n";
}

void check_p2()
{
    std::cout << "p = 2: diagonal-norm SBP D1 (2–4 operator H)\n";

    const int    N = 17;
    const double h = 1.0 / (N - 1);

    Sbp1DConfig cfg;
    cfg.kind   = DerivativeKind::First;
    cfg.degree = 2;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D op = makeSbp1D(cfg, N, h);

    // Canonical diagonal-norm weights (H_i / h) for p = 2:
    //
    //   H_0 / h     = 17/48,
    //   H_1 / h     = 59/48,
    //   H_2 / h     = 43/48,
    //   H_3 / h     = 49/48,
    //   H_i / h     = 1       for interior i,
    //   H_{N-4}/ h  = 49/48,
    //   H_{N-3}/ h  = 43/48,
    //   H_{N-2}/ h  = 59/48,
    //   H_{N-1}/ h  = 17/48.
    //
    // See Fernández–Hicken–Zingg.

    const double pattern[4] = {
        17.0 / 48.0,
        59.0 / 48.0,
        43.0 / 48.0,
        49.0 / 48.0
    };

    double max_err = 0.0;

    // Left and right boundary blocks.
    for (int k = 0; k < 4; ++k) {
        int    iL     = k;
        int    iR     = N - 1 - k;
        double H_ref  = pattern[k] * h;
        double diff_L = op.H[iL] - H_ref;
        double diff_R = op.H[iR] - H_ref;

        max_err = max_abs(max_err, diff_L);
        max_err = max_abs(max_err, diff_R);
    }

    // Interior entries should be exactly h.
    for (int i = 4; i <= N - 5; ++i) {
        double H_ref  = h;
        double diff   = op.H[i] - H_ref;
        max_err       = max_abs(max_err, diff);
    }

    // Print H_i / h so the pattern is visible in the test output.
    for (int i = 0; i < N; ++i) {
        std::cout << "  i = " << i
                  << ", H[i] = " << op.H[i]
                  << ", H[i]/h = " << op.H[i] / h << '\n';
    }

    std::cout << "  max |H - H_ref| = " << max_err << " (tol ~ 1e-14)\n\n";
}

} // namespace

int main()
{
    std::cout << "test_sbp1d_coeffs: regression test for H diagonal (p=1, p=2)\n\n";

    check_p1();
    check_p2();

    return 0;
}
