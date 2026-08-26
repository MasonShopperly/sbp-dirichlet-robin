// CLASSIFICATION: regression test.
//
// A pass means: the diagonal norm H produced by makeSbp1D still equals the
// published diagonal-norm weights, unchanged.
//
//   p = 1: the trapezoidal rule, H/h = {1/2, 1, ..., 1, 1/2}.
//   p = 2: the classical 2-4 diagonal norm, H/h = {17/48, 59/48, 43/48, 49/48,
//          1, ..., 1, 49/48, 43/48, 59/48, 17/48}.
//
// These are not free parameters. They are the values that make the closure rows
// satisfy the SBP identity, catalogued by Kreiss & Scherer (1974) and Strand
// (1994). This test pins them so a typo cannot drift in
// silently, and it is the reason the structure tests can be trusted as
// verification rather than self-consistency.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using sbplab::DerivativeKind;
using sbplab::OperatorFamily;
using sbplab::Sbp1DConfig;
using sbplab::SbpOperator1D;
using sbplab::makeSbp1D;

namespace {

// Largest |H_i - H_ref_i| over the grid, printing the weights as it goes.
double max_H_deviation(int degree, const std::vector<double>& boundary_pattern)
{
    const int    N = 17;
    const double h = 1.0 / (N - 1);

    Sbp1DConfig cfg;
    cfg.kind   = DerivativeKind::First;
    cfg.degree = degree;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D op = makeSbp1D(cfg, N, h);

    const int nb = static_cast<int>(boundary_pattern.size());
    double max_err = 0.0;

    for (int i = 0; i < N; ++i) {
        double ref = h;
        if (i < nb)               ref = boundary_pattern[i] * h;
        else if (i >= N - nb)     ref = boundary_pattern[N - 1 - i] * h;

        max_err = std::max(max_err, std::fabs(op.H[i] - ref));

        std::cout << "  i = " << i
                  << ", H[i] = " << op.H[i]
                  << ", H[i]/h = " << op.H[i] / h
                  << ", reference = " << ref / h << '\n';
    }
    return max_err;
}

} // namespace

int main()
{
    std::cout << "test_sbp1d_coeffs: diagonal-norm weights for p = 1 and p = 2\n\n";

    std::cout << "p = 1: trapezoidal H\n";
    const double err_p1 = max_H_deviation(1, {0.5});

    std::cout << "\np = 2: classical 2-4 diagonal norm H\n";
    const double err_p2 = max_H_deviation(2, {17.0 / 48.0, 59.0 / 48.0,
                                              43.0 / 48.0, 49.0 / 48.0});

    // Tolerance: the reference weights are formed by the same single
    // multiplication (fraction * h) as the implementation, so the only
    // admissible difference is 1 ulp of h. Bound 4 * eps * h ~ 1.5e-16 at
    // h = 1/16. A wrong weight differs at O(h).
    const double eps = std::numeric_limits<double>::epsilon();
    const double h   = 1.0 / 16.0;

    std::cout << "\nChecks:\n";
    sbplab_test::check_le(err_p1, 4.0 * eps * h,
                          "p = 1 H equals the trapezoidal rule",
                          "published weights, reproduced by one multiplication: 1 ulp of h");
    sbplab_test::check_le(err_p2, 4.0 * eps * h,
                          "p = 2 H equals the classical 2-4 diagonal norm",
                          "published Kreiss-Scherer / Strand weights: 1 ulp of h");

    return sbplab_test::report("test_sbp1d_coeffs");
}
