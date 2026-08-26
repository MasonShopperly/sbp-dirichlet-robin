// CLASSIFICATION: correctness test.
//
// A pass means: the p = 1 operator pair (D1, H) built by makeSbp1D satisfies
// the defining summation-by-parts identity
//
//     H D1 + (H D1)^T = E,     E = e_{N-1} e_{N-1}^T - e_0 e_0^T,
//
// and H is exactly the trapezoidal rule. Both are algebraic identities, not
// approximations, so the only admissible deviation is floating-point roundoff.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <vector>

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_structure: p = 1 diagonal-norm SBP D1 on [0,1]\n";

    // Small grid so the whole operator can be printed and eyeballed.
    const int    N = 8;
    const double h = 1.0 / static_cast<double>(N - 1);

    Sbp1DConfig cfg;
    cfg.degree = 1;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D D = makeSbp1D(cfg, N, h);

    // ------------------------------------------------------------------
    // 1) H must be the trapezoidal rule: H_0 = H_{N-1} = h/2, H_i = h.
    // ------------------------------------------------------------------
    std::cout << "\nH diagonal entries (H_i / h):\n";
    double max_H_error = 0.0;
    for (int i = 0; i < N; ++i) {
        const double H_ref = ((i == 0) || (i == N - 1)) ? 0.5 * h : h;
        max_H_error = std::max(max_H_error, std::fabs(D.H[i] - H_ref));
        std::cout << "  i = " << i
                  << ", H[i] = " << std::setprecision(8) << std::scientific << D.H[i]
                  << ", H[i]/h = " << std::setprecision(4) << D.H[i] / h << "\n";
    }

    // ------------------------------------------------------------------
    // 2) Reconstruct Q = H D1 column by column (D1 is only available through
    //    apply()) and form S = Q + Q^T - E.
    // ------------------------------------------------------------------
    std::vector<double> Q(N * N, 0.0);
    std::vector<double> e(N, 0.0), w(N, 0.0);

    for (int j = 0; j < N; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;
        D.apply(e, w);
        for (int i = 0; i < N; ++i) {
            Q[i * N + j] = D.H[i] * w[i];
        }
    }

    double max_S_abs = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double E_ij = 0.0;
            if (i == 0 && j == 0)             E_ij = -1.0;
            else if (i == N - 1 && j == N - 1) E_ij =  1.0;
            max_S_abs = std::max(max_S_abs, std::fabs(Q[i * N + j] + Q[j * N + i] - E_ij));
        }
    }

    std::cout << "\nMax deviation of H from trapezoidal rule: "
              << std::setprecision(6) << std::scientific << max_H_error << "\n";
    std::cout << "Max absolute entry of (Q + Q^T - E):      "
              << std::setprecision(6) << std::scientific << max_S_abs << "\n\n";

    // ------------------------------------------------------------------
    // Tolerances.
    //
    // H entries are h/2 or h formed by one multiplication, so the deviation
    // from the reference is at most 1 ulp of h. Bound: 4 * eps * h.
    //
    // Entries of Q = H_i D_ij are O(1) (H_i ~ h, D_ij ~ 1/h) and Q + Q^T sums
    // two of them, so roundoff is a small multiple of eps. Bound: 16 * eps.
    // A genuine error in the boundary closure or in H would appear at O(1) or
    // O(h), i.e. 10^13 times larger than this bound.
    // ------------------------------------------------------------------
    const double eps = std::numeric_limits<double>::epsilon();

    std::cout << "Checks:\n";
    sbplab_test::check_le(max_H_error, 4.0 * eps * h,
                          "H equals the trapezoidal rule",
                          "H_i is h/2 or h exactly; only 1 ulp of rounding is admissible");
    sbplab_test::check_le(max_S_abs, 16.0 * eps,
                          "SBP identity H D1 + (H D1)^T = E",
                          "exact algebraic identity; entries of Q are O(1) so only a few eps "
                          "of roundoff is admissible");

    return sbplab_test::report("test_sbp1d_structure");
}
