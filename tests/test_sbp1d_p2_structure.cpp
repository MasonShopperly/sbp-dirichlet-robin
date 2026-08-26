// CLASSIFICATION: correctness test.
//
// A pass means: the p = 2 ("2-4") diagonal-norm operator pair (D1, H) satisfies
// the summation-by-parts identity H D1 + (H D1)^T = E to roundoff. This is the
// discriminating structural test for the higher-order operator: the four
// boundary closure rows are what make or break the identity, and an error in
// any one of them shows up here at O(1).
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main()
{
    using namespace sbplab;
    using std::cout;

    cout << "test_sbp1d_p2_structure: p = 2 diagonal-norm SBP D1 on [0,1]\n\n";

    // Large enough that the two closure blocks do not overlap.
    const int    N = 17;
    const double h = 1.0 / (N - 1);

    Sbp1DConfig cfg;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;
    cfg.degree = 2;

    SbpOperator1D op = makeSbp1D(cfg, N, h);

    cout << "Grid: N = " << N << ", h = " << h << "\n\nH diagonal entries (H_i / h):\n";
    for (int i = 0; i < N; ++i) {
        cout << "  i = " << std::setw(2) << i
             << ", H[i] = " << std::scientific << std::setprecision(8) << op.H[i]
             << ", H[i]/h = " << std::fixed << std::setprecision(6) << op.H[i] / h << "\n";
    }
    cout << "\n";

    // Reconstruct Q = H D1 column by column and form max |Q + Q^T - E|.
    std::vector<double> u(N, 0.0), Du(N, 0.0);
    std::vector<std::vector<double>> Q(N, std::vector<double>(N, 0.0));

    for (int j = 0; j < N; ++j) {
        std::fill(u.begin(), u.end(), 0.0);
        u[j] = 1.0;
        op.apply(u, Du);
        for (int i = 0; i < N; ++i) {
            Q[i][j] = op.H[i] * Du[i];
        }
    }

    double max_S_abs = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double Eij = 0.0;
            if (i == 0 && j == 0)              Eij = -1.0;
            else if (i == N - 1 && j == N - 1) Eij =  1.0;
            max_S_abs = std::max(max_S_abs, std::fabs(Q[i][j] + Q[j][i] - Eij));
        }
    }

    cout << "Max absolute entry of (Q + Q^T - E): "
         << std::scientific << std::setprecision(6) << max_S_abs << "\n\n";

    // Tolerance: entries of Q = H_i D_ij are O(1) and are formed from the
    // rational closure coefficients (17/48, 59/34, ...), none of which is exact
    // in binary, so a few ulp of an O(1) quantity is the admissible deviation.
    // Bound 16 * eps ~ 3.6e-15; the observed value is 2.2e-16. A wrong closure
    // coefficient would show up at O(1).
    const double eps = std::numeric_limits<double>::epsilon();

    cout << "Checks:\n";
    sbplab_test::check_le(max_S_abs, 16.0 * eps,
                          "SBP identity H D1 + (H D1)^T = E for the 2-4 operator",
                          "exact algebraic identity; the rational closure coefficients are "
                          "not binary-exact, so only a few eps of roundoff is admissible");

    return sbplab_test::report("test_sbp1d_p2_structure");
}
