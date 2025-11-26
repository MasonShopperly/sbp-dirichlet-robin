#include "sbplab/sbp1d.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace {

double max_abs(const std::vector<double>& a)
{
    double m = 0.0;
    for (double v : a) {
        m = std::max(m, std::fabs(v));
    }
    return m;
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_structure: p=1 diagonal-norm SBP D1 on [0,1]\n";

    // Choose a modest grid size so we can print everything clearly.
    const int    N = 8;
    const double h = 1.0 / static_cast<double>(N - 1);

    // Configuration: first-derivative, p = 1, diagonal-norm classical family.
    Sbp1DConfig cfg;
    cfg.degree = 1;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;

    SbpOperator1D D = makeSbp1D(cfg, N, h);

    // ------------------------------------------------------------------
    // 1) Print and check the diagonal norm H.
    //    For the classical p = 1 diagonal-norm SBP operator on [0,1],
    //    we expect trapezoidal weights:
    //
    //      H_0 = h/2, H_{N-1} = h/2, H_i = h for 0 < i < N-1.
    // ------------------------------------------------------------------
    std::cout << "\nH diagonal entries (H_i / h):\n";
    for (int i = 0; i < N; ++i) {
        double Hi_over_h = D.H[i] / h;
        std::cout << "  i = " << i
                  << ", H[i] = " << std::setprecision(8) << std::scientific << D.H[i]
                  << ", H[i]/h = " << std::setprecision(4) << Hi_over_h
                  << "\n";
    }

    // Compute a simple measure of how close we are to the ideal trapezoidal rule.
    double max_H_error = 0.0;
    for (int i = 0; i < N; ++i) {
        double H_ref = ((i == 0) || (i == N - 1)) ? 0.5 * h : h;
        max_H_error = std::max(max_H_error, std::fabs(D.H[i] - H_ref));
    }
    std::cout << "\nMax deviation of H from trapezoidal rule: "
              << std::setprecision(6) << std::scientific << max_H_error << "\n";

    // ------------------------------------------------------------------
    // 2) Reconstruct Q = H * D1 via column-wise action of D1 on basis vectors.
    //
    //    D1 is the first-derivative operator (1D difference operator); we do not
    //    store its matrix explicitly, only an apply() routine.  To build Q, we:
    //
    //      - For each column j:
    //          * form e_j (j-th basis vector),
    //          * compute w = D1 e_j,
    //          * set Q_{ij} = H_i * w_i.
    //
    //    The SBP identity we want to check is:
    //
    //      Q + Q^T = E,
    //
    //    where E = diag(-1, 0, ..., 0, 1).
    // ------------------------------------------------------------------
    std::vector<double> Q(N * N, 0.0);

    std::vector<double> e(N, 0.0);
    std::vector<double> w(N, 0.0);

    for (int j = 0; j < N; ++j) {
        // e_j
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;

        // w = D1 * e_j
        D.apply(e, w);

        // Q_{ij} = H_i * w_i
        for (int i = 0; i < N; ++i) {
            Q[i * N + j] = D.H[i] * w[i];
        }
    }

    // ------------------------------------------------------------------
    // 3) Form S = Q + Q^T - E and report max |S_ij|.
    // ------------------------------------------------------------------
    std::vector<double> S(N * N, 0.0);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double q_ij = Q[i * N + j];
            double q_ji = Q[j * N + i];

            double E_ij = 0.0;
            if (i == 0 && j == 0) {
                E_ij = -1.0;
            } else if (i == N - 1 && j == N - 1) {
                E_ij = 1.0;
            }

            S[i * N + j] = q_ij + q_ji - E_ij;
        }
    }

    double max_S_abs = 0.0;
    for (double val : S) {
        max_S_abs = std::max(max_S_abs, std::fabs(val));
    }

    std::cout << "\nMax absolute entry of (Q + Q^T - E): "
              << std::setprecision(6) << std::scientific << max_S_abs << "\n";

    std::cout << "\nIf max_S_abs is near machine precision, the discrete SBP\n"
              << "identity H D1 + (H D1)^T ≈ E holds for this operator.\n";

    return 0;
}
