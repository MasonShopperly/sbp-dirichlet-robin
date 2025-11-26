#include "sbplab/sbp1d.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using sbplab::DerivativeKind;
using sbplab::OperatorFamily;
using sbplab::Sbp1DConfig;
using sbplab::SbpOperator1D;
using std::cout;

int main()
{
    cout << "test_sbp1d_p2_structure: p=2 diagonal-norm SBP D1 on [0,1]\n\n";

    // Use a modest N so that we see both closure and interior behaviour.
    const int    N = 17;
    const double h = 1.0 / (N - 1);

    Sbp1DConfig cfg;
    cfg.kind   = DerivativeKind::First;
    cfg.family = OperatorFamily::DiagonalFDClassical;
    cfg.degree = 2;

    SbpOperator1D op = sbplab::makeSbp1D(cfg, N, h);

    cout << "Grid: N = " << N << ", h = " << h << "\n\n";

    // Print H_i / h to confirm the diagonal norm visually.
    cout << "H diagonal entries (H_i / h):\n";
    for (int i = 0; i < N; ++i) {
        double Hi_over_h = op.H[i] / h;
        cout << "  i = " << std::setw(2) << i
             << ", H[i] = " << std::scientific << std::setprecision(8) << op.H[i]
             << ", H[i]/h = " << std::fixed << std::setprecision(6) << Hi_over_h
             << "\n";
    }
    cout << "\n";

    // ------------------------------------------------------------------
    // Reconstruct Q = H D1 by applying D1 to basis vectors e_j.
    //
    // For each column j of D:
    //   - set u = e_j,
    //   - compute Du = D e_j,
    //   - then Q_{ij} = H_i * D_{ij} = H_i * (Du_i).
    // ------------------------------------------------------------------
    std::vector<std::vector<double>> Q(N, std::vector<double>(N, 0.0));

    std::vector<double> u(N, 0.0);
    std::vector<double> Du(N, 0.0);

    for (int j = 0; j < N; ++j) {
        // Set u = e_j
        std::fill(u.begin(), u.end(), 0.0);
        u[j] = 1.0;

        // Apply D1
        op.apply(u, Du);

        // Fill column j of Q: Q_{ij} = H_i * D_{ij}
        for (int i = 0; i < N; ++i) {
            Q[i][j] = op.H[i] * Du[i];
        }
    }

    // ------------------------------------------------------------------
    // Form S = Q + Q^T - E and measure max |S_ij|.
    // E = diag(-1, 0, ..., 0, 1).
    // ------------------------------------------------------------------
    double max_S_abs = 0.0;

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double Eij = 0.0;
            if (i == 0 && j == 0) {
                Eij = -1.0;
            } else if (i == N - 1 && j == N - 1) {
                Eij = 1.0;
            }

            double Sij = Q[i][j] + Q[j][i] - Eij;
            double a   = std::fabs(Sij);
            if (a > max_S_abs) {
                max_S_abs = a;
            }
        }
    }

    cout << "Max absolute entry of (Q + Q^T - E): "
         << std::scientific << std::setprecision(6) << max_S_abs << "\n\n";

    cout << "If max_S_abs is near machine precision, the discrete SBP\n"
            "identity H D1 + (H D1)^T ≈ E holds for this p=2 operator.\n";

    return 0;
}
