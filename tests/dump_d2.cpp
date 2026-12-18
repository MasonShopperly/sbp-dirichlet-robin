// Prints the p = 1 Dirichlet D2 that makeSbp1D builds, with its H and the D1
// it is meant to be compatible with, as exact hex floats (%a), so that
// tests/check_d2_exact.py can compare the C++ operator against exact rational
// arithmetic without any decimal rounding in between.
//
// Usage: dump_d2 N        (h = 1/(N-1), the convention of the D2 tests)
// Output lines: "H i v", "D1 i j v", "D2 i j v" (zero entries omitted), and
// "AX i v" / "AB i v": SbpOperator1D::apply of D2 to x_i = i h and to x(1-x), so the
// apply() path is exercised as well as the stored matrix.
#include "sbplab/sbp1d.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 2) { std::fprintf(stderr, "usage: dump_d2 N\n"); return 2; }
    const int    N = std::atoi(argv[1]);
    const double h = 1.0 / static_cast<double>(N - 1);
    using namespace sbplab;

    Sbp1DConfig c2;
    c2.degree = 1; c2.kind = DerivativeKind::Second;
    c2.family = OperatorFamily::DiagonalFDClassical; c2.d2_domain = SbpD2Domain::Dirichlet01;
    const SbpOperator1D D2 = makeSbp1D(c2, N, h);

    Sbp1DConfig c1;
    c1.degree = 1; c1.kind = DerivativeKind::First;
    c1.family = OperatorFamily::DiagonalFDClassical;
    const SbpOperator1D D1 = makeSbp1D(c1, N, h);

    for (int i = 0; i < N; ++i) std::printf("H %d %a\n", i, D2.H[i]);

    // D1 columns via apply(), the code path the rest of the suite verifies.
    std::vector<double> e(N), w(N);
    for (int j = 0; j < N; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;
        D1.apply(e, w);
        for (int i = 0; i < N; ++i) if (w[i] != 0.0) std::printf("D1 %d %d %a\n", i, j, w[i]);
    }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (D2.D2_dense[i * N + j] != 0.0) std::printf("D2 %d %d %a\n", i, j, D2.D2_dense[i * N + j]);

    std::vector<double> x(N), b(N), y(N);
    for (int i = 0; i < N; ++i) { x[i] = i * h; b[i] = x[i] * (1.0 - x[i]); }
    D2.apply(x, y);
    for (int i = 0; i < N; ++i) std::printf("AX %d %a\n", i, y[i]);
    D2.apply(b, y);
    for (int i = 0; i < N; ++i) std::printf("AB %d %a\n", i, y[i]);
    return 0;
}
