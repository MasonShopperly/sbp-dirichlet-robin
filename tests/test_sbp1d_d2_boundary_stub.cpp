#include "sbplab/sbp1d.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }

double u_sine(double x)
{
    return std::sin(2.0 * pi() * x);
}

double u_sine_xx(double x)
{
    return -std::pow(2.0 * pi(), 2) * std::sin(2.0 * pi() * x);
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d_d2_boundary_stub: non-periodic p=1 SBP D2 on [0,1]\n"
              << "  - diagonal trapezoidal H\n"
              << "  - D2 built via D2 = -H^{-1} D1^T H D1\n\n";

    // ------------------------------------------------------------------
    // 1) Check that H matches the trapezoidal rule on [0,1]:
    //
    //    H_0 = H_{N-1} = h/2,   H_i = h for 0 < i < N-1.
    // ------------------------------------------------------------------
    {
        const int    N = 8;
        const double h = 1.0 / static_cast<double>(N - 1);

        Sbp1DConfig cfg;
        cfg.degree    = 1;
        cfg.kind      = DerivativeKind::Second;
        cfg.family    = OperatorFamily::DiagonalFDClassical;
        cfg.d2_domain = SbpD2Domain::Dirichlet01;

        SbpOperator1D D = makeSbp1D(cfg, N, h);

        double max_H_error = 0.0;

        std::cout << "Diagonal norm H (H_i / h) for N = " << N << ":\n";
        for (int i = 0; i < N; ++i) {
            const double Hi_over_h = D.H[i] / h;
            const double H_ref     = ((i == 0) || (i == N - 1)) ? 0.5 * h : h;
            max_H_error            = std::max(max_H_error, std::fabs(D.H[i] - H_ref));

            std::cout << "  i = " << i
                      << ", H[i] = " << std::setprecision(8) << std::scientific << D.H[i]
                      << ", H[i]/h = " << std::setprecision(4) << Hi_over_h
                      << "\n";
        }

        std::cout << "\nMax deviation of H from trapezoidal rule: "
                  << std::setprecision(6) << std::scientific << max_H_error << "\n\n";

        if (max_H_error > 1e-14) {
            std::cerr << "ERROR: H does not match trapezoidal rule within tolerance.\n";
            return 1;
        }
    }

    // ------------------------------------------------------------------
    // 2) Convergence test: u(x) = sin(2 pi x), u_xx = -(2 pi)^2 sin(2 pi x).
    //
    // We expect approx. 2nd-order convergence in the H-norm.
    // ------------------------------------------------------------------
    {
        std::cout << "Convergence test: u(x) = sin(2 pi x) on [0,1]\n";
        std::cout << "Expected behaviour: H-norm error ~ O(h^2)\n\n";

        std::vector<int>    Ns   = {17, 33, 65, 129};
        std::vector<double> hs;
        std::vector<double> errs;

        for (int k = 0; k < static_cast<int>(Ns.size()); ++k) {
            const int    N = Ns[k];
            const double h = 1.0 / static_cast<double>(N - 1);

            hs.push_back(h);

            Sbp1DConfig cfg;
            cfg.degree    = 1;
            cfg.kind      = DerivativeKind::Second;
            cfg.family    = OperatorFamily::DiagonalFDClassical;
            cfg.d2_domain = SbpD2Domain::Dirichlet01;

            SbpOperator1D D = makeSbp1D(cfg, N, h);

            std::vector<double> x(N), u(N), uxx_exact(N), Du(N);
            for (int i = 0; i < N; ++i) {
                x[i]         = i * h;
                u[i]         = u_sine(x[i]);
                uxx_exact[i] = u_sine_xx(x[i]);
            }

            D.apply(u, Du);

            double err2 = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = Du[i] - uxx_exact[i];
                err2 += D.H[i] * e * e;
            }

            const double err = std::sqrt(err2);
            errs.push_back(err);
        }

        std::cout << "N, h, ||D2 u - u_xx||_H, observed order\n";

        for (int k = 0; k < static_cast<int>(Ns.size()); ++k) {
            double p = std::nan("");
            if (k > 0) {
                const double r = errs[k - 1] / errs[k];
                p = std::log(r) / std::log(2.0);
            }

            std::cout << "N = " << std::setw(4) << Ns[k]
                      << ", h = " << std::setprecision(7) << std::scientific << hs[k]
                      << ", ||e||_H = " << std::setprecision(7) << std::scientific << errs[k];

            if (k == 0) {
                std::cout << ", p =   ---";
            } else {
                std::cout << ", p = " << std::setprecision(4) << std::fixed << p;
            }
            std::cout << "\n";
        }

        std::cout << "\n";
    }

    // ------------------------------------------------------------------
    // 3) SBP structure check:
    //
    // For N = 8, we reconstruct:
    //
    //   HD2 = diag(H) * D2
    //   M   = D1^T H D1   (with p=1 SBP D1)
    //
    // and verify that HD2 + M ≈ 0 (i.e. HD2 + D1^T H D1 ≈ 0) and that
    // M is symmetric positive semi-definite.
    // ------------------------------------------------------------------
    {
        const int    N = 8;
        const double h = 1.0 / static_cast<double>(N - 1);

        Sbp1DConfig cfg;
        cfg.degree    = 1;
        cfg.kind      = DerivativeKind::Second;
        cfg.family    = OperatorFamily::DiagonalFDClassical;
        cfg.d2_domain = SbpD2Domain::Dirichlet01;

        SbpOperator1D D2_op = makeSbp1D(cfg, N, h);

        if (static_cast<int>(D2_op.D2_dense.size()) != N * N) {
            std::cerr << "ERROR: D2_dense has unexpected size; expected N*N.\n";
            return 1;
        }

        // Build p=1 SBP D1 as a dense matrix (consistent with makeSbp1D).
        const double inv_h = 1.0 / h;
        std::vector<double> D1_dense(N * N, 0.0);

        // Row 0: forward difference
        D1_dense[0 * N + 0] = -inv_h;
        D1_dense[0 * N + 1] =  inv_h;

        // Interior: centered difference
        for (int i = 1; i <= N - 2; ++i) {
            D1_dense[i * N + (i - 1)] = -0.5 * inv_h;
            D1_dense[i * N + (i + 1)] =  0.5 * inv_h;
        }

        // Row N-1: backward difference
        D1_dense[(N - 1) * N + (N - 2)] = -inv_h;
        D1_dense[(N - 1) * N + (N - 1)] =  inv_h;

        // HD2 = diag(H) * D2
        std::vector<double> HD2(N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            const double Hi         = D2_op.H[i];
            const int    row_offset = i * N;
            for (int j = 0; j < N; ++j) {
                HD2[row_offset + j] = Hi * D2_op.D2_dense[row_offset + j];
            }
        }

        // Q = H D1
        std::vector<double> Q(N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            const double Hi         = D2_op.H[i];
            const int    row_offset = i * N;
            for (int j = 0; j < N; ++j) {
                Q[row_offset + j] = Hi * D1_dense[row_offset + j];
            }
        }

        // M = D1^T H D1 = D1^T Q
        std::vector<double> M(N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double sum = 0.0;
                for (int k = 0; k < N; ++k) {
                    sum += D1_dense[k * N + i] * Q[k * N + j];
                }
                M[i * N + j] = sum;
            }
        }

        // Check symmetry of M and positivity of v^T M v for a few test vectors.
        double max_sym_diff = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                const double diff = std::fabs(M[i * N + j] - M[j * N + i]);
                max_sym_diff      = std::max(max_sym_diff, diff);
            }
        }

        std::cout << "Max asymmetry of M = D1^T H D1: "
                  << std::setprecision(6) << std::scientific << max_sym_diff << "\n";

        auto quad_form = [&](const std::vector<double>& v) {
            double val = 0.0;
            for (int i = 0; i < N; ++i) {
                double row_sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    row_sum += M[i * N + j] * v[j];
                }
                val += v[i] * row_sum;
            }
            return val;
        };

        std::vector<double> v1(N, 0.0), v2(N, 0.0), v3(N, 0.0);
        for (int i = 0; i < N; ++i) {
            const double x = static_cast<double>(i) * h;
            v1[i] = std::sin(pi() * x);
            v2[i] = std::cos(pi() * x);
            v3[i] = (i == 0 || i == N - 1) ? 0.0 : 1.0; // interior-only vector
        }

        const double q1 = quad_form(v1);
        const double q2 = quad_form(v2);
        const double q3 = quad_form(v3);

        std::cout << "Quadratic forms v^T M v for test vectors:\n"
                  << "  q1 (sin(pi x)) = " << std::setprecision(6) << std::scientific << q1 << "\n"
                  << "  q2 (cos(pi x)) = " << std::setprecision(6) << std::scientific << q2 << "\n"
                  << "  q3 (interior)  = " << std::setprecision(6) << std::scientific << q3 << "\n\n";

        // HD2 + M should be (numerically) ~ 0.
        double max_HD2_plus_M = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                const double val = HD2[i * N + j] + M[i * N + j];
                max_HD2_plus_M   = std::max(max_HD2_plus_M, std::fabs(val));
            }
        }

        std::cout << "Max |HD2 + D1^T H D1| entry: "
                  << std::setprecision(6) << std::scientific << max_HD2_plus_M << "\n\n";

        if (max_sym_diff > 1e-12) {
            std::cerr << "ERROR: M is not symmetric within tolerance.\n";
            return 1;
        }

        if (q1 < -1e-10 || q2 < -1e-10 || q3 < -1e-10) {
            std::cerr << "ERROR: M appears not to be positive semi-definite "
                      << "(negative quadratic form detected).\n";
            return 1;
        }

        if (max_HD2_plus_M > 1e-10) {
            std::cerr << "ERROR: HD2 + D1^T H D1 is not close to zero; "
                      << "incompatible D2 construction.\n";
            return 1;
        }

        std::cout << "OK: HD2 + D1^T H D1 ≈ 0 and M is symmetric PSD; "
                  << "D2 = -H^{-1} D1^T H D1 is a compatible SBP second derivative.\n\n";
    }

    std::cout << "test_sbp1d_d2_boundary_stub: all checks passed.\n";
    return 0;
}
