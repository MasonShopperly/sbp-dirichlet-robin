#include "sbplab/sbp1d.hpp"
#include <stdexcept>

namespace sbplab {

void SbpOperator1D::apply(const std::vector<double>& u,
                          std::vector<double>&       Du) const
{
    if (static_cast<int>(u.size()) != N) {
        throw std::runtime_error("SbpOperator1D::apply: input size mismatch");
    }

    Du.resize(N);

    if (N == 0) {
        return;
    }

    // Handle trivial N == 1 case: derivative or second derivative is 0 by convention.
    if (N == 1) {
        Du[0] = 0.0;
        return;
    }

    // ------------------------------------------------------------------------
    // First derivative, diagonal-norm classical FD SBP (p = 1 or p = 2)
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::First) {
        if (cfg.family != OperatorFamily::DiagonalFDClassical) {
            throw std::runtime_error("SbpOperator1D::apply: unsupported OperatorFamily "
                                     "for First derivative");
        }

        const double inv_h = 1.0 / h;

        // ------------------------------
        // p = 1: simple 2nd-order SBP D1
        // ------------------------------
        if (cfg.degree == 1) {
            // Left boundary: forward difference
            Du[0] = (-u[0] + u[1]) * inv_h;

            // Interior: centered difference
            for (int i = 1; i <= N - 2; ++i) {
                Du[i] = (u[i + 1] - u[i - 1]) * 0.5 * inv_h;
            }

            // Right boundary: backward difference
            Du[N - 1] = (-u[N - 2] + u[N - 1]) * inv_h;

            return;
        }

        // ------------------------------
        // p = 2: classical 2-4 diagonal-norm SBP D1
        // ------------------------------
        if (cfg.degree == 2) {
            if (N < 8) {
                throw std::runtime_error("SbpOperator1D::apply (First, p=2): "
                                         "N must be >= 8 for the 2-4 SBP operator");
            }

            // Left boundary closures (rows 0..3)
            // (D u)_0 = ( -24/17 u_0 + 59/34 u_1 - 4/17 u_2 - 3/34 u_3 ) / h
            Du[0] = (-24.0 / 17.0 * u[0]
                     + 59.0 / 34.0 * u[1]
                     -  4.0 / 17.0 * u[2]
                     -  3.0 / 34.0 * u[3]) * inv_h;

            // (D u)_1 = ( -1/2 u_0 + 1/2 u_2 ) / h
            Du[1] = (-0.5 * u[0]
                     + 0.5 * u[2]) * inv_h;

            // (D u)_2 = ( 4/43 u_0 - 59/86 u_1 + 59/86 u_3 - 4/43 u_4 ) / h
            Du[2] = (  4.0 / 43.0 * u[0]
                     - 59.0 / 86.0 * u[1]
                     + 59.0 / 86.0 * u[3]
                     -  4.0 / 43.0 * u[4]) * inv_h;

            // (D u)_3 = ( 3/98 u_0 - 59/98 u_2 + 32/49 u_4 - 4/49 u_5 ) / h
            Du[3] = (  3.0 / 98.0 * u[0]
                     - 59.0 / 98.0 * u[2]
                     + 32.0 / 49.0 * u[4]
                     -  4.0 / 49.0 * u[5]) * inv_h;

            // Interior rows: 4th-order centred stencil
            // (D u)_i = ( 1/12 u_{i-2} - 8/12 u_{i-1} + 8/12 u_{i+1} - 1/12 u_{i+2} ) / h
            for (int i = 4; i <= N - 5; ++i) {
                Du[i] = (  1.0 / 12.0 * u[i - 2]
                         -  8.0 / 12.0 * u[i - 1]
                         +  8.0 / 12.0 * u[i + 1]
                         -  1.0 / 12.0 * u[i + 2]) * inv_h;
            }

            // Right boundary closures (rows N-4..N-1), obtained by symmetry
            // and sign flip from the left rows.
            const int Nm1 = N - 1;

            // Row N-1: mirror of row 0 with sign flip
            // (D u)_{N-1} = ( 24/17 u_{N-1} - 59/34 u_{N-2} + 4/17 u_{N-3} + 3/34 u_{N-4} ) / h
            Du[Nm1] = ( 24.0 / 17.0 * u[Nm1]
                       - 59.0 / 34.0 * u[Nm1 - 1]
                       +  4.0 / 17.0 * u[Nm1 - 2]
                       +  3.0 / 34.0 * u[Nm1 - 3]) * inv_h;

            // Row N-2: mirror of row 1 with sign flip
            // (D u)_{N-2} = ( -1/2 u_{N-3} + 1/2 u_{N-1} ) / h
            Du[Nm1 - 1] = (-0.5 * u[Nm1 - 2]
                           + 0.5 * u[Nm1]) * inv_h;

            // Row N-3: mirror of row 2 with sign flip
            // (D u)_{N-3} = ( -4/43 u_{N-1} + 59/86 u_{N-2}
            //                - 59/86 u_{N-4} + 4/43 u_{N-5} ) / h
            Du[Nm1 - 2] = ( -4.0 / 43.0 * u[Nm1]
                            + 59.0 / 86.0 * u[Nm1 - 1]
                            - 59.0 / 86.0 * u[Nm1 - 3]
                            +  4.0 / 43.0 * u[Nm1 - 4]) * inv_h;

            // Row N-4: mirror of row 3 with sign flip
            // (D u)_{N-4} = ( -3/98 u_{N-1} + 59/98 u_{N-3}
            //                - 32/49 u_{N-5} + 4/49 u_{N-6} ) / h
            Du[Nm1 - 3] = ( -3.0 / 98.0 * u[Nm1]
                            + 59.0 / 98.0 * u[Nm1 - 2]
                            - 32.0 / 49.0 * u[Nm1 - 4]
                            +  4.0 / 49.0 * u[Nm1 - 5]) * inv_h;

            return;
        }

        throw std::runtime_error("SbpOperator1D::apply (First): unsupported degree for "
                                 "DiagonalFDClassical family");
    }

    // ------------------------------------------------------------------------
    // Second derivative, p = 1, diagonal-norm.
    //
    // For cfg.d2_domain = SbpD2Domain::Periodic we implement a simple 2nd-order
    // periodic Laplacian:
    //
    //   (D2 u)_i = (u_{i+1} - 2 u_i + u_{i-1}) / h^2
    //
    // with periodic wrap i = 0 <-> N-1. The corresponding H is chosen as H_i = h.
    //
    // For cfg.d2_domain = SbpD2Domain::Dirichlet01 we implement a non-periodic
    // SBP second derivative on [0,1] with Dirichlet boundaries, constructed via
    //
    //   D2 = - H^{-1} D1^T H D1,
    //
    // where D1 is the p=1 SBP first derivative on [0,1] with trapezoidal H.
    // The resulting D2 is stored as a dense matrix in D2_dense.
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::Second) {
        if (cfg.family != OperatorFamily::DiagonalFDClassical || cfg.degree != 1) {
            throw std::runtime_error("SbpOperator1D::apply: only degree=1, "
                                     "DiagonalFDClassical supported for Second derivative");
        }

        if (cfg.d2_domain == SbpD2Domain::Periodic) {
            if (N < 3) {
                throw std::runtime_error("SbpOperator1D::apply (Second): N must be >= 3"
                                         " for the periodic 3-point stencil");
            }

            const double inv_h2 = 1.0 / (h * h);

            for (int i = 0; i < N; ++i) {
                int im = (i == 0)     ? (N - 1) : (i - 1);
                int ip = (i == N - 1) ? 0       : (i + 1);
                Du[i] = (u[ip] - 2.0 * u[i] + u[im]) * inv_h2;
            }

            return;
        }

        if (cfg.d2_domain == SbpD2Domain::Dirichlet01) {
            if (D2_dense.empty()) {
                throw std::runtime_error(
                    "SbpOperator1D::apply (Second, Dirichlet01): "
                    "D2_dense is empty; makeSbp1D must build D2 via "
                    "D2 = - H^{-1} D1^T H D1"
                );
            }

            // Dense matrix-vector multiply: Du = D2 * u
            for (int i = 0; i < N; ++i) {
                double sum = 0.0;
                const int row_offset = i * N;
                for (int j = 0; j < N; ++j) {
                    sum += D2_dense[row_offset + j] * u[j];
                }
                Du[i] = sum;
            }

            return;
        }

        throw std::runtime_error("SbpOperator1D::apply (Second): unsupported SbpD2Domain");
    }

    throw std::runtime_error("SbpOperator1D::apply: unsupported DerivativeKind");
}

SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int                N,
                        double             h)
{
    if (N <= 0) {
        throw std::runtime_error("makeSbp1D: N must be > 0");
    }
    if (h <= 0.0) {
        throw std::runtime_error("makeSbp1D: h must be > 0");
    }

    SbpOperator1D op;
    op.cfg = cfg;
    op.N   = N;
    op.h   = h;

    op.H.clear();
    op.H.reserve(N);
    op.D2_dense.clear();

    // ------------------------------------------------------------------------
    // First derivative SBP norms (p = 1 or p = 2)
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::First) {
        if (cfg.family != OperatorFamily::DiagonalFDClassical) {
            throw std::runtime_error("makeSbp1D (First): unsupported OperatorFamily");
        }

        // p = 1: simple trapezoidal H
        if (cfg.degree == 1) {
            // H_0 = h/2, H_i = h (interior), H_{N-1} = h/2.
            op.H.assign(N, h);
            if (N == 1) {
                op.H[0] = h;
            } else {
                op.H[0]     = 0.5 * h;
                op.H[N - 1] = 0.5 * h;
            }
            return op;
        }

        // p = 2: classical 2-4 diagonal-norm H
        if (cfg.degree == 2) {
            if (N < 8) {
                throw std::runtime_error("makeSbp1D (First, p=2): N must be >= 8");
            }

            // Start with interior H_i = h.
            op.H.assign(N, h);

            // Left boundary:
            // H_0 = (17/48) h, H_1 = (59/48) h, H_2 = (43/48) h, H_3 = (49/48) h
            op.H[0] = (17.0 / 48.0) * h;
            op.H[1] = (59.0 / 48.0) * h;
            op.H[2] = (43.0 / 48.0) * h;
            op.H[3] = (49.0 / 48.0) * h;

            // Right boundary (symmetric):
            // H_{N-4} = (49/48) h, H_{N-3} = (43/48) h,
            // H_{N-2} = (59/48) h, H_{N-1} = (17/48) h
            op.H[N - 4] = (49.0 / 48.0) * h;
            op.H[N - 3] = (43.0 / 48.0) * h;
            op.H[N - 2] = (59.0 / 48.0) * h;
            op.H[N - 1] = (17.0 / 48.0) * h;

            return op;
        }

        throw std::runtime_error("makeSbp1D (First): unsupported degree");
    }

    // ------------------------------------------------------------------------
    // Second derivative, p = 1, diagonal-norm.
    //
    // For cfg.d2_domain = SbpD2Domain::Periodic we use a simple periodic
    // Laplacian with H_i = h.
    //
    // For cfg.d2_domain = SbpD2Domain::Dirichlet01 we construct a trapezoidal
    // norm consistent with the p = 1 first-derivative SBP operator on [0,1]
    // (H_0 = H_{N-1} = h/2, H_i = h for 0 < i < N-1), and then build a
    // compatible SBP second derivative
    //
    //    D2 = - H^{-1} D1^T H D1
    //
    // using the p = 1 SBP first derivative D1.
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::Second) {
        if (cfg.family != OperatorFamily::DiagonalFDClassical || cfg.degree != 1) {
            throw std::runtime_error("makeSbp1D (Second): only degree=1, "
                                     "DiagonalFDClassical supported");
        }

        if (cfg.d2_domain == SbpD2Domain::Periodic) {
            // Periodic second derivative on [0,1) with N points:
            // H_i = h for all i (no special boundary nodes).
            op.H.assign(N, h);
            return op;
        }

        if (cfg.d2_domain == SbpD2Domain::Dirichlet01) {
            // Non-periodic [0,1] domain with Dirichlet boundaries. Use the
            // trapezoidal norm consistent with the p = 1 SBP D1 operator.
            op.H.assign(N, h);
            if (N == 1) {
                op.H[0] = h;
            } else {
                op.H[0]     = 0.5 * h;
                op.H[N - 1] = 0.5 * h;
            }

            // ------------------------------------------------------------------
            // Build p = 1 SBP first derivative D1 as a dense matrix.
            //
            // This matches the implementation in SbpOperator1D::apply for
            // cfg.kind = First, degree = 1, family = DiagonalFDClassical:
            //
            //   - forward difference at i = 0,
            //   - centred difference in the interior,
            //   - backward difference at i = N-1.
            // ------------------------------------------------------------------
            const double inv_h = 1.0 / h;
            const int    NN    = N * N;

            std::vector<double> D1_dense(NN, 0.0);

            if (N == 1) {
                // Trivial case: D1 = 0, D2 = 0.
                op.D2_dense.assign(1, 0.0);
                return op;
            }

            // Row 0: forward difference
            D1_dense[0 * N + 0] = -inv_h;
            D1_dense[0 * N + 1] =  inv_h;

            // Interior: centred difference
            for (int i = 1; i <= N - 2; ++i) {
                D1_dense[i * N + (i - 1)] = -0.5 * inv_h;
                D1_dense[i * N + (i + 1)] =  0.5 * inv_h;
            }

            // Row N-1: backward difference
            D1_dense[(N - 1) * N + (N - 2)] = -inv_h;
            D1_dense[(N - 1) * N + (N - 1)] =  inv_h;

            // ------------------------------------------------------------------
            // Compute M = D1^T H D1.
            //
            // We form Q = H D1 (row scaling by H_i), then M = D1^T Q.
            // ------------------------------------------------------------------
            std::vector<double> Q(NN, 0.0);
            for (int i = 0; i < N; ++i) {
                const double Hi = op.H[i];
                const int    row_offset = i * N;
                for (int j = 0; j < N; ++j) {
                    Q[row_offset + j] = Hi * D1_dense[row_offset + j];
                }
            }

            std::vector<double> M(NN, 0.0);
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < N; ++k) {
                        // D1^T(i,k) = D1(k,i)
                        sum += D1_dense[k * N + i] * Q[k * N + j];
                    }
                    M[i * N + j] = sum;
                }
            }

            // ------------------------------------------------------------------
            // Compatible SBP second derivative:
            //
            //   H D2 + D1^T H D1 = 0
            //   => H D2 = -M
            //   => D2(i,j) = -M(i,j) / H(i)
            //
            // We store D2 as a dense matrix in row-major order.
            // ------------------------------------------------------------------
            op.D2_dense.assign(NN, 0.0);
            for (int i = 0; i < N; ++i) {
                const double invHi = 1.0 / op.H[i];
                const int    row_offset = i * N;
                for (int j = 0; j < N; ++j) {
                    op.D2_dense[row_offset + j] = -invHi * M[row_offset + j];
                }
            }

            return op;
        }

        throw std::runtime_error("makeSbp1D (Second): unsupported SbpD2Domain");
    }

    throw std::runtime_error("makeSbp1D: unsupported DerivativeKind");
}

} // namespace sbplab

