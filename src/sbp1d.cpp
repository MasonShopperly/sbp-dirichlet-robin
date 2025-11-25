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
    // First derivative, p = 1, diagonal-norm classical FD with boundary closures
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::First) {
        if (cfg.degree != 1 || cfg.family != OperatorFamily::DiagonalFDClassical) {
            throw std::runtime_error("SbpOperator1D::apply: only degree=1, "
                                     "DiagonalFDClassical, First derivative supported");
        }

        const double inv_h = 1.0 / h;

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

    // ------------------------------------------------------------------------
    // Second derivative, p = 1, diagonal-norm, periodic stencil
    //
    // We implement a simple second-order periodic Laplacian:
    //   (D2 u)_i = (u_{i+1} - 2 u_i + u_{i-1}) / h^2
    // with periodic wrap i = 0 <-> N-1. The corresponding H is chosen as H_i = h.
    // ------------------------------------------------------------------------
    if (cfg.kind == DerivativeKind::Second) {
        if (cfg.degree != 1 || cfg.family != OperatorFamily::DiagonalFDClassical) {
            throw std::runtime_error("SbpOperator1D::apply: only degree=1, "
                                     "DiagonalFDClassical, Second derivative supported");
        }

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

    if (cfg.kind == DerivativeKind::First) {
        // Diagonal-norm SBP D1, p = 1, on [0,1] with boundary nodes included.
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

    if (cfg.kind == DerivativeKind::Second) {
        // Periodic second derivative on [0,1) with N points:
        // H_i = h for all i (no special boundary nodes).
        op.H.assign(N, h);
        return op;
    }

    throw std::runtime_error("makeSbp1D: unsupported DerivativeKind");
}

} // namespace sbplab
