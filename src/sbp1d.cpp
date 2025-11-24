#include "sbplab/sbp1d.hpp"
#include <stdexcept>

namespace sbplab {

void SbpOperator1D::apply(const std::vector<double>& u,
                          std::vector<double>& Du) const
{
    if (static_cast<int>(u.size()) != N) {
        throw std::runtime_error("SbpOperator1D::apply: input size mismatch");
    }

    Du.resize(N);

    if (N == 0) {
        return;
    }
    if (N == 1) {
        Du[0] = 0.0;
        return;
    }

    // Only degree=1, first derivative is implemented for now
    if (cfg.degree != 1 || cfg.kind != DerivativeKind::First) {
        throw std::runtime_error("SbpOperator1D::apply: only degree=1, First derivative supported for now");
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
}

SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int N, double h)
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

    // Only diagonal-norm classical FD, p=1, first derivative for now.
    // Set H as the standard p=1 diagonal norm:
    // H_0 = h/2, H_i = h (interior), H_{N-1} = h/2
    op.H.assign(N, h);
    if (N == 1) {
        op.H[0] = h; // degenerate case
    } else {
        op.H[0]     = 0.5 * h;
        op.H[N - 1] = 0.5 * h;
    }

    return op;
}

} // namespace sbplab
