#pragma once
#include <vector>

namespace sbplab {

// What kind of derivative we’re asking for (we'll start with First only)
enum class DerivativeKind {
    First,
    // SecondCompatible, // TODO: viscous / diffusion operator
    // SecondWide        // TODO: D1(D1 u) style, if needed
};

// Which SBP family (start with diagonal-norm FD)
enum class OperatorFamily {
    DiagonalFDClassical,
    // NarrowStencilGSBP, // TODO: Worku-style later
};

// Configuration for a 1D SBP operator
struct Sbp1DConfig {
    int            degree = 1;                     // p: 1,2,...
    DerivativeKind kind   = DerivativeKind::First;
    OperatorFamily family = OperatorFamily::DiagonalFDClassical;
};

// 1D SBP operator (host-side, CPU representation)
struct SbpOperator1D {
    Sbp1DConfig         cfg;
    int                 N   = 0;       // number of nodes
    double              h   = 0.0;     // grid spacing
    std::vector<double> H;             // diagonal norm (size N)

    // For now, this will be a placeholder. Later it will apply D*u.
    void apply(const std::vector<double>& u,
               std::vector<double>& Du) const;
};

// Factory: build an SBP operator for given config/grid
SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int N, double h);

} // namespace sbplab
