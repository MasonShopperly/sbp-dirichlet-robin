#pragma once

#include <vector>

namespace sbplab {

// Kind of derivative the SBP operator approximates.
enum class DerivativeKind {
    First,
    Second
};

// Family of SBP operator. For now we only support classical diagonal-norm
// finite-difference SBP operators on a uniform grid.
enum class OperatorFamily {
    DiagonalFDClassical
};

// Configuration for a 1D SBP operator on a uniform grid.
struct Sbp1DConfig {
    int            degree  = 1;                     // polynomial degree of accuracy in the interior
    DerivativeKind kind    = DerivativeKind::First; // first or second derivative
    OperatorFamily family  = OperatorFamily::DiagonalFDClassical;
};

// 1D SBP operator on a uniform grid.
//
// This struct bundles:
//  - configuration (kind, degree, family),
//  - grid information (N, h),
//  - diagonal norm H (entries H[i]).
//
// The apply() method computes D u, where D is the SBP derivative operator
// (first or second, depending on cfg.kind).
struct SbpOperator1D {
    Sbp1DConfig         cfg;
    int                 N   = 0;   // number of grid points
    double              h   = 0.0; // grid spacing
    std::vector<double> H;         // diagonal norm entries (size N)

    // Apply the SBP operator to u, writing result into Du.
    // - For DerivativeKind::First with degree = 1 and OperatorFamily::DiagonalFDClassical:
    //   - Non-periodic, diagonal norm with H_0 = h/2, H_i = h for 0 < i < N-1, H_{N-1} = h/2.
    //   - Standard forward/centered/backward difference pattern.
    //
    // - For DerivativeKind::Second with degree = 1 and OperatorFamily::DiagonalFDClassical:
    //   - Periodic, diagonal norm H_i = h for all i.
    //   - Standard 3-point periodic second derivative:
    //       (u_{i+1} - 2 u_i + u_{i-1}) / h^2
    //
    // In both cases, only a restricted configuration is currently supported and
    // other choices will throw at runtime.
    void apply(const std::vector<double>& u,
               std::vector<double>&       Du) const;
};

// Construct a 1D SBP operator for the given configuration and grid.
//
// For now, only the following cases are supported:
//
//  - cfg.kind == First, cfg.degree == 1, cfg.family == DiagonalFDClassical:
//      * 1D diagonal-norm SBP D1 on [0,1] with boundary closures.
//      * H_0 = h/2, H_i = h (0 < i < N-1), H_{N-1} = h/2.
//
//  - cfg.kind == Second, cfg.degree == 1, cfg.family == DiagonalFDClassical:
//      * 1D periodic second-derivative operator on [0,1) with H_i = h.
//      * D2 uses a 3-point periodic stencil.
//
// These choices are sufficient for:
//  - verifying SBP-like behavior of D1 and D2,
//  - using D2 in periodic diffusion test problems.
//
// More general SBP D2 operators with boundaries and explicit compatibility
// conditions can be added later in a consistent way.
SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int                N,
                        double             h);

} // namespace sbplab
