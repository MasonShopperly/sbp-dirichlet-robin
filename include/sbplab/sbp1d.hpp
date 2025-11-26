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
    // Polynomial degree of accuracy in the interior:
    //   - degree = 1: 2nd-order interior (our p=1 operator)
    //   - degree = 2: 4th-order interior, p=2 diagonal-norm SBP
    int            degree  = 1;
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
    //
    // Currently supported configurations:
    //
    //  - kind = First, family = DiagonalFDClassical:
    //      * degree = 1: p=1 diagonal-norm SBP D1 on [0,1] with boundary closures.
    //        H_0 = h/2, H_i = h for 0 < i < N-1, H_{N-1} = h/2
    //        (forward / centred / backward differences).
    //
    //      * degree = 2: p=2 diagonal-norm SBP D1 on [0,1], with 4th-order
    //        interior stencil and classical diagonal norm (H_0 = 17/48 h, etc.).
    //
    //  - kind = Second, degree = 1, family = DiagonalFDClassical:
    //      * Periodic 3-point Laplacian on [0,1) with H_i = h.
    //
    // Other combinations currently throw at runtime.
    void apply(const std::vector<double>& u,
               std::vector<double>&       Du) const;
};

// Construct a 1D SBP operator for the given configuration and grid.
//
// Supported cases:
//
//  - kind = First, family = DiagonalFDClassical:
//      * degree = 1: p=1 diagonal-norm SBP D1 on [0,1].
//      * degree = 2: p=2 diagonal-norm SBP D1 on [0,1] with 4th-order interior.
//
//  - kind = Second, degree = 1, family = DiagonalFDClassical:
//      * Periodic 3-point Laplacian on [0,1) with H_i = h.
//
// These choices are sufficient for:
//  - verifying SBP-like behavior of D1 and D2,
//  - using D2 in periodic diffusion test problems,
//  - beginning to explore higher-order SBP operators (p=2) in a controlled way.
SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int                N,
                        double             h);

} // namespace sbplab
