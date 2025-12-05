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

// Domain for second-derivative SBP operators.
//
// This flag is only meaningful when kind == DerivativeKind::Second. For
// first-derivative operators the domain is implicitly [0,1] with non-periodic
// boundaries.
enum class SbpD2Domain {
    // Periodic domain on [0,1) with wrap-around indices. This is the setting
    // used for the simple periodic Laplacian in the diffusion MMS tests and
    // the 2D Fourier-mode diffusion experiment.
    Periodic,

    // Non-periodic domain on [0,1] with Dirichlet boundaries at x = 0 and x = 1.
    //
    // In this setting we provide a boundary-compatible SBP second derivative
    // D2 constructed from the p = 1 first-derivative operator via the
    // "compatible" form
    //
    //    D2 = - H^{-1} D1^T H D1,
    //
    // with H the trapezoidal norm on [0,1]. This delivers a symmetric,
    // negative semi-definite operator that satisfies
    //
    //    H D2 + D1^T H D1 = 0,
    //
    // and is second-order accurate in the interior. The operator is stored as
    // a dense matrix (D2_dense) for clarity and to keep the algebra explicit.
    Dirichlet01
};

// Configuration for a 1D SBP operator on a uniform grid.
struct Sbp1DConfig {
    // Polynomial degree of accuracy in the interior:
    //   - degree = 1: 2nd-order interior (our p=1 operator)
    //   - degree = 2: 4th-order interior, p=2 diagonal-norm SBP
    int            degree  = 1;

    // Derivative kind: first or second derivative.
    DerivativeKind kind    = DerivativeKind::First;

    // SBP operator family (diagonal-norm finite-difference, classical).
    OperatorFamily family  = OperatorFamily::DiagonalFDClassical;

    // Domain flag for second-derivative operators.
    //
    // For kind == DerivativeKind::Second:
    //
    //   - d2_domain = SbpD2Domain::Periodic:
    //       * degree = 1: periodic 3-point Laplacian on [0,1) with H_i = h.
    //
    //   - d2_domain = SbpD2Domain::Dirichlet01:
    //       * non-periodic, Dirichlet [0,1] second derivative built via
    //         D2 = - H^{-1} D1^T H D1 using the p=1 SBP D1 and trapezoidal H.
    //         H_0 = H_{N-1} = h/2, H_i = h for interior nodes.
    //
    // For kind == DerivativeKind::First this flag is currently ignored.
    SbpD2Domain   d2_domain = SbpD2Domain::Periodic;
};

// 1D SBP operator on a uniform grid.
//
// This struct bundles:
//  - configuration (kind, degree, family, domain),
//  - grid information (N, h),
//  - diagonal norm H (entries H[i]),
//  - an optional dense second-derivative matrix D2_dense for certain configs.
//
// The apply() method computes D u, where D is the SBP derivative operator
// (first or second, depending on cfg.kind).
struct SbpOperator1D {
    Sbp1DConfig         cfg;
    int                 N   = 0;   // number of grid points
    double              h   = 0.0; // grid spacing
    std::vector<double> H;         // diagonal norm entries (size N)

    // Dense second-derivative matrix for non-periodic Dirichlet [0,1] D2.
    //
    // When cfg.kind == Second, cfg.degree == 1, family == DiagonalFDClassical
    // and cfg.d2_domain == Dirichlet01, makeSbp1D builds a dense matrix
    //
    //   D2_dense(i,j) = (D2)_{ij},
    //
    // stored in row-major order: D2_dense[i * N + j].
    //
    // For other configurations this vector is left empty and apply() uses
    // explicit stencils instead.
    std::vector<double> D2_dense;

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
    //      * cfg.d2_domain = SbpD2Domain::Periodic:
    //            Periodic 3-point Laplacian on [0,1) with H_i = h.
    //
    //      * cfg.d2_domain = SbpD2Domain::Dirichlet01:
    //            Non-periodic SBP second derivative on [0,1] with Dirichlet
    //            boundaries. D2 is stored as a dense matrix constructed via
    //            D2 = - H^{-1} D1^T H D1 using the p=1 SBP D1 and trapezoidal H.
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
//      * cfg.d2_domain = SbpD2Domain::Periodic:
//            Periodic 3-point Laplacian on [0,1) with H_i = h.
//      * cfg.d2_domain = SbpD2Domain::Dirichlet01:
//            Non-periodic SBP D2 on [0,1] with trapezoidal H, built via
//            D2 = - H^{-1} D1^T H D1.
//
// These choices are sufficient for:
//  - verifying SBP-like behavior of D1 and D2,
//  - using D2 in periodic and non-periodic diffusion test problems,
//  - beginning to explore higher-order SBP operators (p=2) in a controlled way,
//  - and providing a research-grade foundation for SBP–SAT diffusion.
SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int                N,
                        double             h);

} // namespace sbplab

