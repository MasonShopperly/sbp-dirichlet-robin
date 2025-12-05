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
    // In this setting we will eventually provide a boundary-compatible SBP
    // second derivative D2 that works together with the diagonal norm H used
    // for the first-derivative operator (trapezoidal rule for p = 1, 2–4 norm
    // for p = 2).
    //
    // As of the current implementation, requesting a Second-derivative
    // operator with d2_domain = Dirichlet01 will construct an H consistent
    // with the p = 1 trapezoidal norm, but SbpOperator1D::apply() will throw
    // with a clear "not yet implemented" runtime_error instead of silently
    // falling back to a periodic stencil.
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
    //       * planned non-periodic D2 on [0,1] with Dirichlet boundaries.
    //         makeSbp1D will construct a trapezoidal H (H_0 = H_{N-1} = h/2,
    //         H_i = h for interior nodes), but apply() currently throws with
    //         a clear message until the boundary-compatible D2 is implemented.
    //
    // For kind == DerivativeKind::First this flag is currently ignored.
    SbpD2Domain   d2_domain = SbpD2Domain::Periodic;
};

// 1D SBP operator on a uniform grid.
//
// This struct bundles:
//  - configuration (kind, degree, family, domain),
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
    //      * cfg.d2_domain = SbpD2Domain::Periodic:
    //            Periodic 3-point Laplacian on [0,1) with H_i = h.
    //
    //      * cfg.d2_domain = SbpD2Domain::Dirichlet01:
    //            (planned) non-periodic D2 on [0,1] with Dirichlet boundaries.
    //            H is constructed as a trapezoidal norm (H_0 = H_{N-1} = h/2,
    //            H_i = h otherwise), but apply() currently throws with a clear
    //            runtime_error to avoid silent fallbacks.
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
//            (in progress) non-periodic D2 on [0,1] with trapezoidal H;
//            apply() is not yet implemented and will throw.
//
// These choices are sufficient for:
//  - verifying SBP-like behavior of D1 and D2,
//  - using D2 in periodic diffusion test problems,
//  - beginning to explore higher-order SBP operators (p=2) in a controlled way,
//  - and scaffolding a boundary-compatible D2 on [0,1] for SBP–SAT diffusion.
SbpOperator1D makeSbp1D(const Sbp1DConfig& cfg,
                        int                N,
                        double             h);

} // namespace sbplab

