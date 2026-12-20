#include "sbplab/diffusion1d_sbp_sat.hpp"

#include <cmath>
#include <stdexcept>
#include <sstream>

namespace {

// Simple pi helper to avoid pulling in extra dependencies.
double pi()
{
    return 3.14159265358979323846;
}

// H-norm error using the SBP norm H from a second-derivative operator.
// This mirrors the style used in the 1D advection module, but is kept
// local to the diffusion SBP–SAT implementation.
double compute_H_error_diffusion(const std::vector<double>&      u_num,
                                 const sbplab::SbpOperator1D&    D2,
                                 const sbplab::Diffusion1DExact& prob,
                                 double                          t_final,
                                 double                          h)
{
    using std::size_t;

    const auto& H = D2.H;
    const size_t N = u_num.size();

    if (H.size() != N) {
        throw std::runtime_error(
            "compute_H_error_diffusion: size mismatch between u_num and H.");
    }

    if (!prob.u_exact) {
        // No exact solution provided: return 0 and leave it to the caller
        // to interpret.
        return 0.0;
    }

    double err2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double x  = static_cast<double>(i) * h;
        const double ue = prob.u_exact(x, t_final);
        const double e  = u_num[i] - ue;
        err2 += H[i] * e * e;
    }

    return std::sqrt(err2);
}

// Standard h-weighted L2 error on [0,1], mirroring the existing practice
// in SBPLab for periodic diffusion and advection.
double compute_L2_error_diffusion(const std::vector<double>&      u_num,
                                  const sbplab::Diffusion1DExact& prob,
                                  double                          t_final,
                                  double                          h)
{
    using std::size_t;

    const size_t N = u_num.size();

    if (!prob.u_exact) {
        return 0.0;
    }

    double err2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double x  = static_cast<double>(i) * h;
        const double ue = prob.u_exact(x, t_final);
        const double e  = u_num[i] - ue;
        err2 += e * e;
    }

    return std::sqrt(err2 * h);
}

} // unnamed namespace

namespace sbplab {

Diffusion1DExact make_diffusion1d_sine_exact(double nu)
{
    Diffusion1DExact exact;

    const double k      = 2.0 * pi();        // spatial wavenumber
    const double lambda = nu * k * k;        // decay rate lambda = nu (2 pi)^2

    exact.u0 = [k](double x) {
        return std::sin(k * x);
    };

    exact.u_exact = [k, lambda](double x, double t) {
        return std::exp(-lambda * t) * std::sin(k * x);
    };

    // Homogeneous Dirichlet data at x = 0 and x = 1.
    exact.gL = [k, lambda](double /*t*/) {
        // sin(k * 0) = 0
        return 0.0;
    };

    exact.gR = [k, lambda](double /*t*/) {
        // sin(k * 1) = sin(2 pi) = 0
        return 0.0;
    };

    return exact;
}

RhsFunc1D make_diffusion1d_sbp_sat_rhs(const Diffusion1DConfig& cfg,
                                       const SbpOperator1D&     D2,
                                       const Diffusion1DExact&  prob)
{
    // For now we target:
    //   - diagonal-norm, classical SBP family,
    //   - p = 1 (2nd-order interior),
    //   - second-derivative with Dirichlet–Dirichlet domain on [0,1].
    //
    // The operator D2 is assumed to be built such that
    //   H D2 = -D1^T H D1
    // (a "compatible" SBP second derivative), as in the current SBPLab
    // prototype for Dirichlet diffusion on [0,1]. This yields an energy
    // dissipation mechanism that mirrors
    //   d/dt (1/2 u^T H u) <= 0
    // for the homogeneous problem when tauL = tauR = 0.
    //
    // The SAT terms then weakly enforce Dirichlet boundary data via:
    //
    //   u_t = nu D2 u
    //         + H^{-1} tauL e_0 ( gL(t) - u_0(t) )
    //         + H^{-1} tauR e_{N-1} ( gR(t) - u_{N-1}(t) ),

    if (cfg.nu <= 0.0) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: diffusion coefficient nu must be > 0.");
    }

    if (D2.cfg.kind != DerivativeKind::Second) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: expected DerivativeKind::Second SBP operator.");
    }

    if (D2.cfg.family != OperatorFamily::DiagonalFDClassical) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: only DiagonalFDClassical family is supported for now.");
    }

    if (D2.cfg.degree != cfg.degree) {
        std::ostringstream oss;
        oss << "make_diffusion1d_sbp_sat_rhs: degree mismatch between cfg.degree ("
            << cfg.degree << ") and D2.cfg.degree (" << D2.cfg.degree << ").";
        throw std::runtime_error(oss.str());
    }

    // For now only p = 1 Dirichlet01 D2 is implemented.
    if (D2.cfg.degree != 1 || D2.cfg.d2_domain != SbpD2Domain::Dirichlet01) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: currently only p=1 SBP D2 with "
            "SbpD2Domain::Dirichlet01 is supported.");
    }

    const int N = D2.N;
    if (N <= 1) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: grid size N must be > 1.");
    }

    if (static_cast<int>(D2.H.size()) != N) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: size mismatch between H and N.");
    }

    // Precompute H^{-1} e_0 and H^{-1} e_{N-1} as dense vectors. This keeps
    // the RHS in the same style as the 1D advection SBP–SAT module.
    std::vector<double> Hinv_e0(N, 0.0);
    std::vector<double> Hinv_eN(N, 0.0);

    if (D2.H[0] == 0.0 || D2.H[static_cast<std::size_t>(N - 1)] == 0.0) {
        throw std::runtime_error(
            "make_diffusion1d_sbp_sat_rhs: zero diagonal entry in H.");
    }

    Hinv_e0[0]               = 1.0 / D2.H[0];
    Hinv_eN[static_cast<std::size_t>(N - 1)] =
        1.0 / D2.H[static_cast<std::size_t>(N - 1)];

    const double nu    = cfg.nu;
    const double tauL  = cfg.tauL;
    const double tauR  = cfg.tauR;
    const bool   useL  = (tauL != 0.0);
    const bool   useR  = (tauR != 0.0);

    if (cfg.sat == Diffusion1DConfig::Sat::Symmetric) {
        // u_t = nu H^{-1} [ -M u + E D1 u - (d_0 + tau e_0)(u_0 - gL) + (d_N - tau e_N)(u_N - gR) ],
        // with H D2 = -M. For the p = 1 D1, d_0 = (-1, 1)/h on nodes 0, 1 and d_N = (-1, 1)/h on
        // nodes N-2, N-1. The energy estimate (homogeneous data):
        //   dE/dt = nu [ -||D1 u||_H^2 - 2 u_0 w_0 - tau u_0^2 + 2 u_N w_N - tau u_N^2 ],
        // w = D1 u, and ||D1 u||_H^2 >= (h/2)(w_0^2 + w_N^2), so dE/dt <= 0 when tau >= 2/h.
        if (N < 3) {
            throw std::runtime_error(
                "make_diffusion1d_sbp_sat_rhs: the symmetric SAT needs N >= 3.");
        }
        const double h   = D2.h;
        const double tau = 2.4 / h;
        const std::size_t n = static_cast<std::size_t>(N);
        return [D2, prob, nu, h, tau, n](const State1D& u, double t, State1D& dudt) {
            if (u.size() != n) {
                throw std::runtime_error(
                    "diffusion1d_sbp_sat RHS: size mismatch between u and N.");
            }
            State1D D2u;
            D2.apply(u, D2u);
            dudt.assign(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) dudt[i] = nu * D2u[i];

            const double bL = u[0] - (prob.gL ? prob.gL(t) : 0.0);
            const double bR = u[n - 1] - (prob.gR ? prob.gR(t) : 0.0);
            const double w0 = (u[1] - u[0]) / h;          // (D1 u)_0
            const double wN = (u[n - 1] - u[n - 2]) / h;  // (D1 u)_{N-1}

            // H^{-1} times [E D1 u - (d_0 + tau e_0) bL + (d_N - tau e_N) bR], row by row.
            dudt[0]     += nu / D2.H[0]     * (-w0 + bL / h - tau * bL);
            dudt[1]     += nu / D2.H[1]     * (-bL / h);
            dudt[n - 2] += nu / D2.H[n - 2] * (-bR / h);
            dudt[n - 1] += nu / D2.H[n - 1] * (wN + bR / h - tau * bR);
        };
    }

    // Capture by value: cfg scalars, D2 by reference semantics via shared
    // pointer-like object. Here we assume SbpOperator1D is cheap to copy;
    // if not, this can be updated later to use a shared_ptr-style handle.
    return [D2, prob, Hinv_e0, Hinv_eN, nu, tauL, tauR, useL, useR, N](
               const State1D& u, double t, State1D& dudt) {
        if (static_cast<int>(u.size()) != N) {
            throw std::runtime_error(
                "diffusion1d_sbp_sat RHS: size mismatch between u and N.");
        }

        // Apply the SBP second-derivative operator: D2u ≈ u_xx.
        State1D D2u;
        D2u.reserve(static_cast<std::size_t>(N));
        D2.apply(u, D2u);

        dudt.assign(static_cast<std::size_t>(N), 0.0);

        for (int i = 0; i < N; ++i) {
            dudt[static_cast<std::size_t>(i)] = nu * D2u[static_cast<std::size_t>(i)];
        }

        // SAT contributions for Dirichlet BCs, if boundary data is provided.
        double gL_t = 0.0;
        double gR_t = 0.0;

        if (prob.gL) {
            gL_t = prob.gL(t);
        }
        if (prob.gR) {
            gR_t = prob.gR(t);
        }

        const double uL = u[0];
        const double uR = u[static_cast<std::size_t>(N - 1)];

        const double bL = gL_t - uL;
        const double bR = gR_t - uR;

        if (useL) {
            const double coeffL = tauL * bL;
            for (int i = 0; i < N; ++i) {
                dudt[static_cast<std::size_t>(i)] +=
                    Hinv_e0[static_cast<std::size_t>(i)] * coeffL;
            }
        }

        if (useR) {
            const double coeffR = tauR * bR;
            for (int i = 0; i < N; ++i) {
                dudt[static_cast<std::size_t>(i)] +=
                    Hinv_eN[static_cast<std::size_t>(i)] * coeffR;
            }
        }
    };
}

Diffusion1DRunResult run_diffusion1d_sbp_sat(const Diffusion1DConfig& cfg,
                                             const Diffusion1DExact&  prob,
                                             int                      N,
                                             double                   t_final)
{
    if (N <= 1) {
        throw std::runtime_error(
            "run_diffusion1d_sbp_sat: N must be > 1.");
    }

    if (t_final < 0.0) {
        throw std::runtime_error(
            "run_diffusion1d_sbp_sat: t_final must be >= 0.");
    }

    if (cfg.nu <= 0.0) {
        throw std::runtime_error(
            "run_diffusion1d_sbp_sat: diffusion coefficient nu must be > 0.");
    }

    // Build a uniform grid on [0,1].
    const double L = 1.0;
    const double h = L / static_cast<double>(N - 1);

    // Build the SBP D2 operator on [0,1] with Dirichlet–Dirichlet BCs.
    Sbp1DConfig sbp_cfg;
    sbp_cfg.kind     = DerivativeKind::Second;
    sbp_cfg.family   = OperatorFamily::DiagonalFDClassical;
    sbp_cfg.degree   = cfg.degree;
    sbp_cfg.d2_domain = SbpD2Domain::Dirichlet01;

    if (sbp_cfg.degree != 1) {
        throw std::runtime_error(
            "run_diffusion1d_sbp_sat: currently only p=1 SBP D2 is implemented "
            "for SbpD2Domain::Dirichlet01.");
    }

    SbpOperator1D D2 = makeSbp1D(sbp_cfg, N, h);

    // Initial condition.
    State1D u(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * h;
        if (prob.u0) {
            u[static_cast<std::size_t>(i)] = prob.u0(x);
        } else if (prob.u_exact) {
            u[static_cast<std::size_t>(i)] = prob.u_exact(x, 0.0);
        } else {
            u[static_cast<std::size_t>(i)] = 0.0;
        }
    }

    // Build the RHS for SBP–SAT diffusion.
    RhsFunc1D rhs = make_diffusion1d_sbp_sat_rhs(cfg, D2, prob);

    const double t0 = 0.0;
    const double tf = t_final;

    // If t_final == 0, just compute errors at the initial time.
    if (tf == t0) {
        Diffusion1DRunResult result;
        result.t_final = t0;

        result.x.resize(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            result.x[static_cast<std::size_t>(i)] = static_cast<double>(i) * h;
        }

        result.u_final = u;
        result.error_H  = compute_H_error_diffusion(u, D2, prob, tf, h);
        result.error_L2 = compute_L2_error_diffusion(u, prob, tf, h);

        return result;
    }

    // Explicit RK4 time integration with a diffusive CFL scaling:
    //
    //   dt ~ C * h^2 / nu
    //
    // where C is chosen conservatively, as required for explicit time
    // integration of a parabolic problem.
    const double nu = cfg.nu;
    const double C  = 0.4; // conservative diffusive Courant factor

    double dt_proposed = C * h * h / nu;
    if (dt_proposed <= 0.0) {
        throw std::runtime_error(
            "run_diffusion1d_sbp_sat: non-positive proposed time step.");
    }

    int n_steps = static_cast<int>(std::ceil((tf - t0) / dt_proposed));
    if (n_steps < 1) {
        n_steps = 1;
    }

    const double dt = (tf - t0) / static_cast<double>(n_steps);

    rk4_evolve_1d(rhs, u, t0, tf, n_steps);

    // Populate result and compute error norms versus the exact solution.
    Diffusion1DRunResult result;

    result.t_final = tf;

    result.x.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        result.x[static_cast<std::size_t>(i)] = static_cast<double>(i) * h;
    }

    result.u_final  = u;
    result.error_H  = compute_H_error_diffusion(u, D2, prob, tf, h);
    result.error_L2 = compute_L2_error_diffusion(u, prob, tf, h);

    return result;
}

} // namespace sbplab
