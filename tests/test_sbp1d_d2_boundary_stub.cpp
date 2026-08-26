// CLASSIFICATION: correctness test.
//
// A pass means: the compatible second derivative D2 = -H^{-1} D1^T H D1 on
// [0,1] has exactly the properties it is built to have, AND exactly the defect
// it is known to have. Both halves are asserted, because the defect is not an
// accident of this implementation - it is what the construction produces, and
// pretending otherwise is how the old version of this file printed a diverging
// error under the heading "Expected behaviour: H-norm error ~ O(h^2)" and then
// reported success.
//
// What it has (all exact algebraic identities):
//   H is the trapezoidal norm consistent with the p = 1 D1.
//   H D2 + D1^T H D1 = 0, so D2 is compatible by construction.
//   M = D1^T H D1 is symmetric positive semi-definite, so u^T H D2 u <= 0 and
//   the operator is energy-dissipative. This is the property the SBP-SAT
//   diffusion energy test relies on and it genuinely holds.
//
// What it does not have: consistency with u_xx at the closure rows.
//
//   The full SBP second derivative is  H D2 = -D1^T H D1 + B S,  where B S is
//   the boundary-derivative term (B = diag(-1,0,...,0,1), S a one-sided
//   approximation of d/dx). This implementation drops B S entirely. A row of a
//   consistent u_xx approximation must have moments
//
//       sum_j D2(i,j) = 0,   sum_j D2(i,j) (x_j - x_i) = 0,
//       sum_j D2(i,j) (x_j - x_i)^2 / 2 = 1,
//
//   and without B S the closure rows fail the last two:
//
//       row 0     first moment  = +2/h   (should be 0)  -> truncation error O(1/h)
//       row N-1   first moment  = -2/h   (should be 0)  -> truncation error O(1/h)
//       row 1     second moment = 3/4    (should be 1)  -> truncation error O(1)
//       row N-2   second moment = 3/4    (should be 1)  -> truncation error O(1)
//
//   Concretely, (D2 u)_0 = (2/h) u_x(0) + (3/2) u_xx(0) + O(h), so the pointwise
//   boundary error grows like 1/h under refinement, and the whole-grid H-norm
//   error, which weights that node by sqrt(H_0) = sqrt(h/2), grows like
//   h^{-1/2}: an observed "convergence order" of -1/2.
//
// The interior rows are fine: they are the wide stencil
// (u_{i+2} - 2 u_i + u_{i-2}) / (4 h^2), consistent and second-order accurate.
//
// This defect is why tests/diag_diffusion1d_sbp_sat_conv.cpp is a diagnostic and
// not a test. See the "Current limitations" section of README.md.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }
double u_sine(double x)    { return std::sin(2.0 * pi() * x); }
double u_sine_x(double x)  { return  2.0 * pi() * std::cos(2.0 * pi() * x); }
double u_sine_xx(double x) { return -std::pow(2.0 * pi(), 2) * std::sin(2.0 * pi() * x); }

sbplab::SbpOperator1D make_d2(int N, double h)
{
    sbplab::Sbp1DConfig cfg;
    cfg.degree    = 1;
    cfg.kind      = sbplab::DerivativeKind::Second;
    cfg.family    = sbplab::OperatorFamily::DiagonalFDClassical;
    cfg.d2_domain = sbplab::SbpD2Domain::Dirichlet01;
    return sbplab::makeSbp1D(cfg, N, h);
}

// Dense p = 1 SBP D1, obtained by applying the real operator to basis vectors.
//
// Deliberately not a hard-coded stencil. makeSbp1D builds its own dense D1
// internally when it forms D2, so if that internal copy ever drifted from
// SbpOperator1D::apply, a hard-coded reference here would agree with neither and
// the compatibility check below would still pass. Driving it through apply()
// makes this test compare D2 against the D1 that the rest of the suite verifies.
std::vector<double> make_d1_dense(int N, double h)
{
    sbplab::Sbp1DConfig cfg;
    cfg.degree = 1;
    cfg.kind   = sbplab::DerivativeKind::First;
    cfg.family = sbplab::OperatorFamily::DiagonalFDClassical;
    sbplab::SbpOperator1D D1op = sbplab::makeSbp1D(cfg, N, h);

    std::vector<double> D1(N * N, 0.0), e(N, 0.0), w(N, 0.0);
    for (int j = 0; j < N; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[j] = 1.0;
        D1op.apply(e, w);
        for (int i = 0; i < N; ++i) D1[i * N + j] = w[i];
    }
    return D1;
}

} // namespace

int main()
{
    using namespace sbplab;
    const double eps = std::numeric_limits<double>::epsilon();

    std::cout << "test_sbp1d_d2_boundary_stub: compatible p = 1 SBP D2 on [0,1]\n"
              << "  D2 = -H^{-1} D1^T H D1, trapezoidal H, no boundary term B S\n\n";

    // ------------------------------------------------------------------
    // 1) H is the trapezoidal norm.
    // ------------------------------------------------------------------
    {
        const int    N = 8;
        const double h = 1.0 / static_cast<double>(N - 1);
        SbpOperator1D D = make_d2(N, h);

        double max_H_error = 0.0;
        for (int i = 0; i < N; ++i) {
            const double H_ref = ((i == 0) || (i == N - 1)) ? 0.5 * h : h;
            max_H_error = std::max(max_H_error, std::fabs(D.H[i] - H_ref));
        }
        std::cout << "1) Diagonal norm\n";
        sbplab_test::check_le(max_H_error, 4.0 * eps * h,
                              "H equals the trapezoidal rule",
                              "H must match the p = 1 D1 norm exactly for compatibility");
    }

    // ------------------------------------------------------------------
    // 2) Compatibility and dissipativity.
    // ------------------------------------------------------------------
    {
        const int    N = 8;
        const double h = 1.0 / static_cast<double>(N - 1);
        SbpOperator1D D2op = make_d2(N, h);
        const std::vector<double> D1 = make_d1_dense(N, h);

        // M = D1^T H D1
        std::vector<double> M(N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double s = 0.0;
                for (int k = 0; k < N; ++k) {
                    s += D1[k * N + i] * D2op.H[k] * D1[k * N + j];
                }
                M[i * N + j] = s;
            }
        }

        double max_sym = 0.0, max_res = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                max_sym = std::max(max_sym, std::fabs(M[i * N + j] - M[j * N + i]));
                max_res = std::max(max_res,
                                   std::fabs(D2op.H[i] * D2op.D2_dense[i * N + j] + M[i * N + j]));
            }
        }

        auto quad_form = [&](const std::vector<double>& v) {
            double val = 0.0;
            for (int i = 0; i < N; ++i) {
                double row = 0.0;
                for (int j = 0; j < N; ++j) row += M[i * N + j] * v[j];
                val += v[i] * row;
            }
            return val;
        };

        std::vector<double> v1(N), v2(N), v3(N);
        for (int i = 0; i < N; ++i) {
            const double x = i * h;
            v1[i] = std::sin(pi() * x);
            v2[i] = std::cos(pi() * x);
            v3[i] = (i == 0 || i == N - 1) ? 0.0 : 1.0;
        }

        std::cout << "\n2) Compatibility and dissipativity\n";

        // Entries of H D2 and of M are O(1/h) = O(7) here and are formed by an
        // N-term inner product, so N * eps * O(1/h) ~ 1e-14 is the roundoff
        // scale. 1e-12 leaves two orders of margin; a genuine incompatibility
        // would appear at O(1/h^2).
        sbplab_test::check_le(max_res, 1e-12,
                              "H D2 + D1^T H D1 = 0",
                              "D2 is defined as -H^{-1} D1^T H D1, so this identity is exact "
                              "up to the roundoff of an N-term inner product");
        sbplab_test::check_le(max_sym, 1e-12,
                              "M = D1^T H D1 is symmetric",
                              "X^T A X is symmetric for symmetric A; H is diagonal");
        sbplab_test::check_ge(std::min(std::min(quad_form(v1), quad_form(v2)), quad_form(v3)),
                              -1e-10,
                              "M is positive semi-definite on the test vectors",
                              "v^T M v = ||D1 v||_H^2 >= 0; this is what makes u^T H D2 u <= 0 "
                              "and the SBP-SAT diffusion scheme energy-dissipative");
    }

    // ------------------------------------------------------------------
    // 3) Row-by-row consistency moments: which rows approximate u_xx at all.
    // ------------------------------------------------------------------
    {
        const int    N = 16;
        const double h = 1.0 / static_cast<double>(N - 1);
        SbpOperator1D D = make_d2(N, h);

        auto moments = [&](int i, double& m0, double& m1, double& m2) {
            m0 = m1 = m2 = 0.0;
            for (int j = 0; j < N; ++j) {
                const double d = (j - i) * h;
                const double a = D.D2_dense[i * N + j];
                m0 += a;
                m1 += a * d;
                m2 += a * d * d * 0.5;
            }
        };

        std::cout << "\n3) Consistency moments per row (need 0, 0, 1 for a u_xx approximation)\n";
        double m0, m1, m2;
        double worst_interior = 0.0, worst_m0 = 0.0;
        for (int i = 2; i <= N - 3; ++i) {
            moments(i, m0, m1, m2);
            worst_interior = std::max(worst_interior,
                                      std::max(std::fabs(m1), std::fabs(m2 - 1.0)));
        }
        for (int i = 0; i < N; ++i) {
            moments(i, m0, m1, m2);
            worst_m0 = std::max(worst_m0, std::fabs(m0));
            if (i < 3 || i > N - 4) {
                std::cout << "   row " << std::setw(2) << i
                          << ": sum = " << std::scientific << std::setprecision(2) << m0
                          << ", 1st moment = " << std::fixed << std::setprecision(4) << m1
                          << ", 2nd moment = " << m2 << "\n";
            }
        }

        // Every row annihilates constants: that much is right everywhere.
        // Row entries are O(1/h^2) ~ 225 here, summed over N terms, so the
        // roundoff scale is N * eps / h^2 ~ 8e-13.
        sbplab_test::check_le(worst_m0, 1e-11,
                              "every row of D2 annihilates constants",
                              "row sums vanish for any second-derivative approximation");

        // Interior rows are genuinely consistent.
        sbplab_test::check_le(worst_interior, 1e-11,
                              "interior rows 2..N-3 have moments (0, 0, 1)",
                              "the interior wide stencil (u_{i+2}-2u_i+u_{i-2})/(4h^2) is a "
                              "consistent second-derivative approximation");

        // The closure rows are not, and the amounts are exact rationals.
        moments(0, m0, m1, m2);
        sbplab_test::check_near(m1, 2.0 / h, 1e-9 / h,
                                "row 0 first moment equals 2/h, not 0",
                                "dropping B S leaves a boundary flux term: this is the exact "
                                "size of the O(1/h) inconsistency at x = 0");
        moments(N - 1, m0, m1, m2);
        sbplab_test::check_near(m1, -2.0 / h, 1e-9 / h,
                                "row N-1 first moment equals -2/h, not 0",
                                "mirror image of row 0 at x = 1");
        moments(1, m0, m1, m2);
        sbplab_test::check_near(m2, 0.75, 1e-11,
                                "row 1 second moment equals 3/4, not 1",
                                "the second closure row computes (3/4) u_xx: an O(1) "
                                "inconsistency, so two rows per end are affected, not one");
    }

    // ------------------------------------------------------------------
    // 4) Refinement: interior converges, the boundary node diverges, and the
    //    whole-grid H-norm therefore diverges at the predicted rate -1/2.
    // ------------------------------------------------------------------
    {
        std::cout << "\n4) Refinement study for u(x) = sin(2 pi x)\n";
        const std::vector<int> Ns = {17, 33, 65, 129, 257, 513};

        double prev_int = 0.0, prev_all = 0.0;
        double order_int = 0.0, order_all = 0.0, h_e0 = 0.0;

        for (std::size_t k = 0; k < Ns.size(); ++k) {
            const int    N = Ns[k];
            const double h = 1.0 / static_cast<double>(N - 1);
            SbpOperator1D D = make_d2(N, h);

            std::vector<double> u(N), Du(N);
            for (int i = 0; i < N; ++i) u[i] = u_sine(i * h);
            D.apply(u, Du);

            double e_all = 0.0, e_int = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = Du[i] - u_sine_xx(i * h);
                e_all += D.H[i] * e * e;
                if (i >= 2 && i <= N - 3) e_int += D.H[i] * e * e;
            }
            e_all = std::sqrt(e_all);
            e_int = std::sqrt(e_int);
            h_e0  = h * (Du[0] - u_sine_xx(0.0));

            std::cout << "   N = " << std::setw(4) << N
                      << ", ||e||_H(interior) = " << std::scientific << std::setprecision(4) << e_int
                      << ", ||e||_H(all) = " << e_all
                      << ", h * e_0 = " << std::fixed << std::setprecision(5) << h_e0;
            if (k > 0) {
                order_int = std::log(prev_int / e_int) / std::log(2.0);
                order_all = std::log(prev_all / e_all) / std::log(2.0);
                std::cout << ", p_int = " << std::setprecision(3) << order_int
                          << ", p_all = " << order_all;
            }
            std::cout << "\n";
            prev_int = e_int;
            prev_all = e_all;
        }

        std::cout << "\n";
        sbplab_test::check_ge(order_int, 1.9,
                              "interior-only convergence order",
                              "the interior wide stencil is second-order accurate");

        // Predicted: (D2 u)_0 = (2/h) u_x(0) + O(1), so h * e_0 -> 2 u_x(0) = 4 pi.
        // The remainder is O(h); at N = 513 the observed value is 12.5656 against
        // 4 pi = 12.5664, a gap of 8e-4, so a tolerance of 5e-3 is ~6x the
        // observed remainder.
        sbplab_test::check_near(h_e0, 2.0 * u_sine_x(0.0), 5e-3,
                                "h * (boundary-row error) converges to 2 u_x(0)",
                                "quantitative form of the missing B S term: the closure row "
                                "adds (2/h) u_x(0) to u_xx(0)");

        // Predicted: one node with error O(1/h) and weight sqrt(H_0) = sqrt(h/2)
        // gives an H-norm contribution O(h^{-1/2}), i.e. order -1/2.
        sbplab_test::check_near(order_all, -0.5, 0.05,
                                "whole-grid H-norm 'convergence' order is -1/2",
                                "the error DIVERGES under refinement, at exactly the rate the "
                                "boundary inconsistency predicts; this is a verified defect, "
                                "not a passing convergence test");
    }

    return sbplab_test::report("test_sbp1d_d2_boundary_stub");
}
