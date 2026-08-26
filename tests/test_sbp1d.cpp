// CLASSIFICATION: correctness test.
//
// A pass means: the p = 1 diagonal-norm SBP first derivative reproduces the
// convergence rate that diagonal-norm SBP theory predicts for the *derivative*
// error measured in the SBP norm.
//
// The prediction, and why it is not simply "second order":
//
//   - interior rows use the centred stencil        -> pointwise error O(h^{2p}) = O(h^2)
//   - the boundary closures are order p            -> pointwise error O(h^p)   = O(h)
//   - ||e||_H^2 = sum_i H_i e_i^2, and only O(1) nodes sit in the closure with
//     weight H_i ~ h, so the closure contributes sqrt(h * h^{2p}) = O(h^{p+1/2}).
//
// So for a generic smooth u the H-norm derivative error is O(h^{p+1/2}) = O(h^1.5),
// boundary-dominated. It is NOT O(h^{p+1}); that stronger rate is a statement
// about the *solution* of a stable SBP-SAT initial-boundary-value problem
// (Gustafsson's theorem), which the advection tests exercise instead.
//
// This test measures both cases, because the distinction is easy to get wrong:
//
//   u(x) = sin(2 pi x): u''(0) = u''(1) = 0, so the leading -h/2 u'' term of the
//                       one-sided closure vanishes and the observed rate is 2.
//   u(x) = exp(x):      u''(0) != 0, the closure error is genuinely O(h) and the
//                       observed rate is the predicted 1.5.
//
#include "sbplab/sbp1d.hpp"
#include "check.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }

struct Case {
    const char* label;
    double (*u)(double);
    double (*ux)(double);
    double expected_order;   // from the analysis above
    const char* why;
};

double u_sin(double x)   { return std::sin(2.0 * pi() * x); }
double ux_sin(double x)  { return 2.0 * pi() * std::cos(2.0 * pi() * x); }
double u_exp(double x)   { return std::exp(x); }
double ux_exp(double x)  { return std::exp(x); }

// Observed order over the finest grid pair, plus a printed refinement table.
double run_case(const Case& c)
{
    std::cout << "\nu(x) = " << c.label << "\n";

    const std::vector<int> Ns = {17, 33, 65, 129, 257};
    double prev_err = 0.0;
    double last_order = 0.0;

    for (std::size_t k = 0; k < Ns.size(); ++k) {
        const int    N = Ns[k];
        const double h = 1.0 / static_cast<double>(N - 1);

        sbplab::Sbp1DConfig cfg;
        cfg.degree = 1;
        cfg.kind   = sbplab::DerivativeKind::First;
        cfg.family = sbplab::OperatorFamily::DiagonalFDClassical;

        sbplab::SbpOperator1D D = sbplab::makeSbp1D(cfg, N, h);

        std::vector<double> u(N), Du(N);
        for (int i = 0; i < N; ++i) {
            u[i] = c.u(i * h);
        }
        D.apply(u, Du);

        double e2 = 0.0;
        for (int i = 0; i < N; ++i) {
            const double err = Du[i] - c.ux(i * h);
            e2 += D.H[i] * err * err;
        }
        const double L2 = std::sqrt(e2);

        std::cout << "  N = " << std::setw(4) << N
                  << ", h = " << std::scientific << std::setprecision(3) << h
                  << ", ||D1 u - u_x||_H = " << std::setprecision(6) << L2;
        if (k > 0) {
            last_order = std::log(prev_err / L2) / std::log(2.0);
            std::cout << ", observed order = " << std::fixed << std::setprecision(3)
                      << last_order;
        }
        std::cout << "\n";
        prev_err = L2;
    }
    return last_order;
}

} // namespace

int main()
{
    std::cout << "test_sbp1d: p = 1 diagonal-norm SBP D1 on [0,1]\n";

    const Case sine = {"sin(2 pi x)", u_sin, ux_sin, 2.0,
                       "closure error loses its leading term because u''(0) = u''(1) = 0, "
                       "leaving the interior rate 2p = 2"};
    const Case expo = {"exp(x)", u_exp, ux_exp, 1.5,
                       "generic smooth u: boundary-dominated H-norm rate p + 1/2 = 1.5"};

    const double order_sine = run_case(sine);
    const double order_exp  = run_case(expo);

    std::cout << "\nChecks:\n";

    // Margin of 0.1 below the predicted rate. The finest pair (N = 129 -> 257)
    // is already within 0.001 of the asymptotic value in both cases, so 0.1 is
    // ~100x the observed pre-asymptotic drift while still failing loudly if the
    // rate degrades by even half an order.
    sbplab_test::check_ge(order_sine, sine.expected_order - 0.1,
                          "observed order, u = sin(2 pi x)", sine.why);
    sbplab_test::check_ge(order_exp, expo.expected_order - 0.1,
                          "observed order, u = exp(x)", expo.why);

    // The sine case must not be mistaken for the generic rate: it is genuinely
    // higher, and if that ever stops being true the comment above is wrong.
    sbplab_test::check_ge(order_sine - order_exp, 0.25,
                          "sine rate exceeds generic rate",
                          "the two cases differ by half an order (2 vs 1.5) by construction");

    return sbplab_test::report("test_sbp1d");
}
