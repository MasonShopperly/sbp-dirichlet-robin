#include "sbplab/sbp1d.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace {

double pi() { return 3.14159265358979323846; }

// Manufactured solution: u(x) = sin(2*pi*x), u'(x) = 2*pi*cos(2*pi*x)
double u_exact(double x)
{
    return std::sin(2.0 * pi() * x);
}

double dudx_exact(double x)
{
    return 2.0 * pi() * std::cos(2.0 * pi() * x);
}

} // namespace

int main()
{
    using namespace sbplab;

    std::cout << "test_sbp1d: p=1 diagonal-norm SBP D1 on [0,1]" << std::endl;

    // Grid sizes to test
    std::vector<int> Ns = {17, 33, 65, 129};
    std::vector<double> errors;

    for (std::size_t k = 0; k < Ns.size(); ++k) {
        int N = Ns[k];
        double h = 1.0 / static_cast<double>(N - 1);

        Sbp1DConfig cfg;
        cfg.degree = 1;
        cfg.kind   = DerivativeKind::First;
        cfg.family = OperatorFamily::DiagonalFDClassical;

        SbpOperator1D D = makeSbp1D(cfg, N, h);

        std::vector<double> x(N), u(N), Du(N);

        for (int i = 0; i < N; ++i) {
            x[i] = i * h;
            u[i] = u_exact(x[i]);
        }

        D.apply(u, Du);

        // Compute SBP-weighted L2 error: sqrt( sum_i H_i * (Du_i - u'_exact)^2 )
        double e2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double err = Du[i] - dudx_exact(x[i]);
            e2 += D.H[i] * err * err;
        }
        double L2 = std::sqrt(e2);

        errors.push_back(L2);

        std::cout << "N = " << std::setw(4) << N
                  << ", h = " << std::setw(10) << h
                  << ", L2 error = " << std::setprecision(6) << std::scientific << L2;

        if (k > 0) {
            double E_prev = errors[k - 1];
            double p_obs = std::log(E_prev / L2) / std::log(2.0);
            std::cout << ", observed p = " << std::setprecision(3) << p_obs;
        }

        std::cout << std::endl;
    }

    return 0;
}
