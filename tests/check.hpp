#pragma once
//
// Minimal assertion helper for the SBPLab test bench.
//
// This is deliberately NOT a test framework. SBPLab has no external
// dependencies and this file keeps it that way: a check prints one line with
// the measured value and the bound it was compared against, increments a
// counter on failure, and report() turns that counter into the process exit
// code that CTest reads.
//
// Convention used throughout tests/:
//
//   correctness  - the bound is derived from theory (an algebraic identity, an
//                  exact solution, a predicted convergence rate). A pass is
//                  evidence the implementation matches the mathematics.
//   regression   - the bound pins a published/derived constant or current
//                  behaviour so that drift is caught. A pass means "unchanged".
//   diagnostic   - the program computes and reports numbers for which there is
//                  no defensible pass criterion. Diagnostics live in files
//                  named diag_*.cpp and are NOT registered with add_test().
//
// Every bound passed to a check below must be justified in a comment at the
// call site: say where the number comes from.
//
#include <cmath>
#include <cstdio>

namespace sbplab_test {

inline int failures = 0;

// Generic predicate. `why` states where the criterion comes from.
inline bool check(bool ok, const char* what, const char* why)
{
    std::printf("  [%s] %s\n           because: %s\n", ok ? "PASS" : "FAIL", what, why);
    if (!ok) ++failures;
    return ok;
}

// value <= bound  (non-finite values always fail)
inline bool check_le(double value, double bound, const char* what, const char* why)
{
    const bool ok = std::isfinite(value) && value <= bound;
    std::printf("  [%s] %s: %.6e <= %.6e\n           because: %s\n",
                ok ? "PASS" : "FAIL", what, value, bound, why);
    if (!ok) ++failures;
    return ok;
}

// value >= bound  (non-finite values always fail)
inline bool check_ge(double value, double bound, const char* what, const char* why)
{
    const bool ok = std::isfinite(value) && value >= bound;
    std::printf("  [%s] %s: %.6e >= %.6e\n           because: %s\n",
                ok ? "PASS" : "FAIL", what, value, bound, why);
    if (!ok) ++failures;
    return ok;
}

// |value - target| <= tol
inline bool check_near(double value, double target, double tol,
                       const char* what, const char* why)
{
    const double d  = std::fabs(value - target);
    const bool   ok = std::isfinite(d) && d <= tol;
    std::printf("  [%s] %s: |%.6e - %.6e| = %.3e <= %.3e\n           because: %s\n",
                ok ? "PASS" : "FAIL", what, value, target, d, tol, why);
    if (!ok) ++failures;
    return ok;
}

// Exit code for main(): 0 if every check passed, 1 otherwise.
inline int report(const char* test_name)
{
    if (failures == 0) {
        std::printf("\n%s: all checks passed.\n", test_name);
        return 0;
    }
    std::printf("\n%s: %d CHECK(S) FAILED.\n", test_name, failures);
    return 1;
}

} // namespace sbplab_test
