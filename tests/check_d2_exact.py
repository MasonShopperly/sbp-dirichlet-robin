"""Exact rational checks of the p = 1 compatible D2 = -H^{-1} D1^T H D1 on [0,1].

CLASSIFICATION: correctness. Run: python3 -I tests/check_d2_exact.py
Needs only the Python standard library and the C++ compiler the project already needs.

For N = 4, 5, 7, 9, 17, 33, 50 and h = 1/(N-1) this script

  1. builds D1, H and D2 in exact rational arithmetic (fractions.Fraction),
  2. compiles tests/dump_d2.cpp against src/sbp1d.cpp, reads the operator the C++
     actually builds as exact hex floats, and bounds its distance from the rational one,
  3. checks STABILITY exactly:   H D2 + D1^T H D1 = 0,   D1^T H D1 = M symmetric with an
     exact LDL^T factorisation whose pivots are all >= 0 (so M is PSD, a proof for this N),
     and u^T H D2 u = -(D1 u)^T H (D1 u) <= 0 for 50 random rational u,
  4. checks CONSISTENCY exactly: D2 1 = 0, but D2 x = (2/h, 0, ..., 0, -2/h), and rows 1
     and N-2 have second moment 3/4 instead of 1; u = x(1-x) gives 2/h - 3 at both ends.

Stability and consistency are separate results: the first set holds while the second fails.
"""
import os
import random
import subprocess
import sys
import tempfile
from fractions import Fraction as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = F(2) ** -52
fails = 0


def check(ok, what):
    global fails
    print(("  PASS  " if ok else "  FAIL  ") + what)
    fails += not ok


def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum((A[i][k] * B[k][j] for k in range(m)), F(0)) for j in range(p)] for i in range(n)]


def matvec(A, u):
    return [sum((a * b for a, b in zip(row, u)), F(0)) for row in A]


def dot(u, v):
    return sum((a * b for a, b in zip(u, v)), F(0))


def transpose(A):
    return [list(r) for r in zip(*A)]


def operators(N):
    """The p = 1 SBP D1, the trapezoidal H, and D2 = -H^{-1} D1^T H D1, all exact."""
    h = F(1, N - 1)
    D1 = [[F(0)] * N for _ in range(N)]
    D1[0][0], D1[0][1] = -1 / h, 1 / h
    for i in range(1, N - 1):
        D1[i][i - 1], D1[i][i + 1] = -1 / (2 * h), 1 / (2 * h)
    D1[N - 1][N - 2], D1[N - 1][N - 1] = -1 / h, 1 / h
    H = [h / 2] + [h] * (N - 2) + [h / 2]
    M = matmul(transpose(D1), [[H[i] * a for a in row] for i, row in enumerate(D1)])
    D2 = [[-M[i][j] / H[i] for j in range(N)] for i in range(N)]
    return h, D1, H, M, D2


def ldlt_pivots(M):
    """Exact LDL^T without pivoting. Returns the pivots, or None if a zero pivot has a
    non-zero column below it (then the matrix is indefinite or this order fails)."""
    A = [row[:] for row in M]
    n, piv = len(A), []
    for k in range(n):
        d = A[k][k]
        piv.append(d)
        if d == 0:
            if any(A[i][k] != 0 for i in range(k + 1, n)):
                return None
            continue
        for i in range(k + 1, n):
            l = A[i][k] / d
            for j in range(k + 1, n):
                A[i][j] -= l * A[k][j]
    return piv


def cxx_dump(exe, N):
    out = subprocess.run([exe, str(N)], capture_output=True, text=True, check=True).stdout
    H, D1, D2 = [F(0)] * N, [[F(0)] * N for _ in range(N)], [[F(0)] * N for _ in range(N)]
    AX, AB = [F(0)] * N, [F(0)] * N
    for line in out.splitlines():
        t = line.split()
        if t[0] in ("H", "AX", "AB"):
            {"H": H, "AX": AX, "AB": AB}[t[0]][int(t[1])] = F(float.fromhex(t[2]))
        else:
            (D1 if t[0] == "D1" else D2)[int(t[1])][int(t[2])] = F(float.fromhex(t[3]))
    return H, D1, D2, AX, AB


def main():
    tmp = tempfile.mkdtemp(prefix="sbplab_d2_")
    exe = os.path.join(tmp, "dump_d2")
    cxx = os.environ.get("CXX", "c++")
    subprocess.run([cxx, "-std=c++17", "-O0", "-I", os.path.join(ROOT, "include"),
                    os.path.join(ROOT, "tests", "dump_d2.cpp"),
                    os.path.join(ROOT, "src", "sbp1d.cpp"), "-o", exe], check=True)

    rng = random.Random(20261218)
    # 7 and 50: h is not a power of two, so the roundoff tolerances are exercised.
    for N in (4, 5, 7, 9, 17, 33, 50):
        h, D1, H, M, D2 = operators(N)
        print(f"N = {N}, h = {h}")

        # --- the C++ operator against the exact one ---------------------------------
        cH, cD1, cD2, cAX, cAB = cxx_dump(exe, N)
        dH = max(abs(a - b) / b for a, b in zip(cH, H))
        dD1 = max(abs(cD1[i][j] - D1[i][j]) for i in range(N) for j in range(N)) * h
        dD2 = max(abs(cD2[i][j] - D2[i][j]) for i in range(N) for j in range(N)) * h * h
        # h = 1/(N-1) is rounded once, each D1/H entry once more, and each D2 entry is an
        # N-term inner product with entries O(1/h^2): N * 8 eps relative is the roundoff
        # scale. A wrong stencil coefficient would show up at O(1).
        check(dH <= 4 * EPS and dD1 <= 8 * EPS and dD2 <= N * 8 * EPS,
              f"C++ H, D1, D2 equal the exact operators to roundoff "
              f"(rel {float(dH):.1e}, {float(dD1):.1e}, {float(dD2):.1e})")

        # --- STABILITY: exact identities ----------------------------------------------
        HD2 = [[H[i] * D2[i][j] for j in range(N)] for i in range(N)]
        check(all(HD2[i][j] + M[i][j] == 0 for i in range(N) for j in range(N)),
              "H D2 + D1^T H D1 = 0 exactly")
        check(all(M[i][j] == M[j][i] for i in range(N) for j in range(N)),
              "M = D1^T H D1 is symmetric exactly")
        piv = ldlt_pivots(M)
        # Exactly one zero pivot: the null space of M is the constants (D1 1 = 0) and
        # nothing else, so no spurious odd-even mode is undamped.
        check(piv is not None and all(p >= 0 for p in piv) and sum(p == 0 for p in piv) == 1,
              f"M is positive semi-definite: exact LDL^T pivots >= 0 ({sum(p == 0 for p in piv or [])} zero)")
        ok = True
        for _ in range(50):
            u = [F(rng.randint(-99, 99), rng.randint(1, 9)) for _ in range(N)]
            lhs = dot(u, [H[i] * v for i, v in enumerate(matvec(D2, u))])
            w = matvec(D1, u)
            rhs = -dot(w, [H[i] * v for i, v in enumerate(w)])
            ok &= lhs == rhs and lhs <= 0
        check(ok, "u^T H D2 u = -(D1 u)^T H (D1 u) <= 0 exactly, 50 random rational u")

        # --- CONSISTENCY: exact actions on 1, x, x^2 ------------------------------------
        x = [i * h for i in range(N)]
        check(matvec(D2, [F(1)] * N) == [0] * N, "D2 1 = 0 (constants annihilated)")
        D2x = matvec(D2, x)
        check(D2x == [2 / h] + [F(0)] * (N - 2) + [-2 / h],
              f"D2 x = (2/h, 0, ..., 0, -2/h) exactly; (D2 x)_0 = {D2x[0]} = 2/h, should be 0")
        # The C++ apply() path, every row. Entries are O(1/h^2), inputs O(1), N terms, and the
        # input x_i = i h is itself rounded: 64 N eps / h^2 bounds the roundoff.
        tol = 64 * N * EPS / h ** 2
        check(max(abs(c - e) for c, e in zip(cAX, D2x)) <= tol,
              f"C++ apply(D2, x) equals the exact D2 x in every row; (D2 x)_0 = {float(cAX[0]):.15g}, "
              f"2/h = {float(2 / h):.15g}")
        if N >= 5:
            m2 = [dot(D2[i], [(xj - x[i]) ** 2 / 2 for xj in x]) for i in range(N)]
            check(m2[1] == m2[N - 2] == F(3, 4) and all(m == 1 for m in m2[2:N - 2]),
                  "second moment is 3/4 on rows 1, N-2 and 1 on rows 2..N-3")

        # Regression case: u = x(1-x), u(0) = u(1) = 0,
        # u'' = -2. Both endpoints give 2/h - 3 = 3, 5, 13, 29, 61 for N = 4, 5, 9, 17, 33.
        expect = 2 / h - 3
        assert {4: 3, 5: 5, 9: 13, 17: 29, 33: 61}.get(N, expect) == expect
        u = [xi * (1 - xi) for xi in x]
        D2u = matvec(D2, u)
        check(D2u[0] == D2u[N - 1] == expect
              and max(abs(c - e) for c, e in zip(cAB, D2u)) <= tol,
              f"u = x(1-x): (D2 u) at both ends = 2/h - 3 = {expect} exactly; C++ apply gives "
              f"{float(cAB[0]):.15g}, {float(cAB[N - 1]):.15g}; u'' = -2")
        print()

    print("check_d2_exact:", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
