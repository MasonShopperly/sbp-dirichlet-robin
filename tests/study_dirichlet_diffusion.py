"""Why Dirichlet diffusion stalls: three readings and the run that tells them apart.

CLASSIFICATION: study (reports and asserts its own references; the verdict lines are read, not assumed).
Run: python3 tests/study_dirichlet_diffusion.py   (numpy, scipy; seconds)

Problem (the C++ diagnostic's, tests/diag_diffusion1d_sbp_sat_conv.cpp): u_t = nu u_xx on [0, 1], nu = 0.1, u = 0 at
both ends, u(x, 0) = sin(2 pi x), t = 1; p = 1, trapezoid H. Every semi-discrete system du/dt = L u is advanced
exactly, u(1) = expm(L) u(0), so no time error enters a rate.

Readings of the stall (error 0.149 for every N with tau = nu; order 1.08 with tau = nu/h):
  A  D2 = -H^-1 M lacks the boundary term H^-1 E D1 of an SBP second derivative (Del Rey Fernandez, Hicken and Zingg
     2014, Definition 2: D2 = H^-1(-M + E B Db)). Without it uT H D2 u = -|D1 u|_H^2 has no boundary term, the
     natural condition of a Neumann problem, and the penalty tau (g - u0) turns that into a Robin condition
     nu u_x(0) = tau (u(0) - g). The scheme then converges to the Robin problem, not the Dirichlet one.
     Predicts: with tau = nu the error against the Robin solution (kappa = 1) goes to 0, and the Robin solution sits
     0.149 from the Dirichlet one; with tau = nu/h, kappa = 1/h and the Dirichlet error falls like h.
  B  The penalty alone is too weak; a strong enough tau fixes it. Predicts order near 2 once tau grows like 1/h.
  C  The boundary term is needed, but the wide stencil (D2 = D1 D1) still loses an order on a parabolic problem
     (the same review, citing Mattsson and Nordstrom 2004), so only a narrow stencil reaches 2. Predicts: wide with
     the term and a stable SAT gives about 1; narrow gives 2.
Cells: C0 wide no term tau = nu; C1 wide no term tau = nu/h; C2 wide with term, symmetric SAT; C3 wide with term,
penalty only; C4 narrow (the second-order operator of Mattsson and Nordstrom) with its symmetric SAT.
"""
import warnings

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import expm

NU, T, NS = 0.1, 1.0, [17, 33, 65, 129, 257, 513]
K = 2 * np.pi
LAM = NU * K * K
exact = lambda x: np.exp(-LAM * T) * np.sin(K * x)
J_EXACT = -np.exp(-LAM * T) / K          # integral of x u(x, 1) over [0, 1]


def ops(N):
    h = 1.0 / (N - 1)
    Hd = np.full(N, h); Hd[0] = Hd[-1] = h / 2
    Q = np.zeros((N, N))
    for i in range(N - 1):
        Q[i, i + 1], Q[i + 1, i] = 0.5, -0.5
    Q[0, 0], Q[-1, -1] = -0.5, 0.5
    D1 = Q / Hd[:, None]
    E = np.zeros((N, N)); E[0, 0], E[-1, -1] = -1, 1
    assert np.allclose(Q + Q.T, E)
    M = D1.T @ (Hd[:, None] * D1)
    return h, Hd, D1, E, M


def cell(name, N):
    """L for du/dt = L u with homogeneous Dirichlet data, and H."""
    h, Hd, D1, E, M = ops(N)
    Hi = 1 / Hd
    e0, eN = np.eye(N)[0], np.eye(N)[-1]
    d0, dN = D1[0], D1[-1]
    if name in ("C0", "C1"):                                   # the prototype: -H^-1 M plus a penalty
        tau = NU if name == "C0" else NU / h
        A = -M - tau * (np.outer(e0, e0) + np.outer(eN, eN)) / NU
    elif name in ("C2", "C3"):                                 # -M + E D1 = H D1 D1
        tau = 1.2 * 2 / h                                      # (h/2) w^2 + 2 u0 w + tau u0^2 >= 0 needs tau >= 2/h
        A = -M + E @ D1 - tau * (np.outer(e0, e0) + np.outer(eN, eN))
        if name == "C2":                                       # symmetric SAT: a D1-row term besides the penalty
            A += -np.outer(d0, e0) + np.outer(dN, eN)
    elif name == "C4":                                         # narrow: every row (1, -2, 1)/h^2, row 0 = row 1
        D2 = np.zeros((N, N))
        for i in range(N):
            j = 1 if i == 0 else N - 2 if i == N - 1 else i
            D2[i, j - 1:j + 2] = np.array([1, -2, 1]) / h**2
        S0 = np.zeros(N); S0[:3] = np.array([-1.5, 2, -0.5]) / h
        SN = np.zeros(N); SN[-3:] = np.array([0.5, -2, 1.5]) / h
        tau = 1.2 / (0.4 * h)
        A = Hd[:, None] * D2 - np.outer(S0, e0) + np.outer(SN, eN) - tau * (np.outer(e0, e0) + np.outer(eN, eN))
    return NU * Hi[:, None] * A, Hd, A, h


def run(name, N):
    L, Hd, A, h = cell(name, N)
    x = np.linspace(0, 1, N)
    u = expm(L * T) @ np.sin(K * x)
    return x, u, Hd, A, h


def rob(kappa, n=48):
    """Robin problem u_x(0) = kappa u(0), u_x(1) = -kappa u(1) (kappa = inf: Dirichlet) by Chebyshev collocation."""
    j = np.arange(n + 1)
    c = np.cos(np.pi * j / n)
    w = np.where((j == 0) | (j == n), 2.0, 1.0) * (-1.0) ** j
    X = np.subtract.outer(c, c) + np.eye(n + 1)
    D = np.outer(w, 1 / w) / X
    D -= np.diag(D.sum(1))
    y = (1 - c) / 2                                           # y_0 = 0, ..., y_n = 1
    Dy = -2 * D
    D2 = Dy @ Dy
    b, I = [0, n], list(range(1, n))
    if np.isinf(kappa):
        B = np.zeros((2, n - 1))
    else:                                                     # rows: u_y - kappa u = 0 at y = 0, u_y + kappa u = 0 at y = 1
        R = np.vstack([Dy[0] - kappa * np.eye(n + 1)[0], Dy[n] + kappa * np.eye(n + 1)[n]])
        B = -np.linalg.solve(R[:, b], R[:, I])
    G = NU * (D2[np.ix_(I, I)] + D2[np.ix_(I, b)] @ B)
    uI = expm(G * T) @ np.sin(K * y[I])
    u = np.zeros(n + 1); u[I] = uI; u[b] = B @ uI
    return BarycentricInterpolator(y, u)


def hn(e, Hd):
    return float(np.sqrt(np.sum(Hd * e * e)))


def rates(es):
    return [np.log2(a / b) * 1.0 for a, b in zip(es, es[1:])]   # N - 1 doubles each step


# reference check: the collocation Dirichlet solution against the exact one
xr = np.linspace(0, 1, 101)
ref_err = float(np.max(np.abs(rob(np.inf)(xr) - exact(xr))))
print(f"reference: Chebyshev n = 48, Dirichlet, max error against exp(-nu(2pi)^2) sin(2pi x) = {ref_err:.1e}")
assert ref_err < 1e-10

out = {}
for name in ["C0", "C1", "C2", "C3", "C4"]:
    es, js, rs, eig = [], [], [], []
    for N in NS:
        x, u, Hd, A, h = run(name, N)
        es.append(hn(u - exact(x), Hd))
        js.append(abs(float(np.sum(Hd * x * u)) - J_EXACT))
        if name in ("C0", "C1"):
            kap = 1.0 if name == "C0" else 1 / h
            rs.append(hn(u - rob(kap)(x), Hd))
        L = NU * A / Hd[:, None]
        eig.append(float(np.max(np.linalg.eigvals(L).real)))
    out[name] = (es, js, rs, eig)
    print(f"\n{name}")
    for i, N in enumerate(NS):
        line = f"  N = {N:4d}  ||e||_H = {es[i]:.4e}  |J_h - J| = {js[i]:.4e}"
        if rs:
            line += f"  ||u_h - u_Robin||_H = {rs[i]:.4e}"
        line += f"  max Re eig(L) = {eig[i]:+.3e}"
        print(line)
    print("  rates ||e||_H:", " ".join(f"{r:.2f}" for r in rates(es)))
    print("  rates J:      ", " ".join(f"{r:.2f}" for r in rates(js)))
    if rs:
        print("  rates Robin:  ", " ".join(f"{r:.2f}" for r in rates(rs)))

gap = hn(rob(1.0)(np.linspace(0, 1, 513)) - exact(np.linspace(0, 1, 513)), ops(513)[1])
print(f"\nRobin (kappa = 1) solution against the Dirichlet solution: ||u_Robin - u||_H = {gap:.4e}")

# verdicts
e0, e1, e2, e3, e4 = (out[k][0] for k in ["C0", "C1", "C2", "C3", "C4"])
r = lambda es: rates(es)[-1]
print("\nverdicts")
print(f"  A: C0 stalls ({e0[-1]:.4f}) at the Robin gap ({gap:.4f}); its error against the Robin solution falls at "
      f"{rates(out['C0'][2])[-1]:.2f}; C1 falls at {r(e1):.2f} and against its Robin solution at {rates(out['C1'][2])[-1]:.2f}")
print(f"  B: a 1/h penalty without the term (C1) gives {r(e1):.2f}")
print(f"  C: with the term, wide symmetric (C2) {r(e2):.2f}, wide penalty-only (C3) {r(e3):.2f}, narrow (C4) {r(e4):.2f}")
print(f"  functional J = int x u: C2 {rates(out['C2'][1])[-1]:.2f}, C3 {rates(out['C3'][1])[-1]:.2f}, C4 {rates(out['C4'][1])[-1]:.2f}")
print(f"  stability: largest Re eig over all cells and N = {max(max(v[3]) for v in out.values()):+.3e}")

# ---- follow-up (2026-12-21), written before its run ----------------------------------------------------------------
# Question: is restoring the term enough, or does the fix also need the 1/h penalty? The C++ default (C2) changed
# both. Cells, same problem:
#   C5  wide with the term, penalty only, the prototype's penalty (tau = nu, so 1 in A's units, as in C0)
#   C6  wide with the term, symmetric SAT, the same penalty
# The energy bound needs tau >= 1/(2h) for C5 and 2/h for C6 (in A's units), so a fixed penalty fails it as h -> 0.
# Prediction: both cells gain a positive eigenvalue on the finer grids (energy grows), so the term alone does not give
# second order; the 1/h penalty is part of the fix. If instead both stay stable and converge at 2, the term alone is
# the fix.
print("\nfollow-up: the term restored with the prototype's penalty (tau = nu)")
fu = {}
for name in ["C5", "C6"]:
    es, eig = [], []
    for N in NS:
        h, Hd, D1, E, M = ops(N)
        e0v, eNv = np.eye(N)[0], np.eye(N)[-1]
        A = -M + E @ D1 - 1.0 * (np.outer(e0v, e0v) + np.outer(eNv, eNv))
        if name == "C6":
            A += -np.outer(D1[0], e0v) + np.outer(D1[-1], eNv)
        L = NU * A / Hd[:, None]
        x = np.linspace(0, 1, N)
        with np.errstate(all="ignore"), warnings.catch_warnings():     # C6 overflows: that is its result
            warnings.simplefilter("ignore")
            u = expm(L * T) @ np.sin(K * x)
        es.append(hn(u - exact(x), Hd))
        eig.append(float(np.max(np.linalg.eigvals(L).real)))
    fu[name] = (es, eig)
    print(f"  {name}: ||e||_H " + " ".join(f"{e:.3e}" for e in es))
    print(f"      max Re eig " + " ".join(f"{v:+.2e}" for v in eig))
    print(f"      rates " + " ".join(f"{r:.2f}" for r in rates(es)))
