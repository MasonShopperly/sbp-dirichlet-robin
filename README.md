# Does energy stability guarantee the intended boundary condition?

**An SBP-SAT study of the heat equation, in C++17 and Python**

Summation-by-parts (SBP) finite-difference operators let a numerical scheme inherit the energy estimate of the
differential equation it solves, so its stability can be proved instead of hoped for. This repository is part of the
author's work on SBP operators, which began with an MEng project under Prof. David Zingg at the University of Toronto.
It asks whether that energy guarantee also ensures the boundary condition a scheme was given. For the heat equation
with both ends held at zero temperature, the answer found here is no.

[SBP and SAT](#sbp-and-sat-and-why-they-matter) · [Where this work comes from](#where-this-work-comes-from) ·
[The scientific question](#the-scientific-question) ·
[One application](#one-application-fixed-ends-that-became-convective) · [The result](#the-result) ·
[The mathematics](#the-mathematics) · [Reproduce](#reproduce) · [What is verified](#what-is-verified) ·
[Open questions](#open-questions) · [Prior work](#prior-work-and-attribution)

## SBP and SAT, and why they matter

Numerical schemes for heat transfer, fluids and acoustics are often built around one guarantee: the discrete energy of
the solution cannot grow, so the computation cannot blow up.

A finite-difference scheme replaces derivatives by differences on N grid points. An SBP first derivative D1 is built so
that a discrete form of integration by parts holds exactly (Kreiss and Scherer 1974; Strand 1994). The energy argument
showing that the differential equation's solution cannot grow then carries over to the discrete problem term for term.

Boundary conditions are imposed weakly. Instead of overwriting the end values, a penalty term, the SAT of Carpenter,
Gottlieb and Abarbanel (1994), pulls each end value toward its data with a strength σ. With a suitable operator and σ,
the discrete energy cannot grow. That property, energy stability, is the usual guarantee such a code offers.

## Where this work comes from

**The MEng project** (University of Toronto Institute for Aerospace Studies, AER1810, summer 2025, supervised by Prof.
David Zingg) derived the diagonal SBP norm through Gregory quadrature, the classical family of endpoint-corrected
trapezoid rules. At the minimal boundary span the Gregory moment conditions leave one free parameter, and a
compatibility condition fixes it uniquely, independent of the starting rule. At that span the construction recovers the
classical norms, so its contribution is the derivation, not a new operator; whether wider spans give new norms is left
open. Its tests were periodic advection at second and third order. Its report and code are not part of this release
(write-up: [Diagonal SBP norms from Gregory quadrature](https://masonshopperly.pages.dev/sbp)).

**Later, outside the degree**, the author wrote these C++ operators and an SBP-SAT diffusion prototype with its
energy test (November and December 2025). In December 2026 the prototype's failure on Dirichlet data was diagnosed,
corrected and verified.

| Kind | In this repository |
|---|---|
| Established literature | SBP operators and their norms; the SAT; the SBP second derivative with its boundary term; dual consistency and functional accuracy. See [Prior work](#prior-work-and-attribution). |
| Original academic work | The MEng derivation above. Not reproduced here. |
| Subsequent implementation | The C++ operators, the diffusion prototype and its energy test, 2025. |
| Later correction | The prototype's missing boundary term, restored in 2026. |
| Independently verified findings | The tests and the example were rerun from a fresh copy on two machines, and the study on one. Every recorded number matched. |
| Ongoing research | The [open questions](#open-questions): why one weakly penalised case is stable, and what happens at fourth order. |

## The scientific question

Convergence needs more than stability. By the Lax equivalence theorem it also needs consistency: the discrete equations
must approach the intended ones, at the boundary as well as inside. An energy estimate bounds the solution; it does not
say which boundary condition the scheme is consistent with. So: can an energy-stable SBP-SAT scheme converge to a
problem with a different boundary condition from the one it was given?

The test problem is a rod of unit length that starts with temperature sin 2πx, with both ends held at zero: a
fixed-temperature, or Dirichlet, condition. Its temperature obeys the heat equation u_t = ν u_xx with ν = 0.1. The exact
solution is e^(−ν(2π)²t) sin 2πx, whose amplitude at t = 1 is 0.0193.

A second rod loses heat through its ends by convection, at a rate proportional to the end temperature: a Robin
condition, u_x(0) = κ u(0) and u_x(1) = −κ u(1), where κ is the heat-transfer coefficient divided by the conductivity.
For a rod of unit length κ is the Biot number. As κ grows without bound, the convective rod approaches the fixed-end
one.

## One application: fixed ends that became convective

This result came from diagnosing a failure, not from an experiment designed in advance. The author's prototype passed
its energy test, yet as the grid was refined from 17 to 513 points its error stayed at 0.149, eight times the size of
the solution. Its second-derivative operator lacked one boundary term. Without that term the penalty imposed a
convective condition with κ = σ/h instead of the fixed temperature, and the scheme converged at second order to the
convective rod. Restoring the term gives second order for the intended problem. The study below was built afterwards
to tell this explanation apart from two others.

![Error at t = 1 against grid points, log scales. The scheme as built, measured against the fixed-end solution, stays
at 0.149, which is the distance between the fixed-end and convective-end exact solutions and larger than the fixed-end
solution itself. Measured against the convective-end solution, the same run falls at order 2.00. The corrected scheme,
measured against the fixed-end solution, also falls at order 2.00, on nearly the same line.](docs/figures/dirichlet_study.png)

| In short | |
|---|---|
| Problem | u_t = ν u_xx on [0, 1], u = 0 at both ends, second-order SBP operators |
| Failure | the error stalls at 0.149 under refinement, while the energy test passes |
| Cause | without the term H⁻¹E D1, a penalty σ imposes ν u_x(0) = (νσ/h) u(0): Robin, κ = σ/h |
| Fix | restore the term; symmetric SAT with σ = 2.4 |
| Evidence | measured order 2.00 (exact in time) and 2.016 (the C++ code with RK4) |
| Scope | one problem in 1D, second order; see [Current limitations](#current-limitations) |


## Notation and kinds of claim

The problem is u_t = ν u_xx on [0, 1] with ν = 0.1, u = 0 at both ends and u(x, 0) = sin 2πx, solved to t = 1. The
exact solution is e^(−ν(2π)²t) sin 2πx, whose amplitude at t = 1 is 0.0193. The grid has N points and spacing
h = 1/(N − 1). D1 is the second-order diagonal-norm SBP first derivative with norm H = h·diag(1/2, 1, …, 1, 1/2).

**One penalty convention.** Every boundary penalty is the dimensionless σ: the simultaneous approximation term (SAT)
at x = 0 adds −(νσ/h) H⁻¹e₀(u₀ − g), and likewise at x = 1. A penalty fixed in physical units is σ = h. In the code,
the prototype's parameter `tau` is νσ/h, so `tau = nu` is σ = h and `tau = nu/h` is σ = 1. The default scheme's
internal `tau = 2.4/h` already multiplies ν, so it is σ = 2.4. Without the boundary term, σ sets the Robin coefficient
κ = σ/h.

**Kinds of claim.** Each result below says which kind it is.

- *Measured*: an observed order, log(e₁/e₂)/log 2 between the two finest grids, or an error at one grid.
- *Spectral*: the largest real part of the eigenvalues of the semi-discrete operator, computed at the grids listed.
- *Energy estimate*: an inequality derived on this page, with the assumption it needs. It is sufficient for
  stability, not necessary.
- *Exact*: checked in rational arithmetic.

Nothing here proves convergence for other data, other grids or other orders.

## Three explanations

The prototype used D2 = −H⁻¹D1ᵀHD1 and a penalty σ = h on the boundary values. Its discrete energy cannot grow, yet
its error does not shrink. Three readings were tested, each with a prediction written before the run:

- **A.** D2 lacks the boundary term, so the penalty imposes a Robin condition and the scheme solves the wrong problem.
- **B.** The penalty is too weak; σ of order one fixes it.
- **C.** The term is needed, and the wide stencil D2 = D1D1 still loses an order, so only a narrow stencil reaches 2.
  The review by Del Rey Fernández, Hicken and Zingg (2014) states that wide-stencil operators lose one order on
  parabolic problems, citing Mattsson and Nordström (2004).

## The result

Each semi-discrete system is advanced exactly in time with a matrix exponential, so no time error enters a rate.
Orders are measured between N = 257 and 513.

| Cell | Boundary term | SAT | σ | Error at N = 513 | Measured order |
|---|---|---|---|---|---|
| C0 | no | penalty only | h | 0.14869 | 0.00 |
| C0, against the Robin solution, κ = 1 | no | penalty only | h | 2.83e-6 | 2.00 |
| C1 | no | penalty only | 1 | 4.39e-4 | 1.02 |
| C1, against its Robin solution, κ = 1/h | no | penalty only | 1 | 2.74e-6 | 2.02 |
| C2 | yes | symmetric | 2.4 | 2.70e-6 | 2.00 |
| C3 | yes | penalty only | 2.4 | 2.70e-6 | 2.00 |
| C4 | narrow operator | symmetric | 3 | 6.76e-7 | 2.00 |
| C5 | yes | penalty only | h | 5.74e-6 | 2.00 |
| C6 | yes | symmetric | h | overflows | none |

- **A holds** (measured). The Robin solution with κ = 1 lies 0.14869 from the Dirichlet one, which is where C0
  stalls, to five digits. C0's error against that Robin solution falls at 2.00.
- **B is refuted** (measured). σ = 1 gives order 1.02, because it makes κ = 1/h; against its own Robin solution the
  same run falls at 2.02.
- **C is refuted at this order** (measured). With the term restored, the wide operator reaches 2.00 with either SAT.
  The narrow operator reaches the same order with an error four times smaller.
- **The term alone was enough on these grids** (measured and spectral). C5 keeps the prototype's σ = h, below the
  σ ≥ 1/2 that the energy estimate needs, and still converges at 2.00. Its largest eigenvalue real part stays between
  −0.974 and −0.987 at every N from 17 to 513. This contradicted the prediction, written before the run, that C5
  would go unstable. It is an observation on six grids, not a proof.
- **The symmetric SAT needs its larger penalty** (spectral and measured). C6 at σ = h has an eigenvalue with
  positive real part at every N tested, from +66 at N = 17 to +7.0e4 at N = 513, and its solution overflows from
  the coarsest grid.

The C++ implementation's default is C2 advanced with RK4. Its measured order is 2.016 between N = 65 and 129, and
its error at N = 129 differs from the exact-in-time study's by 4e-11.

## The mathematics

**The SBP property** (exact algebra; `test_sbp1d_structure` checks it). D1 = H⁻¹Q with H diagonal and positive and
Q + Qᵀ = E = diag(−1, 0, …, 0, 1). Then

    uᵀH(D1 v) + (D1 u)ᵀH v = u_N v_N − u_0 v_0,

which is integration by parts on the grid, so a continuous energy argument carries over to the discrete problem term
for term. The property goes back to Kreiss and Scherer (1974); Strand (1994) catalogued the operators.

**Where the boundary flux goes** (energy identity, derived here). For the heat equation,
d/dt ½‖u‖² = ν[u u_x]₀¹ − ν‖u_x‖². An SBP second derivative keeps the boundary part as D2 = H⁻¹(−M + E D1) with
M = D1ᵀHD1. This is the review's Definition 2, H⁻¹(−M + EBD_b), in the case B = I, D_b = D1, which the review
identifies as applying the first derivative twice. The prototype dropped E D1, and its
energy is

    d/dt ½ uᵀHu = −ν‖D1 u‖²_H − (νσ/h)(u_0² + u_N²)    for every σ ≥ 0.

That has no boundary flux, the natural condition of a Neumann problem. The Robin problem ν u_x(0) = νκ u(0),
ν u_x(1) = −νκ u(1) has d/dt ½‖u‖² = −ν‖u_x‖² − νκ(u(0)² + u(1)²), which the scheme mirrors term for term with
κ = σ/h. This is a formal identification. The measurement confirms it: C0 and C1 converge at order 2 to the Robin
solutions with κ = 1 and κ = 1/h. With σ = 1 the Robin solution approaches the Dirichlet one only like h.

**The defect, in exact arithmetic** (exact). Row 0 of the prototype D2 applied to u = x gives 2/h instead of 0, for
every N from 4 to 50 (`check_d2_exact`). With the term restored, D2 = H⁻¹(−M + E D1) = D1D1. Every row is exact on x.
On x² the interior rows give 2, but rows 0 and 1 give 1 and 3/2: the restored boundary rows are exact only for
linear functions. That matches Mattsson and Nordström's statement that the diagonal-norm D1D1 has a boundary closure
of order p − 1, here 0. The global order 2 is measured, not derived here.

**The fix's energy estimate** (energy estimate). With E D1 restored and the symmetric SAT, w = D1 u:

    d/dt ½ uᵀHu = ν[−‖w‖²_H − 2u_0 w_0 − (σ/h)u_0² + 2u_N w_N − (σ/h)u_N²].

Since ‖w‖²_H ≥ (h/2)(w_0² + w_N²), the right side is at most zero when σ ≥ 2, and the code uses σ = 2.4. With the
penalty-only SAT the cross terms are −u_0 w_0 and u_N w_N, and σ ≥ 1/2 suffices. Both bounds are sufficient, not
necessary: C5 lies outside the second and still decays on every grid tested.

**The symmetric SAT and integral outputs** (measured). Besides its penalty, the symmetric SAT adds
−νH⁻¹d₀ᵀ(u₀ − g) at x = 0, where d₀ is the boundary row of D1, and the mirror term at x = 1. Berg and Nordström
(2012) derive a dual-consistent SAT for the heat equation with this structure, a D1 term plus a penalty. Whether the
penalty-only SAT is dual-inconsistent is not checked here. On this problem the choice makes no difference to an
integral output: ∫x u converges at 2.00 with the symmetric SAT (C2), the penalty-only SAT (C3) and the narrow
operator (C4) alike.

## Reproduce

Requirements: CMake 3.16 or later and a C++17 compiler for the operators, tests and example. The study and the figure
need Python 3.11 or later with the exact versions in `requirements.txt`; the exact D2 check needs Python 3 alone.
On Debian and Ubuntu, `python3 -m venv` needs the python3-venv package; any other way of making an environment with
those versions works as well.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/diag_diffusion1d_sbp_sat_conv > example.txt
python3 tests/compare_output.py tests/expected/diag_diffusion1d_sbp_sat_conv.txt example.txt

python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tests/study_dirichlet_diffusion.py > study.txt
python3 tests/compare_output.py tests/expected/study_dirichlet_diffusion.txt study.txt
.venv/bin/python scripts/plot_dirichlet_study.py
```

The example takes under a second and prints the three boundary treatments side by side; its recorded output is
`tests/expected/diag_diffusion1d_sbp_sat_conv.txt`. The study takes about a minute on eight cores; its recorded
output is `tests/expected/study_dirichlet_diffusion.txt`, and the figure is drawn from that file, not from a new run.
`compare_output.py` checks every number to a relative 1e-6 and treats any two overflowed values as equal, since the
digits past an overflow depend on the platform.

## What is verified

Every test returns non-zero when a check fails, and each file's header states its criterion and where the bound
comes from. `tests/check.hpp` is the whole harness.

| Property | Test |
|---|---|
| SBP identity HD1 + (HD1)ᵀ = E, second and fourth order | `test_sbp1d_structure`, `test_sbp1d_p2_structure` |
| Discrete integration by parts | `test_sbp1d_ibp` |
| Norm weights equal the published values | `test_sbp1d_coeffs` |
| D1 derivative error, second order | `test_sbp1d` |
| RK4 order 4 on a closed-form ODE | `test_rk4_ode` |
| Rayleigh quotient of the prototype D2 on the initial mode | `test_sbp1d_d2_mode` |
| The prototype D2's boundary defect: row 0 applied to x gives 2/h, not 0 | `test_sbp1d_d2_boundary_stub` |
| The prototype's energy does not grow (stability without consistency) | `test_diffusion1d_sbp_sat_energy` |
| Dirichlet order 2 with the term restored, matching the exact-in-time study | `test_diffusion1d_sbp_sat_dirichlet` |
| The same defect in exact rational arithmetic, against the C++ operator, N = 4 to 50 | `check_d2_exact` |

## Failure cases

These are kept on purpose; each is a result.

- **The stall (C0).** The prototype converges to the Robin problem. `diag_diffusion1d_sbp_sat_conv` shows it, and it
  is a program, not a test, because there is no honest pass criterion for a scheme that does not converge. Before it
  was renamed it ran as a test and reported a pass while printing an order of 0.001.
- **Stable is not correct.** `test_diffusion1d_sbp_sat_energy` passes on the prototype: its energy never grows. The
  energy estimate says nothing about which boundary condition is imposed.
- **The obvious fix (C1).** σ = 1 converges at order 1, which can pass for progress.
- **The symmetric SAT with a weak penalty (C6).** It overflows from the coarsest grid.

## Current limitations

- One dimension, constant ν, a uniform grid, homogeneous boundary data and one smooth initial condition.
- The C++ boundary term is written for the second-order operator only. The fourth-order D1 is built and tested for
  its SBP identity, but no fourth-order diffusion scheme is part of this release.
- Orders are measured between the two finest grids. The study goes to N = 513; the C++ test to N = 129, where RK4 is
  cheap enough to run on every build.
- The Robin reference is a Chebyshev collocation solution with 48 intervals. On the Dirichlet problem it matches the
  exact solution to 2.4e-13; for κ = 1 and κ = 1/h it is trusted at that accuracy, not proved.
- The narrow operator of C4 exists only in the Python study, not in the C++ code, and its σ = 3 is not derived here.

## Open questions

- Why is C5 stable? The energy estimate needs σ ≥ 1/2 and C5 uses σ = h. Every eigenvalue has a negative real part up
  to N = 513, but the operator is not symmetric, so that alone does not bound the energy, and there is no proof for
  all N.
- Does the wide operator keep order 2 at fourth order, or does the narrow one become necessary there? That run is not
  part of this release.

## Prior work and attribution

The operators are not new. The second- and fourth-order diagonal-norm first derivatives and their norm weights
(17/48, 59/48, 43/48, 49/48 for the fourth-order operator, as tabulated in Mattsson and Nordström's report) are
published values, used as such and pinned by `test_sbp1d_coeffs`. The SBP second derivative with its boundary term
follows Mattsson and Nordström and the review's Definition 2, and C4's narrow operator is their second-order one. The
penalty boundary treatment is the SAT of Carpenter, Gottlieb and Abarbanel (1994). What this
repository adds is the diagnosis of one implementation's failure, the experiment that tells the readings apart, and
the tests that keep the result from drifting.

- Kreiss, H.-O., Scherer, G. Finite element and finite difference methods for hyperbolic partial differential
  equations. In: de Boor, C. (ed.), Mathematical Aspects of Finite Elements in Partial Differential Equations,
  Academic Press, 195–212, 1974.
- Strand, B. Summation by parts for finite difference approximations for d/dx. Journal of Computational Physics
  110(1), 47–67, 1994.
- Carpenter, M.H., Gottlieb, D., Abarbanel, S. Time-stable boundary conditions for finite-difference schemes solving
  hyperbolic systems: methodology and application to high-order compact schemes. Journal of Computational Physics
  111(2), 220–236, 1994.
- Mattsson, K., Nordström, J. Summation by parts operators for finite difference approximations of second
  derivatives. Journal of Computational Physics 199(2), 503–540, 2004.
  The preprint, read for this page: Finite difference approximations of second derivatives on summation by parts
  form. Technical Report 2003-012, Department of Information Technology, Uppsala University, 2003.
- Berg, J., Nordström, J. Superconvergent functional output for time-dependent problems using finite differences on
  summation-by-parts form. Journal of Computational Physics 231(20), 6846–6860, 2012.
- Del Rey Fernández, D.C., Hicken, J.E., Zingg, D.W. Review of summation-by-parts operators with simultaneous
  approximation terms for the numerical solution of partial differential equations. Computers & Fluids 95, 171–196,
  2014.

## Licence

MIT, see [LICENSE](LICENSE). To cite it, see [CITATION.cff](CITATION.cff).
