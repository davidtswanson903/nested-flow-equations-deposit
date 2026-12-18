#!/usr/bin/env python3
"""The static member on a closed slice: why Einstein's member, which the selection (theorem.selection) leaves, has no
static solution with content of positive E + S on the closed space of the solvability lemma (lemma.solvability).

At K = 0 and the selected coefficients (ξ = 1, c₅ = c₆ = 0), the trace of the class's balance with its scalar
constraint (definition.strain_class) gives D²N = (κ/2) N (E + S). On a closed slice √γ D²N is a divergence, so its
integral vanishes, while N = e^{−U} is positive, so the right side's integral is positive whenever E + S is.

Its step, each check filed under it:
  step.closed_mean.trace  the trace of the balance at K = 0 with the scalar constraint, at a point where γ_ij = δ_ij,
                          on symmetric matrices with symbolic entries; √γ D²N = ∂_i(√γ γ^ij ∂_j N) on a conformally
                          flat slice; second route the four-dimensional R_μν n^μ n^ν of a static metric, which is
                          D²N/N, against the trace-reversed equations' κ(E + S)/2

Writes paper/displays/display.closed_mean.trace.tex and workings/out/closed_static.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks, christoffel, contract, hessian  # noqa: E402

TRACE = 'step.closed_mean.trace'

C_ = Checks('closed_static', HERE.parent)
kap, Np, E, S = sp.symbols('kappa N E S', positive=True)
xi, c5, c6 = sp.symbols('xi c5 c6', real=True)
SELECTED = {xi: 1, c5: 0, c6: 0}


def symmetric(name):
    return sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'{name}{min(i, j)}{max(i, j)}', real=True))


# ---- the class's balance and scalar constraint at K = 0, at a point where γ_ij = δ_ij ------------------------------
H = symmetric('H')                         # D_i D_j N there
R3 = symmetric('R')                        # the rulers' Ricci tensor there
Sij = symmetric('S')                       # the content's stress there
a = sp.Matrix(sp.symbols('a1:4', real=True))
gam = sp.eye(3)
lapN = H.trace()
balance = (-H + Np * (R3 + 2 * (1 - xi) * a * a.T + c5 * gam * lapN / Np)
           + kap * Np * (sp.Rational(1, 2) * (Sij.trace() - E) * gam - Sij))
scalar = R3.trace() / 2 + (1 - xi) * (a.T * a)[0, 0] + c6 * lapN / Np - kap * E
trace_balance = sp.expand(balance.trace().subs(SELECTED))
R_from_scalar = sp.solve(scalar.subs(SELECTED), R3[0, 0])          # the scalar constraint fixes the rulers' R
S_trace = Sij.trace()
static_trace = kap / 2 * Np * (E + S_trace)
C_.check(TRACE, 'trace', 'at K = 0 and the selected coefficients, the trace of the balance with the scalar constraint '
         'gives D²N = (κ/2) N (E + S), S the stress’s trace',
         len(R_from_scalar) == 1
         and sp.expand(trace_balance.subs(R3[0, 0], R_from_scalar[0]) - (-lapN + static_trace)) == 0)
C_.check(TRACE, 'selected_only', 'away from the selected coefficients the same trace carries ξ, c₅ and c₆ besides: at '
         'ξ = 0 it keeps 2N|a|² and −N|a|², at c₅ = 1 a further 3D²N',
         sp.expand(balance.trace().subs({xi: 0, c5: 0, c6: 0}) - balance.trace().subs(SELECTED)
                   - 2 * Np * (a.T * a)[0, 0]) == 0
         and sp.expand(balance.trace().subs({xi: 1, c5: 1, c6: 0}) - balance.trace().subs(SELECTED) - 3 * lapN) == 0)

# ---- on a closed slice the left side's integral vanishes ------------------------------------------------------------
X = sp.symbols('x y z', real=True)
W = sp.Function('W')(*X)
Nf = sp.Function('N')(*X)
g3 = sp.exp(2 * W) * sp.eye(3)
gi3 = sp.exp(-2 * W) * sp.eye(3)
Gam3 = christoffel(g3, gi3, X)
lap_D = contract(gi3, hessian(Nf, Gam3, X))
root = sp.exp(3 * W)
divergence = sum(sp.diff(root * gi3[i, i] * sp.diff(Nf, X[i]), X[i]) for i in range(3))
C_.check(TRACE, 'divergence', 'on the slice γ_ij = e^(2W) δ_ij, √γ D²N = ∂_i(√γ γ^ij ∂_j N), so on a closed slice its '
         'integral is zero',
         sp.simplify(sp.expand(root * lap_D - divergence)) == 0)
Ucl = sp.Symbol('U', real=True)
Pos = sp.Symbol('P', positive=True)       # E + S where it is positive
C_.check(TRACE, 'positive', 'N = e^(−U) is positive at every U, so (κ/2) N (E + S) is positive wherever E + S is',
         sp.exp(-Ucl).is_positive is True and (kap / 2 * sp.exp(-Ucl) * Pos).is_positive is True)

# ---- second route: R_μν n^μ n^ν of a static metric -----------------------------------------------------------------
T = sp.Symbol('t', real=True)
Y = (T,) + X
g4 = sp.diag(-Nf**2, sp.exp(2 * W), sp.exp(2 * W), sp.exp(2 * W))
gi4 = g4.inv()
N4 = range(4)
Gam4 = [[[sp.simplify(sum(gi4[k, m] * (sp.diff(g4[m, i], Y[j]) + sp.diff(g4[m, j], Y[i]) - sp.diff(g4[i, j], Y[m]))
                          for m in N4) / 2) for j in N4] for i in N4] for k in N4]
R_tt = (sum(sp.diff(Gam4[k][0][0], Y[k]) - sp.diff(Gam4[k][0][k], Y[0]) for k in N4)
        + sum(Gam4[k][k][m] * Gam4[m][0][0] - Gam4[k][0][m] * Gam4[m][0][k] for k in N4 for m in N4))
R_nn = R_tt / Nf**2
C_.check(TRACE, 'normal_ricci', 'the static metric −N²dt² + e^(2W) δ_ij dx^i dx^j has R_μν n^μ n^ν = D²N/N',
         sp.simplify(sp.expand(R_nn - lap_D / Nf)) == 0, route='second')
Tnn, Ttr = E, -E + S                       # n^μ n^ν T_μν and g^μν T_μν on the signature −+++
C_.check(TRACE, 'trace_reversed', 'Einstein’s equations trace-reversed, R_μν = κ(T_μν − ½ g_μν T), give '
         'R_μν n^μ n^ν = κ(E + S)/2, so D²N = (κ/2) N (E + S)',
         sp.expand(kap * (Tnn - sp.Rational(1, 2) * (-1) * Ttr) - kap * (E + S) / 2) == 0, route='second')

# ---- display --------------------------------------------------------------------------------------------------------
C_.display('display.closed_mean.trace', TRACE, r'\frac{\kappa}{2}\, N\, (E + S)', lhs=r'D^{2}N')

sys.exit(C_.finish())
