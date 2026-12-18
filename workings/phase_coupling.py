#!/usr/bin/env python3
"""Maxwell's equations (theorem.maxwell), the coupling (step.maxwell.coupling): a change of the content's phase is
kept out only through a connection.

The content's phase is S, with ψ = √n e^{iS/λ} and λ = ħ/m, and Relabeling's second half asks that no change
S → S + λζ(t, x) enter. With ∂_μS − (q/m)A_μ in place of ∂_μS the content's equations keep their form under that
change joined to A_μ → A_μ + (mλ/q)∂_μζ; without a connection, no change with ∂ζ ≠ 0 leaves them so.

Its step, every check filed under it:
  step.maxwell.coupling   first route, Schrödinger's equation on the depth with the covariant derivative
                          D_μ = ∂_μ − i(q/(mλ))A_μ: the port of the deposit's source's gauge check (a change χ(x) of the
                          phase, the connection's space part, the depth), then the whole change ζ(t, x) with the
                          connection's time part, and without the connection the change written out, zero for every ψ
                          only where ζ is constant; second route, Madelung's equations, continuity and Hamilton and
                          Jacobi's, in the phase and the density, worked apart

Writes paper/displays/display.maxwell.no_connection.tex and workings/out/phase_coupling.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

COUPLING = 'step.maxwell.coupling'
C = Checks('phase_coupling', HERE.parent)
x, y, z, t = sp.symbols('x y z t', real=True)
XS = (x, y, z)
hbar, mass, c, q, lam = sp.symbols('hbar m c q lambda', positive=True)


def terms_left(expressions):
    """How many of the expressions stay nonzero once simplified."""
    return sum(sp.simplify(e) != 0 for e in expressions)


# ---- first route: Schrödinger's equation on the depth --------------------------------------------------------------
def depth_residual(psi, a, depth):
    """Schrödinger's equation with a connection a on the slice and the depth U, which the content rides
    as −mc²U: the residual iħ∂_tψ + (ħ²/2m) Σ_i (∂_i − ia_i)²ψ + mc²Uψ, zero where it holds."""
    def covariant(f, i):
        return sp.diff(f, XS[i]) - sp.I * a[i] * f
    return (sp.I * hbar * sp.diff(psi, t) + hbar ** 2 / (2 * mass) * sum(covariant(covariant(psi, i), i) for i in range(3))
            + mass * c ** 2 * depth * psi)


# The port: a change χ(x) of the phase with a → a + ∇χ, its residual multiplied by e^{iχ}.
psi = sp.Function('psi')(*XS, t)
chi = sp.Function('chi', real=True)(*XS)
a = [sp.Function(f'a{i + 1}', real=True)(*XS, t) for i in range(3)]
U = sp.Function('U', real=True)(*XS, t)
moved = depth_residual(sp.exp(sp.I * chi) * psi, [a[i] + sp.diff(chi, XS[i]) for i in range(3)], U)
kept = sp.exp(sp.I * chi) * depth_residual(psi, a, U)
left = terms_left([sp.expand(moved - kept)])
C.check(COUPLING, 'depth', 'Schrödinger’s equation on the depth keeps its form under ψ → e^{iχ}ψ with a → a + ∇χ, '
        'for every χ(x), its residual multiplied by e^{iχ}', left == 0, detail=f'terms left {left}')


# The whole change: ζ(t, x), the connection's four parts, D_μ = ∂_μ − ik A_μ with k = q/(mλ).
k = q / (mass * lam)
zeta = sp.Function('zeta', real=True)(*XS, t)
A = {mu: sp.Function(f'A_{mu}', real=True)(*XS, t) for mu in ('t', 'x', 'y', 'z')}
COORD = {'t': t, 'x': x, 'y': y, 'z': z}


def residual(psi_, A_):
    """iλD_tψ + (λ²/2) Σ_i D_iD_iψ + c²Uψ, the content's equation divided by m, with V = −c²U."""
    def D(f, mu):
        return sp.diff(f, COORD[mu]) - sp.I * k * A_[mu] * f
    return (sp.I * lam * D(psi_, 't') + lam ** 2 / 2 * sum(D(D(psi_, mu), mu) for mu in ('x', 'y', 'z'))
            + c ** 2 * U * psi_)


A_moved = {mu: A[mu] + sp.diff(zeta, COORD[mu]) / k for mu in A}               # A_μ + (mλ/q)∂_μζ
change = sp.expand(residual(sp.exp(sp.I * zeta) * psi, A_moved) - sp.exp(sp.I * zeta) * residual(psi, A))
C.check(COUPLING, 'whole change', 'with the connection’s time part and ζ(t, x), the residual under ψ → e^{iζ}ψ and '
        'A_μ → A_μ + (mλ/q)∂_μζ is e^{iζ} times the residual', terms_left([change]) == 0)

# Without the connection: the change written out, and what it leaves.
none = {mu: 0 for mu in A}
bare = sp.expand(residual(sp.exp(sp.I * zeta) * psi, none) - sp.exp(sp.I * zeta) * residual(psi, none))
grad = [sp.diff(zeta, s_) for s_ in XS]
stated = sp.exp(sp.I * zeta) * (-lam * sp.diff(zeta, t) * psi + sp.I * lam ** 2 * sum(grad[i] * sp.diff(psi, XS[i])
                                                                                       for i in range(3))
                                + sp.I * lam ** 2 / 2 * sum(sp.diff(zeta, s_, 2) for s_ in XS) * psi
                                - lam ** 2 / 2 * sum(e ** 2 for e in grad) * psi)
coeffs = [sp.simplify(sp.expand(bare * sp.exp(-sp.I * zeta)).coeff(sp.Derivative(psi, s_))) for s_ in XS]
zeta_t = sp.Function('zeta', real=True)(t)
time_only = sp.simplify(sp.expand(residual(sp.exp(sp.I * zeta_t) * psi, none)
                                  - sp.exp(sp.I * zeta_t) * residual(psi, none)))
C.check(COUPLING, 'no connection', 'without a connection the residual changes by e^{iζ}(−λ∂_tζ ψ + iλ²∇ζ·∇ψ '
        '+ (iλ²/2)∇²ζ ψ − (λ²/2)|∇ζ|²ψ): the coefficient of ∇ψ is iλ²∇ζ, so the change vanishes for every ψ only '
        'where ∇ζ = 0, and then it is −λζ′(t)e^{iζ}ψ, zero only for constant ζ',
        terms_left([bare - stated]) == 0
        and all(sp.simplify(coeffs[i] - sp.I * lam ** 2 * grad[i]) == 0 for i in range(3))
        and sp.simplify(time_only + lam * sp.diff(zeta_t, t) * sp.exp(sp.I * zeta_t) * psi) == 0)


# ---- second route: Madelung's equations, written apart -------------------------------------------------------------
n = sp.Function('n', positive=True)(*XS, t)
S = sp.Function('S', real=True)(*XS, t)


def madelung(n_, S_, A_):
    """Continuity, ∂_t n + ∇·(n v), and Hamilton and Jacobi's, ∂_tS − (q/m)A_t + ½|v|² − c²U + Q, with
    v_i = ∂_iS − (q/m)A_i and Bohm's Q = −(λ²/2)∇²√n/√n."""
    v = [sp.diff(S_, s_) - q / mass * A_[s_name] for s_, s_name in zip(XS, ('x', 'y', 'z'))]
    cont = sp.diff(n_, t) + sum(sp.diff(n_ * v[i], XS[i]) for i in range(3))
    root = sp.sqrt(n_)
    Q = -lam ** 2 / 2 * sum(sp.diff(root, s_, 2) for s_ in XS) / root
    jacobi = sp.diff(S_, t) - q / mass * A_['t'] + sum(e ** 2 for e in v) / 2 - c ** 2 * U + Q
    return cont, jacobi


A_m = {mu: A[mu] + mass * lam / q * sp.diff(zeta, COORD[mu]) for mu in A}
c0, j0 = madelung(n, S, A)
c1, j1 = madelung(n, S + lam * zeta, A_m)
C.check(COUPLING, 'madelung', 'continuity and Hamilton and Jacobi’s equation keep their form under S → S + λζ with '
        'A_μ → A_μ + (mλ/q)∂_μζ, for every ζ(t, x)', terms_left([c1 - c0, j1 - j0]) == 0, route='second')
c0, j0 = madelung(n, S, none)
c1, j1 = madelung(n, S + lam * zeta, none)
d_cont, d_jac = sp.expand(c1 - c0), sp.expand(j1 - j0)
grad_n = [sp.diff(n, s_) for s_ in XS]
ok = (terms_left([d_cont - lam * sum(sp.diff(n * grad[i], XS[i]) for i in range(3)),
                  d_jac - lam * (sp.diff(zeta, t) + sum(sp.diff(S, XS[i]) * grad[i] for i in range(3))
                                 + lam / 2 * sum(e ** 2 for e in grad))]) == 0
      and all(sp.simplify(d_cont.coeff(sp.Derivative(n, XS[i])) - lam * grad[i]) == 0 for i in range(3)))
c0, j0 = madelung(n, S, none)
c1, j1 = madelung(n, S + lam * zeta_t, none)
ok &= sp.simplify(c1 - c0) == 0 and sp.simplify(j1 - j0 - lam * sp.diff(zeta_t, t)) == 0
C.check(COUPLING, 'madelung without', 'without a connection continuity changes by λ∇·(n∇ζ), whose coefficient of ∇n is '
        'λ∇ζ, and Hamilton and Jacobi’s by λ(∂_tζ + ∇S·∇ζ + (λ/2)|∇ζ|²): zero for every n and S only for constant ζ',
        ok, route='second')

C.display('display.maxwell.no_connection', COUPLING,
          r'\delta\left(\partial_t n + \nabla\cdot(n v)\right) = \lambda\,\nabla\cdot(n\nabla\zeta),\qquad '
          r'\delta\left(\partial_t S + \tfrac12|v|^2 + V + Q\right) = \lambda\left(\partial_t\zeta + v\cdot\nabla\zeta '
          r'+ \tfrac{\lambda}{2}|\nabla\zeta|^2\right)')

sys.exit(C.finish())
