#!/usr/bin/env python3
"""theorem.schrodinger's parts 1, 2 and 4: the static pair against continuity and Hamilton–Jacobi, its continuation to
real time, and Madelung's polar form with its circulations.

Symbolic in three dimensions for general R, S and V. The ends are η = e^{(R+S)/λ} and η* = e^{(R−S)/λ}, so
n = ηη* = e^{2R/λ}; their residuals over themselves are E₁/η and E₂/η*, with E₁ = −λ∂_τη − (λ²/2)∇²η + Vη and
E₂ = λ∂_τη* − (λ²/2)∇²η* + Vη*. Continuity's residual is C = ∂n + ∇·(n∇S); Hamilton–Jacobi's with −(V + Q) is
H₋ = ∂S + |∇S|²/2 − (V + Q), and with +(V + Q), Madelung's, H₊ = ∂S + |∇S|²/2 + (V + Q); Q = −(λ²/2)∇²√n/√n.
Schrödinger's residual is iλ∂_tψ + (λ²/2)∇²ψ − Vψ, and its conjugate's −iλ∂_tψ̄ + (λ²/2)∇²ψ̄ − Vψ̄.

Its steps, each check filed under one; the inverse direction of part 1 is workings/pair_inverse.py:
  step.schrodinger.pair          ported: C = −(n/λ)(E₁/η − E₂/η*) and H₋ = −(E₁/η + E₂/η*)/2, a map with determinant
                                 n/λ ≠ 0, so the pair holds if and only if continuity and H₋ = 0 hold
  step.schrodinger.continuation  ported: Schrödinger's residual of f(x, it) is minus the forward end's residual of f at
                                 τ = it, and the conjugate's of g(x, it) minus the backward end's; over ψ = e^{(R+iS)/λ}
                                 it is −H₊ + iλ/(2n)·C; and H₊ − H₋ = 2(V + Q), the one sign the continuation turns
  step.schrodinger.madelung      ψ = √n e^{iS/λ} has |ψ|² = n = ηη*; Euler's equation with v = ∇S is the gradient of H₊;
                                 a phase e^{iθ(t)} changes Schrödinger's residual by −λθ′ψ, so where continuity holds and
                                 H₊ is a function c(t) of time alone, ψe^{iθ} with λθ′ = −c solves Schrödinger's equation
  step.schrodinger.circulation   for single-valued ψ = z^{m₁}(z − a)^{m₂}e^{−|z|²}, z = x + iy, the circulation of
                                 v = ∇S about a circle is 2πλ times the windings it encloses; for z^{1/2}, not single-valued,
                                 it is πλ, outside 2πλℤ

Writes paper/displays/display.schrodinger.equation.tex, Schrödinger's equation with its coefficients taken from the
residual checked here, and workings/out/pair_equivalence.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

PAIR = 'step.schrodinger.pair'
CONTINUATION = 'step.schrodinger.continuation'
MADELUNG = 'step.schrodinger.madelung'
CIRCULATION = 'step.schrodinger.circulation'

C = Checks('pair_equivalence', HERE.parent)

XS = sp.symbols('x1:4', real=True)
t = sp.Symbol('t', real=True)
lam = sp.Symbol('lambda', positive=True)
R, S = (sp.Function(name, real=True)(*XS, t) for name in ('R', 'S'))
V = sp.Function('V', real=True)(*XS)


def terms_left(expressions):
    """How many of the expressions stay nonzero once simplified."""
    return sum(sp.simplify(e) != 0 for e in expressions)


def laplacian(f):
    return sum(sp.diff(f, x, 2) for x in XS)


def pair_ends(r, s):
    """η = e^{(R+S)/λ}, the backward end, and η* = e^{(R−S)/λ}, the forward one."""
    return sp.exp((r + s) / lam), sp.exp((r - s) / lam)


def backward_residual(eta, time):
    """E₁ = −λ∂η − (λ²/2)∇²η + Vη."""
    return -lam * sp.diff(eta, time) - lam ** 2 / 2 * laplacian(eta) + V * eta


def forward_residual(eta_star, time):
    """E₂ = λ∂η* − (λ²/2)∇²η* + Vη*."""
    return lam * sp.diff(eta_star, time) - lam ** 2 / 2 * laplacian(eta_star) + V * eta_star


def q_potential(density):
    root = sp.sqrt(density)
    return -lam ** 2 / 2 * laplacian(root) / root


def flow_residual(density, phase):
    return sp.diff(density, t) + sum(sp.diff(density * sp.diff(phase, x), x) for x in XS)


def action_residual(phase, q, sign):
    """∂S + |∇S|²/2 + sign·(V + Q): sign −1 the static pair's, +1 Madelung's."""
    return sp.diff(phase, t) + sum(sp.diff(phase, x) ** 2 for x in XS) / 2 + sign * (V + q)


def schrodinger_residual(psi):
    return sp.I * lam * sp.diff(psi, t) + lam ** 2 / 2 * laplacian(psi) - V * psi


def conjugate_residual(psi_bar):
    return -sp.I * lam * sp.diff(psi_bar, t) + lam ** 2 / 2 * laplacian(psi_bar) - V * psi_bar


# ==== part 1, ported ===================================================================================================
eta, eta_star = pair_ends(R, S)
e1, e2 = backward_residual(eta, t) / eta, forward_residual(eta_star, t) / eta_star
n = sp.exp(2 * R / lam)
Q = q_potential(n)
c_res = flow_residual(n, S)
h_minus = action_residual(S, Q, -1)
h_plus = action_residual(S, Q, 1)
left = terms_left([c_res + n / lam * (e1 - e2)])
C.check(PAIR, 'difference', 'continuity’s residual is −(n/λ)(E₁/η − E₂/η*), the ends’ residuals’ difference, for any R, '
        'S and V', left == 0, detail=f'difference terms left {left}')
left = terms_left([h_minus + (e1 + e2) / 2])
C.check(PAIR, 'sum', 'Hamilton–Jacobi’s with −(V + Q) is −(E₁/η + E₂/η*)/2, their sum', left == 0,
        detail=f'sum terms left {left}')
C.check(PAIR, 'if_and_only_if', 'the map from (E₁/η, E₂/η*) to (C, H₋) has determinant n/λ, never zero, so the ends’ '
        'residuals vanish exactly where continuity’s and Hamilton–Jacobi’s do',
        sp.simplify(sp.Matrix([[-n / lam, n / lam], [-sp.Rational(1, 2), -sp.Rational(1, 2)]]).det() - n / lam) == 0)

# ==== part 2, ported ===================================================================================================
left = terms_left([h_plus - h_minus - 2 * (V + Q)])
C.check(CONTINUATION, 'one_sign', 'the two Hamilton–Jacobi residuals differ by 2(V + Q): the continuation turns the sign '
        'of V + Q and nothing else', left == 0, detail=f'one sign terms left {left}')
psi = sp.exp((R + sp.I * S) / lam)
left = terms_left([schrodinger_residual(psi) / psi + h_plus - sp.I * lam / (2 * n) * c_res])
C.check(CONTINUATION, 'schrodinger', 'over ψ = e^{(R+iS)/λ}, Schrödinger’s residual is −H₊ + iλ/(2n)·C: Schrödinger’s '
        'equation holds exactly where continuity and Madelung’s Hamilton–Jacobi do', left == 0,
        detail=f'schrodinger terms left {left}')
tau = sp.Symbol('tau')
f, g = sp.Function('f'), sp.Function('g')
turned_forward = schrodinger_residual(f(*XS, sp.I * t)) + forward_residual(f(*XS, tau), tau).subs(tau, sp.I * t)
turned_backward = conjugate_residual(g(*XS, sp.I * t)) + backward_residual(g(*XS, tau), tau).subs(tau, sp.I * t)
left = terms_left([turned_forward, turned_backward])
C.check(CONTINUATION, 'continuation', 'for any f, Schrödinger’s residual of f(x, it) is minus the forward end’s residual '
        'of f at τ = it, and the conjugate’s of g(x, it) minus the backward end’s of g', left == 0,
        detail=f'continuation terms left {left}')

# ==== part 4: the polar form ===========================================================================================
polar = sp.sqrt(n) * sp.exp(sp.I * S / lam)
C.check(MADELUNG, 'polar', 'ψ = √n e^{iS/λ} is e^{(R+iS)/λ}, and |ψ|² = ψψ̄ = n = ηη*',
        sp.simplify(polar - psi) == 0
        and sp.simplify(psi * sp.exp((R - sp.I * S) / lam) - eta * eta_star) == 0
        and sp.simplify(eta * eta_star - n) == 0)
theta = sp.Function('theta', real=True)(t)
rephased = schrodinger_residual(psi * sp.exp(sp.I * theta)) \
    - sp.exp(sp.I * theta) * (schrodinger_residual(psi) - lam * sp.diff(theta, t) * psi)
C.check(MADELUNG, 'rephase', 'a phase e^{iθ(t)} changes Schrödinger’s residual by −λθ′ψ, times e^{iθ}', terms_left([rephased]) == 0)
velocity = [sp.diff(S, x) for x in XS]
euler = [sp.diff(v, t) + sum(w * sp.diff(v, x) for w, x in zip(velocity, XS)) + sp.diff(V + Q, y)
         for v, y in zip(velocity, XS)]
left = terms_left([sp.diff(h_plus, x) - e for x, e in zip(XS, euler)])
C.check(MADELUNG, 'euler', 'with v = ∇S, Euler’s equation ∂v + v·∇v + ∇(V + Q) = 0 is the gradient of Madelung’s '
        'Hamilton–Jacobi residual, component by component, so where it holds H₊ is a function of time alone', left == 0)
c_ = sp.Function('c', real=True)(t)
solved = (schrodinger_residual(psi * sp.exp(sp.I * theta)) / (psi * sp.exp(sp.I * theta))) \
    .subs(sp.Derivative(theta, t), -c_ / lam)
C.check(MADELUNG, 'up_to_time', 'with λθ′ = −c(t), the residual of ψe^{iθ} over itself is c − H₊ + iλ/(2n)·C; so where '
        'continuity holds and Madelung’s Hamilton–Jacobi residual is a function c(t) of time alone, as Euler’s equation, '
        'its gradient, leaves it, ψe^{iθ} solves Schrödinger’s equation',
        terms_left([solved - (c_ - h_plus + sp.I * lam / (2 * n) * c_res)]) == 0)

# ==== part 4: circulations =============================================================================================
mp.mp.dps = 30
lam_value = mp.mpf(7) / 10


def circulation(m1, m2, centre, radius, power=1):
    """∮∇S·dl about the circle |z| = radius for ψ = (z^{m₁}(z − a)^{m₂})^{power} e^{−|z|²}, S = λ arg ψ: the integral over θ
    of λ Im(∂_θψ/ψ), with ∂_θz = iz on the circle and |z|² constant there."""
    def winding_rate(angle):
        z = radius * mp.expj(angle)
        return lam_value * power * mp.im(1j * m1 + 1j * m2 * z / (z - centre))
    return mp.quad(winding_rate, [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi])


cases = [(1, 0, 1, 1), (2, -1, 1, 1), (2, -1, mp.mpf(1) / 4, 2), (3, 2, 1, 5), (0, 1, mp.mpf(1) / 4, 0), (-2, 3, 2, 1)]
found = [(circulation(m1, m2, mp.mpf(1) / 2, radius), enclosed) for m1, m2, radius, enclosed in cases]
in_quanta = [value / (2 * mp.pi * lam_value) for value, _ in found]
half = circulation(1, 0, mp.mpf(1) / 2, 1, power=mp.mpf(1) / 2) / (2 * mp.pi * lam_value)
C.check(CIRCULATION, 'windings', 'for single-valued ψ = z^{m₁}(z − ½)^{m₂}e^{−|z|²}, the circulation of v = ∇S about a '
        'circle is 2πλ times the windings it encloses, a whole number, in six cases; for ψ = z^{1/2}, not '
        'single-valued, it is half a quantum, outside 2πλℤ',
        all(abs(q - enclosed) < mp.mpf('1e-25') for q, (_, enclosed) in zip(in_quanta, found))
        and abs(half - mp.mpf(1) / 2) < mp.mpf('1e-25'),
        detail='; '.join(f'quanta {mp.nstr(q, 6)}' for q in in_quanta) + f'; half-power quanta {mp.nstr(half, 6)}')

# ---- the display: Schrödinger's equation as theorem.schrodinger states it, its coefficients taken from the residual whose
# zeros the polar form reaches; λ = ħ/m is the identification the theorem states with it
f = sp.Function('f')(*XS, t)
residual = sp.expand(schrodinger_residual(f))
time_coefficient = residual.coeff(sp.diff(f, t))
spread_coefficient = -residual.coeff(sp.diff(f, XS[0], 2))
if sp.expand(residual - time_coefficient * sp.diff(f, t) + spread_coefficient * laplacian(f) + V * f) != 0:
    raise SystemExit('the equation display: the residual is not of the form the display sets')
C.display('display.schrodinger.equation', MADELUNG,
          sp.latex(spread_coefficient) + r'\,\nabla^2\psi + V\psi,\qquad \lambda = \hbar/m',
          lhs=sp.latex(time_coefficient) + r'\,\partial_t\psi')

sys.exit(C.finish())
