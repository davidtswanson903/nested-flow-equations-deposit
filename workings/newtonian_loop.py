#!/usr/bin/env python3
"""proposition.loop: the loop. With the flow as the strain's content, Einstein's member closes on Poisson's equation at
leading order in 1/c, and with riding and Schrödinger's equation the pair is the Schrödinger–Newton equation.

The held form with c restored and g̃ flat, ds² = −c²e^{−2U}dt² + e^{2U}δ_ij dx^i dx^j, U = −V/c² with V(t, x) (as
proposition.conservation has it), lapse N = ce^{−U} and no shift. The content is T^{μν} = ρu^μu^ν + τ^{μν}, τ spatial in the slice
(τ^{μν}n_ν = 0), u the flow's four-velocity with three-velocity v. Einstein's member is the class's with α = c₁ = 1,
β = −1, c₂ = −2, c₃ = c₄ = c₅ = c₆ = 0 and ξ = 1, and κ = 8πG/c⁴. Every quantity is expanded in w = 1/c, V, ρ, v and τ
held fixed.

Its steps, each check filed under one:
  step.loop.poisson    the scalar constraint ½(R + K² − K:K) = κE: its terms below order w² vanish, and at order w² it
                       is 2(∇²V − 4πGρ); second route the balance's trace alone, at its leading order w,
                       0 = −D²N + NR + κN(S/2 − 3E/2), which is 3(∇²V − 4πGρ)
  step.loop.stress     the order at which the unresolved stress enters: E is free of τ for every τ spatial in the slice,
                       exactly, so τ enters the scalar constraint at no order; in the balance's trace it enters through
                       S, two orders of w below E's ρc²
  step.loop.closure    with ρ = m|ψ|² and Schrödinger's equation in V, the pair is the Schrödinger–Newton equation
                       iλ∂_tψ = −(λ²/2)∇²ψ + Vψ, λ = ħ/m, m times which is iħ∂_tψ = −(ħ²/2m)∇²ψ + mVψ, with
                       V = −Gm∫|ψ(y)|²/|x − y| d³y; second route that potential solves Poisson's equation, on a
                       Gaussian density, and a point mass's through its flux

Writes paper/displays/display.loop.*.tex, the Schrödinger–Newton equation in λ as proposition.loop states it, and
workings/out/newtonian_loop.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import N3, Checks, christoffel, contract, hessian, ricci  # noqa: E402

POISSON = 'step.loop.poisson'
STRESS = 'step.loop.stress'
CLOSURE = 'step.loop.closure'

C = Checks('newtonian_loop', HERE.parent)
t = sp.Symbol('t', real=True)
X = sp.symbols('x1:4', real=True)
w, G, m, hbar = sp.symbols('w G m hbar', positive=True)        # w = 1/c
V = sp.Function('V')(t, *X)
rho = sp.Function('rho')(t, *X)
v = [sp.Function(f'v{i + 1}')(t, *X) for i in N3]
tau = sp.Matrix(3, 3, lambda i, j: sp.Function(f'tau{min(i, j) + 1}{max(i, j) + 1}')(t, *X))   # τ^{ij}, symmetric
U = -w ** 2 * V
c = 1 / w
kappa = 8 * sp.pi * G * w ** 4
lap = sum(sp.diff(V, x, 2) for x in X)

# ---- the slice -----------------------------------------------------------------------------------------------------
gam = sp.exp(2 * U) * sp.eye(3)
gami = sp.exp(-2 * U) * sp.eye(3)
N = c * sp.exp(-U)
Gam = christoffel(gam, gami, X)
Ric = ricci(Gam, X)
R = sp.simplify(contract(gami, Ric))
K = -sp.diff(gam, t) / (2 * N)                                   # K_ij = −(∂_tγ_ij)/(2N), no shift
Kup = gami * K * gami
trK = contract(gami, K)
KK = contract(K, Kup)

# ---- the content on the slice: u^μ = u^t(1, v), g_μν u^μ u^ν = −c², n_μ = (−N, 0, 0, 0) --------------------------------
ut = 1 / sp.sqrt(sp.exp(-2 * U) - sp.exp(2 * U) * sum(e ** 2 for e in v) * w ** 2)
u_low = [-c ** 2 * sp.exp(-2 * U) * ut] + [sp.exp(2 * U) * ut * e for e in v]                # u_μ
n_up = [1 / N, 0, 0, 0]
tau4 = sp.zeros(4)
for i in N3:
    for j in N3:
        tau4[i + 1, j + 1] = tau[i, j]                              # τ^{μν}, τ^{tν} = 0: spatial in the slice
g4 = sp.diag(-c ** 2 * sp.exp(-2 * U), *[sp.exp(2 * U)] * 3)
tau_low = g4 * tau4 * g4
T_low = sp.Matrix(4, 4, lambda a, b: rho * u_low[a] * u_low[b] + tau_low[a, b])
E = sum(T_low[a, b] * n_up[a] * n_up[b] for a in range(4) for b in range(4))
S_ij = sp.Matrix(3, 3, lambda i, j: T_low[i + 1, j + 1])                                     # γ^μ_i = δ^μ_i, no shift
S = contract(gami, S_ij)


def coefficients(e, lo, hi):
    """e's coefficients of w^lo to w^hi."""
    ser = sp.expand(sp.series(sp.expand(e * w ** (-lo)), w, 0, hi - lo + 1).removeO())
    return {k: sp.simplify(ser.coeff(w, k - lo)) for k in range(lo, hi + 1)}


# ==== step.loop.poisson ==============================================================================================
scalar = (R + trK ** 2 - KK) / 2 - kappa * E
sc = coefficients(sp.expand(scalar), -2, 2)
C.check(POISSON, 'scalar constraint', 'the scalar constraint of Einstein’s member on the held form, ½(R + K² − K:K) = κE '
        'with κ = 8πG/c⁴, has no terms below order 1/c², and at that order it is 2(∇²V − 4πGρ): Poisson’s equation',
        all(sc[k] == 0 for k in range(-2, 2)) and sp.simplify(sc[2] - 2 * (lap - 4 * sp.pi * G * rho)) == 0)
DDN = hessian(N, Gam, X)
balance_trace = -contract(gami, DDN) + N * R + kappa * N * (S / 2 - 3 * E / 2)
bt = coefficients(sp.expand(balance_trace), -1, 1)
C.check(POISSON, 'balance trace', 'the balance’s trace alone, at its leading order 1/c where ∂_tK drops out, '
        '0 = −D²N + NR + κN(S/2 − 3E/2), is 3(∇²V − 4πGρ)', bt[-1] == 0 and bt[0] == 0
        and sp.simplify(bt[1] - 3 * (lap - 4 * sp.pi * G * rho)) == 0, route='second')

# ==== step.loop.stress ===============================================================================================
E_free = not any(E.has(f) for f in tau.atoms(sp.Function))
E_lead = coefficients(E, -2, -2)[-2]
S_tau = coefficients(sp.expand(S), -2, 0)
tr_tau = sum(tau[i, i] for i in N3)
C.check(STRESS, 'energy', 'E = ρc²(u^t e^{−U})² is free of τ for every τ spatial in the slice, exactly, and leads with '
        'ρc², so τ enters the scalar constraint, and Poisson’s equation from it, at no order',
        E_free and sp.simplify(E_lead - rho) == 0)
C.check(STRESS, 'balance', 'in the balance’s trace τ enters through S, whose terms in τ are tr τ at order 1, two orders '
        'of 1/c below E’s ρc²: it would move Poisson’s equation at relative order 1/c²',
        S_tau[-2] == 0 and S_tau[-1] == 0 and sp.simplify(S_tau[0] - sum(rho * e ** 2 for e in v) - tr_tau) == 0
        and sp.simplify(sp.diff(bt[1], tau[0, 0])) == 0, route='second')

# ==== step.loop.closure ==============================================================================================
x = sp.Symbol('x', real=True)
psi = sp.Function('psi')(t, *X)
lam = hbar / m
schrod = sp.I * lam * sp.diff(psi, t) + lam ** 2 / 2 * sum(sp.diff(psi, xx, 2) for xx in X) - V * psi
sn = sp.I * hbar * sp.diff(psi, t) + hbar ** 2 / (2 * m) * sum(sp.diff(psi, xx, 2) for xx in X) - m * V * psi
C.check(CLOSURE, 'pair', 'with ρ = m|ψ|², Poisson’s equation is ∇²V = 4πGm|ψ|², and m times Schrödinger’s equation in V, '
        'iλ∂_tψ = −(λ²/2)∇²ψ + Vψ with λ = ħ/m, is iħ∂_tψ = −(ħ²/2m)∇²ψ + mVψ: the Schrödinger–Newton pair',
        sp.simplify(m * schrod - sn) == 0)
# second route: V = −Gm∫ n(y)/|x − y| d³y solves ∇²V = 4πGm n; for the Gaussian n = e^{−r²} it is −Gm π^{3/2} erf(r)/r
r = sp.Symbol('r', positive=True)
n_g = sp.exp(-r ** 2)
enclosed = 4 * sp.pi * sp.integrate(n_g.subs(r, x) * x ** 2, (x, 0, r))                    # ∫_{|y|<r} n
outside = 4 * sp.pi * sp.integrate(n_g.subs(r, x) * x, (x, r, sp.oo))                     # ∫_{|y|>r} n/|y|
V_g = sp.simplify(-G * m * (enclosed / r + outside))                                       # shells' potential
radial_lap = sp.simplify(sp.diff(r * V_g, r, 2) / r)
point = sp.integrate(sp.integrate(sp.diff(-G * m / r, r) * r ** 2 * sp.sin(sp.Symbol('th')),
                                  (sp.Symbol('th'), 0, sp.pi)), (sp.Symbol('ph'), 0, 2 * sp.pi))
C.check(CLOSURE, 'green', 'the Schrödinger–Newton potential −Gm∫n(y)/|x − y| d³y solves ∇²V = 4πGm n: on the Gaussian '
        'n = e^{−r²}, from its shells, V = −Gmπ^{3/2}erf(r)/r and ∇²V = 4πGm e^{−r²}; and −Gm/r has flux 4πGm through '
        'every sphere', sp.simplify(V_g + G * m * sp.pi ** sp.Rational(3, 2) * sp.erf(r) / r) == 0
        and sp.simplify(radial_lap - 4 * sp.pi * G * m * n_g) == 0 and sp.simplify(point - 4 * sp.pi * G * m) == 0,
        route='second')

# ---- displays ------------------------------------------------------------------------------------------------------
C.display('display.loop.poisson', POISSON, r'4\pi G\rho', lhs=r'\nabla^2 V')
lead = sp.simplify(sc[2] / (lap - 4 * sp.pi * G * rho))
C.display('display.loop.scalar_order', POISSON, sp.latex(lead) + r'\,(\nabla^2V - 4\pi G\rho) + O(c^{-2})',
          lhs=r'c^2\big(\tfrac12(R + K^2 - K^i{}_jK^j{}_i) - \kappa E\big)')
# the Schrödinger–Newton equation in λ, its coefficients taken from Schrödinger's residual checked above, with ħ = λm
lam_symbol = sp.Symbol('lambda', positive=True)
in_lambda = sp.expand(schrod.subs(hbar, lam_symbol * m))
time_coefficient = in_lambda.coeff(sp.diff(psi, t))
spread_coefficient = -in_lambda.coeff(sp.diff(psi, X[0], 2))
if sp.expand(in_lambda - time_coefficient * sp.diff(psi, t)
             + spread_coefficient * sum(sp.diff(psi, xx, 2) for xx in X) + V * psi) != 0:
    raise SystemExit('the loop display: the residual is not of the form the display sets')
C.display('display.loop.schrodinger_newton', CLOSURE,
          sp.latex(spread_coefficient) + r'\,\nabla^2\psi + V\psi,\qquad \nabla^2V = 4\pi Gm|\psi|^2',
          lhs=sp.latex(time_coefficient) + r'\,\partial_t\psi')

sys.exit(C.finish())
