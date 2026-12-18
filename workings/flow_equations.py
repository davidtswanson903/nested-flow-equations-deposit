#!/usr/bin/env python3
"""The forms of the system's equations that the class's equations reach: the depth's law, dragging's and the waves'.

The one strain's scalar, vector and transverse-traceless parts each obey a law (definition.depth,
definition.strain_parts). Each law here is the class's equations (definition.strain_class) about flat space at first
order, with the content's energy E, current J and stress S as source through the one coefficient κ (hypothesis.one_strain):
the depth's law the scalar constraint in the held form, dragging the momentum constraint's transverse part, the waves the
balance's transverse-traceless part. The depth's coefficient is −κ/(2 + c₆), so Einstein's member, at c₆ = 0, gives −κ/2,
and the depth's source enters with its mean removed (lemma.solvability); dragging and the waves hold in every member,
the class's further terms being of second order there. With the flow's density written in number or in mass, ρ = mn,
the flow's stress τ_c and potential Q keep their form: τ_c is of degree one in the density and Q of degree zero.

Its steps, each check filed under one:
  step.equations.depth     the scalar constraint on γ = e^{2U}δ, N = e^{−U}, K = 0, for every α, β, ξ, c₆, is
                           e^{−2U}(−ξ|∇U|² − (2 + c₆)∇²U), whose first order gives ∇²U = −κE/(2 + c₆); second route the
                           four-dimensional R_tt of the held form, −∇²U at first order, against the trace-reversed
                           R_tt = κ(E + S)/2 with S small against E
  step.equations.dragging  the momentum constraint on γ = (1 + 2ψ)δ, N = 1 + ν, b = ∇×a + ∇φ at first order is
                           ½∇²(∇×a) plus a gradient, so its transverse part is ½∇²b^⊥; second route the mode identity
                           Σ_j k_j(s_ij − δ_ij tr s) = (|k|²b_i − k_i(k·b))/2 for s = (k bᵀ + b kᵀ)/2, ported from Lean
                           (NestedFlow.StrainParts.strainAmp_divergence)
  step.equations.waves     the balance on γ = δ + h, h a wave along z in its two polarizations, N = 1, b = 0, at first
                           order, for every member, is ½(−∂_t² + ∇²)h_ij = κ times the source's transverse-traceless
                           part, which is −S^TT; second route the four-dimensional R_ij of η + h, −½(−∂_t² + ∇²)h_ij,
                           against the trace-reversed equations' transverse-traceless part
  step.equations.density   τ_c[mn] = m τ_c[n] and Q[mn] = Q[n] for every positive n(x); second route ∇·τ_c = ρ∇Q
                           with ρ = mn in place of n

Writes paper/displays/display.equations.*.tex and workings/out/flow_equations.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import (N3, Checks, christoffel, contract, extrinsic_curvature, hessian, momentum, ricci,  # noqa: E402
                 vanishes)

DEPTH = 'step.equations.depth'
DRAGGING = 'step.equations.dragging'
WAVES = 'step.equations.waves'
DENSITY = 'step.equations.density'

C = Checks('flow_equations', HERE.parent)
N4 = range(4)

t = sp.Symbol('t', real=True)
X = sp.symbols('x1:4', real=True)
eps = sp.Symbol('epsilon', positive=True)
kappa, m, lam = sp.symbols('kappa m lambda', positive=True)
alpha, beta, xi = sp.symbols('alpha beta xi', real=True)
c1, c2, c3, c4, c5, c6 = sp.symbols('c1:7', real=True)


def first_order(e):
    """The coefficient of ε in e, a series in the order of the departure from flat space."""
    return sp.diff(e, eps).subs(eps, 0)


def laplacian(f):
    return sp.Add(*[sp.diff(f, x, 2) for x in X])


def curl(w):
    return [sp.diff(w[2], X[1]) - sp.diff(w[1], X[2]), sp.diff(w[0], X[2]) - sp.diff(w[2], X[0]),
            sp.diff(w[1], X[0]) - sp.diff(w[0], X[1])]


# ---- four-dimensional geometry, the convention of adm.py's three ---------------------------------------------------
def christoffel4(g, gi, Y):
    """Γ^a_bc = ½ g^ad (∂_b g_dc + ∂_c g_db − ∂_d g_bc), as nested lists Gam[a][b][c]."""
    dg = [[[sp.diff(g[i, j], y) for y in Y] for j in N4] for i in N4]                 # dg[i][j][l] = ∂_l g_ij
    return [[[sp.Add(*[gi[a, d] * (dg[d][c][b] + dg[d][b][c] - dg[b][c][d]) for d in N4]) / 2
              for c in N4] for b in N4] for a in N4]


def ricci4(Gam, Y):
    """R_bd = ∂_a Γ^a_db − ∂_d Γ^a_ab + Γ^a_ae Γ^e_db − Γ^a_de Γ^e_ab."""
    return sp.Matrix(4, 4, lambda b, d: sp.Add(*[
        sp.diff(Gam[a][d][b], Y[a]) - sp.diff(Gam[a][a][b], Y[d])
        + sp.Add(*[Gam[a][a][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][a][b] for e in N4]) for a in N4]))


# ==== the depth's law: the scalar constraint in the held form ========================================================
U = sp.Function('U')(*X)
gamma = sp.exp(2 * eps * U) * sp.eye(3)
gamma_inv = sp.exp(-2 * eps * U) * sp.eye(3)
lapse = sp.exp(-eps * U)
Gam = christoffel(gamma, gamma_inv, X)
R = contract(gamma_inv, ricci(Gam, X))
acc = [sp.diff(sp.log(lapse), x) for x in X]
acc_sq = sp.Add(*[gamma_inv[i, j] * acc[i] * acc[j] for i in N3 for j in N3])
lapse_lap = contract(gamma_inv, hessian(lapse, Gam, X))
K0 = sp.zeros(3, 3)
H = (R + alpha * contract(gamma_inv, K0) ** 2 + beta * contract(gamma_inv, K0 * gamma_inv * K0)) / 2 \
    + (1 - xi) * acc_sq + c6 * lapse_lap / lapse
grad_sq = sp.Add(*[sp.diff(U, x) ** 2 for x in X])
whole = sp.exp(-2 * eps * U) * (-xi * eps ** 2 * grad_sq - (2 + c6) * eps * laplacian(U))
C.check(DEPTH, 'held_scalar', 'with K = 0, the scalar constraint on γ = e^{2U}δ, N = e^{−U} is '
        'e^{−2U}(−ξ|∇U|² − (2 + c₆)∇²U) for every U(x) and every α, β, ξ, c₆',
        vanishes(sp.simplify((H - whole) * sp.exp(2 * eps * U)), 'rational'))
H1 = sp.expand(first_order(H))
C.check(DEPTH, 'first_order', 'at first order in U the scalar constraint is −(2 + c₆)∇²U; ξ enters only at second',
        vanishes(H1 + (2 + c6) * laplacian(U)) and not sp.expand(H1).has(xi))
E_, S_ = sp.symbols('E S', real=True)
lapU = sp.Symbol('lapU')
member = sp.solve(sp.Eq(-(2 + c6) * lapU, kappa * E_), lapU)[0] / E_
einstein = member.subs(c6, 0)
C.check(DEPTH, 'coefficient', 'H = κE gives ∇²U = −κE/(2 + c₆), and Einstein\'s member, at c₆ = 0, ∇²U = −κE/2',
        vanishes(member + kappa / (2 + c6)) and vanishes(einstein + kappa / 2))
C.display('display.equations.depth', DEPTH, sp.latex(einstein) + r' \left(E - \bar E\right)', r'\nabla^2 U')

# second route: the held form's four-dimensional R_tt, and the trace-reversed equations for content at rest
Y = (t,) + X
g4 = sp.diag(-sp.exp(-2 * eps * U), *([sp.exp(2 * eps * U)] * 3))
g4i = sp.diag(-sp.exp(2 * eps * U), *([sp.exp(-2 * eps * U)] * 3))
Rtt = ricci4(christoffel4(g4, g4i, Y), Y)[0, 0]
Rtt1 = sp.expand(first_order(Rtt))
C.check(DEPTH, 'four_ricci', 'the held form\'s R_tt is −∇²U at first order in U', vanishes(Rtt1 + laplacian(U)),
        route='second')
# R_μν = κ(T_μν − ½T g_μν) with T_tt = E, T_ij = S_ij and T = −E + S at leading order: R_tt = κ(E + S)/2
source_tt = kappa * (E_ - sp.Rational(1, 2) * (-E_ + S_) * (-1))
route_two = sp.solve(sp.Eq(-lapU, source_tt.subs(S_, 0)), lapU)[0] / E_
C.check(DEPTH, 'four_coefficient', 'R_tt = κ(E + S)/2 with S small against E gives ∇²U = −κE/2, the first route\'s '
        'coefficient at Einstein\'s member', vanishes(source_tt - kappa * (E_ + S_) / 2)
        and vanishes(route_two - einstein), route='second')


# ==== dragging: the momentum constraint's transverse part ===========================================================
a = [sp.Function(f'a{i + 1}')(t, *X) for i in N3]
phi = sp.Function('phi')(t, *X)
psi = sp.Function('psi')(t, *X)
nu = sp.Function('nu')(t, *X)
twirl = curl(a)
b = [eps * (twirl[i] + sp.diff(phi, X[i])) for i in N3]
gamma_v = (1 + 2 * eps * psi) * sp.eye(3)
gamma_v_inv = (1 - 2 * eps * psi + 4 * eps ** 2 * psi ** 2) * sp.eye(3)        # exact through first order
Gam_v = christoffel(gamma_v, gamma_v_inv, X)
b_low = [sp.Add(*[gamma_v[i, j] * b[j] for j in N3]) for i in N3]
Kv = extrinsic_curvature(Gam_v, 1 + eps * nu, b_low, X, dT_g=sp.diff(gamma_v, t))
V1 = [sp.expand(first_order(v)) for v in momentum(Kv, gamma_v_inv, Gam_v, X)]
rest = [V1[i] - laplacian(twirl[i]) / 2 for i in N3]
C.check(DRAGGING, 'gradient_rest', 'at first order D^j(K_ij − γ_ijK) on γ = (1 + 2ψ)δ, N = 1 + ν, b = ∇×a + ∇φ is '
        '½∇²(∇×a) plus a gradient, every field a function of t and x', vanishes(curl(rest)))
C.check(DRAGGING, 'longitudinal_drop', 'b\'s longitudinal part ∇φ and the lapse ν leave no term, and the rulers\' '
        'scalar part only the gradient 2∂_i∂_tψ', vanishes([rest[i] - 2 * sp.diff(psi, X[i], t) for i in N3]))
drag = sp.Rational(1, 2)
C.check(DRAGGING, 'coefficient', 'the transverse part ½∇²b^⊥ = κJ^⊥ gives ∇²b^⊥ = 2κJ^⊥',
        vanishes(kappa / drag - 2 * kappa))
C.display('display.equations.dragging', DRAGGING, sp.latex(kappa / drag) + r'\, J^\perp_i', r'\nabla^2 b^\perp_i')

# second route: the mode identity, ported from Lean (NestedFlow.StrainParts.strainAmp_divergence)
k = sp.symbols('k1:4', real=True)
bh = sp.symbols('b1:4', real=True)
s = sp.Matrix(3, 3, lambda i, j: (k[i] * bh[j] + bh[i] * k[j]) / 2)
k_sq = sp.Add(*[q ** 2 for q in k])
k_dot_b = sp.Add(*[k[i] * bh[i] for i in N3])
C.check(DRAGGING, 'mode_identity', 'ported: Σ_j k_j(s_ij − δ_ij tr s) = (|k|²b_i − k_i(k·b))/2 for '
        's = (k bᵀ + b kᵀ)/2, the transverse part of b times |k|²/2', vanishes(
            [sp.Add(*[k[j] * (s[i, j] - int(i == j) * s.trace()) for j in N3]) - (k_sq * bh[i] - k[i] * k_dot_b) / 2
             for i in N3]), route='second')
mode = sp.exp(sp.I * sp.Add(*[k[i] * X[i] for i in N3]))
b_mode = [bh[i] * mode for i in N3]
K_mode = sp.Matrix(3, 3, lambda i, j: (sp.diff(b_mode[j], X[i]) + sp.diff(b_mode[i], X[j])) / 2)
V_mode = [sp.Add(*[sp.diff(K_mode[i, j], X[j]) for j in N3]) - sp.diff(K_mode.trace(), X[i]) for i in N3]
perp = [bh[i] - k[i] * k_dot_b / k_sq for i in N3]
C.check(DRAGGING, 'mode_constraint', 'on one mode, with ∂ → ik, the momentum constraint\'s left side is '
        '−|k|²b^⊥/2 = ½∇²b^⊥', vanishes([sp.expand(V_mode[i] / mode) + k_sq * perp[i] / 2 for i in N3],
                                          'rational'), route='second')


# ==== the waves: the balance's transverse-traceless part ============================================================
plus = sp.Function('h_plus')(t, X[2])
cross = sp.Function('h_cross')(t, X[2])
h = sp.Matrix([[plus, cross, 0], [cross, -plus, 0], [0, 0, 0]])
gamma_w = sp.eye(3) + eps * h
gamma_w_inv = sp.eye(3) - eps * h + eps ** 2 * h * h                              # exact through first order
Gam_w = christoffel(gamma_w, gamma_w_inv, X)
Kw = extrinsic_curvature(Gam_w, sp.Integer(1), [0, 0, 0], X, dT_g=sp.diff(gamma_w, t))
trK = contract(gamma_w_inv, Kw)
KK = Kw * gamma_w_inv * Kw
terms = (ricci(Gam_w, X) + c1 * trK * Kw + c2 * KK + c3 * gamma_w * trK ** 2
         + c4 * gamma_w * contract(gamma_w_inv, KK))
balance = (sp.diff(Kw, t) - terms).applyfunc(lambda e: sp.expand(first_order(e)))
box = (-sp.diff(h, t, 2) + sp.diff(h, X[2], 2))
C.check(WAVES, 'balance_first', 'on γ = δ + h, h a wave along z in its two polarizations, N = 1, b = 0, the balance\'s '
        '∂_tK_ij − R_ij − (the c₁ to c₄ terms) is ½(−∂_t² + ∇²)h_ij at first order, for every member',
        vanishes(balance - box / 2))
Sm = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'S{min(i, j) + 1}{max(i, j) + 1}', real=True))
P = sp.diag(1, 1, 0)


def tt(A):
    """Λ A = (P A P + P Aᵀ P)/2 − (tr(P A)/2) P, the transverse-traceless part along z (NestedFlow.StrainParts)."""
    return (P * A * P + P * A.T * P) / 2 - (P * A).trace() / 2 * P


source = (S_ - E_) / 2 * sp.eye(3) - Sm
C.check(WAVES, 'source_tt', 'the source\'s transverse-traceless part, Λ(½(S − E)δ − S), is −Λ S: the trace drops',
        vanishes(tt(source) + tt(Sm)))
wave = sp.solve(sp.Eq(sp.Symbol('box') / 2, -kappa * sp.Symbol('STT')), sp.Symbol('box'))[0] / sp.Symbol('STT')
C.check(WAVES, 'coefficient', '½□h^TT = −κS^TT gives □h^TT = −2κS^TT, with □ = −∂_t² + ∇²',
        vanishes(wave + 2 * kappa))
C.display('display.equations.waves', WAVES, sp.latex(wave) + r'\, S^{TT}_{ij}', r'\Box h^{TT}_{ij}')

# second route: the four-dimensional Ricci tensor of η + h, and the trace-reversed equations
g4w = sp.diag(-1, 1, 1, 1)
g4w[1:, 1:] = gamma_w
g4wi = sp.diag(-1, 1, 1, 1)
g4wi[1:, 1:] = gamma_w_inv
R4 = ricci4(christoffel4(g4w, g4wi, Y), Y)
R4_space = sp.Matrix(3, 3, lambda i, j: sp.expand(first_order(R4[i + 1, j + 1])))
C.check(WAVES, 'four_ricci', 'the four-dimensional R_ij of η + h is −½(−∂_t² + ∇²)h_ij at first order',
        vanishes(R4_space + box / 2), route='second')
# R_ij = κ(S_ij − ½T δ_ij) at first order, whose transverse-traceless part is κ S^TT: −½□h^TT = κS^TT
T_trace = -E_ + Sm.trace()
C.check(WAVES, 'four_coefficient', 'the trace-reversed source κ(S_ij − ½Tδ_ij) has transverse-traceless part κΛS, '
        'so □h^TT = −2κS^TT, the first route\'s', vanishes(tt(kappa * (Sm - T_trace / 2 * sp.eye(3))) - kappa * tt(Sm))
        and vanishes(-2 * kappa - wave), route='second')


# ==== the density: number or mass =====================================================================================
n = sp.Function('n', positive=True)(*X)


def closure(f):
    """τ_c = (λ²/4)(∇f∇f/f − I∇²f), the flow's stress, and Q = −(λ²/2)∇²√f/√f, its potential."""
    grad = [sp.diff(f, x) for x in X]
    tau = sp.Matrix(3, 3, lambda i, j: lam ** 2 / 4 * (grad[i] * grad[j] / f - int(i == j) * laplacian(f)))
    return tau, -lam ** 2 / 2 * laplacian(sp.sqrt(f)) / sp.sqrt(f)


tau_n, Q_n = closure(n)
tau_rho, Q_rho = closure(m * n)
C.check(DENSITY, 'degrees', 'τ_c[mn] = m τ_c[n] and Q[mn] = Q[n] for every positive n(x)',
        vanishes(tau_rho - m * tau_n, 'rational') and vanishes(Q_rho - Q_n, 'rational'))
rho = m * n
div = [sp.Add(*[sp.diff(tau_rho[i, j], X[j]) for j in N3]) for i in N3]
C.check(DENSITY, 'force', '∇·τ_c = ρ∇Q with ρ = mn in place of n, for every positive n(x)',
        vanishes([div[i] - rho * sp.diff(Q_rho, X[i]) for i in N3], 'rational'), route='second')

sys.exit(C.finish())
