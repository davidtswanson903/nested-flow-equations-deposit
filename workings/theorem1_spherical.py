#!/usr/bin/env python3
"""Selection (theorem.selection), the bend on the bend family's spherical members: the bend's change reached
directly, and from the field.

A static field g = −N² dt² + γ_ij dx^i dx^j, with N and γ independent of t, has the four-dimensional Ricci tensor
    R⁽⁴⁾_ij = R_ij − D_iD_jN/N,      R⁽⁴⁾_ti = 0,      R⁽⁴⁾_tt = N D²N,
so that, with n = N⁻¹∂_t and Einstein's tensor G = R⁽⁴⁾ − ½ g R⁽⁴⁾, G_nn = ½R and the momentum identity's right side
is −N(G_nn χ_i + G_ij χ^j), χ^j = γ^jk ∂_kχ.

On a spherical member of the bend family, g̃ = dr² + f² dΩ² with U and f functions of r, the family's conditions
R̃_ij = 2ξ ∂_iU ∂_jU and Δ̃U = 0 are
    f″/f = −ξ U′²,      (ff′)′ = 1,      (f²U′)′ = 0.
Re-sliced by T = t − εχ(r, θ, φ), its strain moves by δK_ij = −N D_iD_jχ − (∂_iN ∂_jχ + ∂_jN ∂_iχ), and the momentum
constraint's change δV_i = D^j(δK_ij − γ_ij δK), worked out from that with the three conditions alone, is
    δV_i = 2(1 − ξ) N ∂_iU (∇U·∇χ),      ∇U·∇χ = γ^jk ∂_jU ∂_kχ,
with no other terms, in all three components: the coefficient, solved for, is display.selection.bend_momentum's.

The second routes are written apart from the coordinate code: Cartan's structure equations in an orthonormal coframe,
θ⁰ = N dt, θ¹ = e^U dr, θ² = e^U f dθ, θ³ = e^U f sin θ dφ, the connection solved from dθ^a = −ω^a_b ∧ θ^b and the
curvature taken from Ω^a_b = dω^a_b + ω^a_c ∧ ω^c_b, in four dimensions and in the slice's three, with D_aD_bN taken in
the frame. On the spherical held form, for every U(r) and f(r), they give the static field's curvature again; on the
member, f = ρ with ρ² = r² − ξm² and U′ = −m/ρ², its Einstein tensor gives
    N(G_nn χ_a + G_ab χ^b) = −2(1 − ξ) N ∂_aU (∇U·∇χ),
in frame components, which is −δV by the momentum identity. Each route is shown to tell a planted wrong form apart.

Its steps, each check filed under one:
  step.selection.bend.static_curvature  the static field's curvature, worked at a point for general fields (symbolic
                                        jets with γ(p) = δ, reached by a linear change of coordinates since every
                                        quantity is a tensor); second route the spherical held form by the coframe,
                                        for every U(r) and f(r)
  step.selection.bend.spherical         δV on the spherical members, from the strain's change and the family's
                                        conditions; second route the member's Einstein tensor by the coframe

Writes paper/displays/display.*.tex and workings/out/theorem1_spherical.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import (N3, PAIRS, Checks, christoffel, contract, hessian, hessian_at, inverse_series, momentum,  # noqa: E402
                 raise_index, ricci, ricci_at, truncate, vanishes)

STATIC = 'step.selection.bend.static_curvature'
SPHERICAL = 'step.selection.bend.spherical'

C = Checks('theorem1_spherical', HERE.parent)
xi = sp.Symbol('xi', real=True)
N4 = range(4)


# ---- the stated forms; each display is printed from the function its check uses, unevaluated --------------
def static_space_form(R, DDN, N):
    """R⁽⁴⁾_ij of a static field."""
    return R - DDN / N


def static_time_form(N, D2N):
    """R⁽⁴⁾_tt of a static field."""
    return N * D2N


def static_nn_form(R):
    """G_nn of a static field at K = 0."""
    return R / 2


def tilt_form(N, Gnn, chi_low, Gchi):
    """−N(G_nn χ_i + G_ij χ^j), Gchi = G_ij χ^j."""
    return -N * (Gnn * chi_low + Gchi)


def deltaV_form(N, R, DDN, chi_up, D2N, chi_low, dot=lambda a, b: a * b):
    """The momentum identity's right side, display.selection.bend_momentum_identity's form (theorem1_step2.py)."""
    return -N * dot(R - DDN / N, chi_up) - D2N * chi_low


def deltaK_form(N, DDl, dNi, dNj, dli, dlj):
    """The strain's change, display.selection.bend_strain's form (theorem1_step2.py)."""
    return -N * DDl - (dNi * dlj + dNj * dli)


def bend_deltaV_form(kappa, N, Ui, UdotL):
    """display.selection.bend_momentum's form (theorem1_step2.py); UdotL = ∇U·∇χ = γ^jk ∂_jU ∂_kχ."""
    return kappa * N * Ui * UdotL


def family_conditions_form(f, f1, f2, U1, U2, xi_):
    """The family's conditions on g̃ = dr² + f² dΩ²: f″/f + ξU′², (ff′)′ − 1 and (f²U′)′, each zero on a member."""
    return f2 / f + xi_ * U1**2, f1**2 + f * f2 - 1, 2 * f * f1 * U1 + f**2 * U2


# ---- four-dimensional geometry, in adm.py's conventions --------------------------------------------------------
def christoffel4(g, gi, Y):
    """Γ^k_ij = ½ g^kl (∂_i g_jl + ∂_j g_il − ∂_l g_ij) of a four-metric, as nested lists Gam[k][i][j]."""
    dg = [[[sp.diff(g[i, j], y) for y in Y] for j in N4] for i in N4]
    return [[[sp.Add(*[gi[k, l] * (dg[j][l][i] + dg[i][l][j] - dg[i][j][l]) for l in N4]) / 2
              for j in N4] for i in N4] for k in N4]


def ricci4(Gam, Y, pt=None):
    """R_mn = ∂_a Γ^a_mn − ∂_n Γ^a_am + Γ^a_ab Γ^b_mn − Γ^a_nb Γ^b_am; at the point pt when one is given."""
    at = (lambda e: e.subs(pt)) if pt else (lambda e: e)
    G0 = [[[at(Gam[k][i][j]) for j in N4] for i in N4] for k in N4]
    return sp.Matrix(4, 4, lambda m, n: sp.Add(*[at(sp.diff(Gam[a][m][n], Y[a])) - at(sp.diff(Gam[a][a][m], Y[n]))
                                                 for a in N4])
                     + sp.Add(*[G0[a][a][b] * G0[b][m][n] - G0[a][n][b] * G0[b][a][m] for a in N4 for b in N4]))


def static_field(N, gam):
    """g = −N² dt² + γ_ij dx^i dx^j, t first."""
    g = sp.zeros(4)
    g[0, 0] = -N**2
    g[1:, 1:] = gam
    return g


def einstein_nn(R4, g, gi, N):
    """G_nn = G_tt/N² with G = R⁽⁴⁾ − ½ g R⁽⁴⁾, and G itself."""
    scalar = sp.Add(*[gi[a, b] * R4[a, b] for a in N4 for b in N4])
    G = R4 - g * scalar / 2
    return G[0, 0] / N**2, G


# ---- the static field's curvature at a point ---------------------------------------------------------------------
X = sp.symbols('x1:4', real=True)
t = sp.Symbol('t', real=True)
P0 = {x: 0 for x in X}
n0 = sp.Symbol('n0', positive=True)


def jets():
    """γ = δ + γ1 + γ2 and N = n0 + N1 + N2, with generic first and second derivatives at p."""
    g1, g2 = sp.zeros(3), sp.zeros(3)
    for (i, j) in PAIRS:
        g1[i, j] = g1[j, i] = sp.Add(*[sp.Symbol(f'g{i+1}{j+1}_{k+1}') * X[k] for k in N3])
        c = {}
        for (k, l) in PAIRS:
            c[(k, l)] = c[(l, k)] = sp.Symbol(f'g{i+1}{j+1}_{k+1}{l+1}')
        g2[i, j] = g2[j, i] = sp.Add(*[c[(k, l)] * X[k] * X[l] for k in N3 for l in N3]) / 2
    a = [sp.Symbol(f'n_{k+1}') for k in N3]
    c = {}
    for (k, l) in PAIRS:
        c[(k, l)] = c[(l, k)] = sp.Symbol(f'n_{k+1}{l+1}')
    N1 = sp.Add(*[a[k] * X[k] for k in N3])
    N = n0 + N1 + sp.Add(*[c[(k, l)] * X[k] * X[l] for k in N3 for l in N3]) / 2
    return sp.eye(3) + g1 + g2, g1, N, N1


gam, gam1, N, N1 = jets()
gi = inverse_series(sp.eye(3), gam1, X, d=1)                          # γ⁻¹ exact through degree 1 about p
Gam = [[[truncate(e, X, 1) for e in row] for row in mat] for mat in christoffel(gam, gi, X)]
g4 = static_field(N, gam)
gi4 = sp.zeros(4)
gi4[0, 0] = -truncate(1 / n0**2 - 2 * N1 / n0**3, X, 1)             # −1/N², exact through degree 1 about p
gi4[1:, 1:] = gi
Y4 = (t, *X)
Gam4 = [[[truncate(e, X, 1) for e in row] for row in mat] for mat in christoffel4(g4, gi4, Y4)]
R4 = ricci4(Gam4, Y4, P0)
R0, DDN0, gi0 = ricci_at(Gam, X, P0), hessian_at(N, Gam, X, P0), gi.subs(P0)
D2N0 = contract(gi0, DDN0)
C.check(STATIC, 'series', 'γ⁻¹ and −1/N² are exact through degree 1 about p',
        vanishes((g4 * gi4 - sp.eye(4)).applyfunc(lambda e: truncate(e, X, 1))))
C.check(STATIC, 'space', 'R⁽⁴⁾_ij = R_ij − D_iD_jN/N at a point, for general γ and N',
        vanishes(R4[1:, 1:] - static_space_form(R0, DDN0, n0)))
C.check(STATIC, 'mixed', 'R⁽⁴⁾_ti = 0 at a point, for general γ and N', vanishes(R4[0, 1:]))
C.check(STATIC, 'time', 'R⁽⁴⁾_tt = N D²N at a point, for general γ and N',
        vanishes(R4[0, 0] - static_time_form(n0, D2N0)))
Gnn, G = einstein_nn(R4, g4.subs(P0), gi4.subs(P0), n0)
C.check(STATIC, 'einstein_nn', 'G_nn = G_tt/N² = ½R at a point, for general γ and N',
        vanishes(Gnn - static_nn_form(contract(gi0, R0))))
lv = sp.symbols('l1:4', real=True)                                   # ∂_iχ at p
l_up = raise_index(gi0, lv)
C.check(STATIC, 'momentum', 'the momentum identity’s right side, −N(R_ij − D_iD_jN/N)χ^j − (D²N)χ_i, is '
        '−N(G_nn χ_i + G_ij χ^j) at a point, for general γ, N and χ',
        vanishes([tilt_form(n0, Gnn, lv[i], sp.Add(*[G[i + 1, j + 1] * l_up[j] for j in N3]))
                  - deltaV_form(n0, R0.row(i), DDN0.row(i), l_up, D2N0, lv[i],
                                dot=lambda a, b: sp.Add(*[a[j] * b[j] for j in N3])) for i in N3]))

# ---- the spherical held form, for the first route's bend ----------------------------------------------------------
r, th, ph = Y = sp.symbols('r theta phi', positive=True)
U = sp.Function('U')(r)
f = sp.Function('f')(r)


def held(space):
    """The held form on g̃ = space: N = e^{−U}, γ = e^{2U} g̃ and γ⁻¹."""
    return sp.exp(-U), sp.exp(2 * U) * space, sp.exp(-2 * U) * space.inv()


gt = sp.diag(1, f**2, f**2 * sp.sin(th)**2)
N, gam, gami = held(gt)
Gam = christoffel(gam, gami, Y)

# ---- the bend's change on the spherical members, from the strain's change ----------------------------------------
gti = gt.inv()
Rt = ricci(christoffel(gt, gti, Y), Y)
dUs = sp.Matrix([sp.diff(U, y) for y in Y])
U1, U2 = sp.diff(U, r), sp.diff(U, r, 2)
f1, f2 = sp.diff(f, r), sp.diff(f, r, 2)
cond = family_conditions_form(f, f1, f2, U1, U2, xi)
LapU = contract(gti, hessian(U, christoffel(gt, gti, Y), Y))
C.check(SPHERICAL, 'conditions', 'on g̃ = dr² + f² dΩ², R̃_ij − 2ξ ∂_iU ∂_jU = diag(−2(f″/f + ξU′²), 1 − (ff′)′, '
        '(1 − (ff′)′) sin²θ) and f² Δ̃U = (f²U′)′: the family’s conditions are f″/f = −ξU′², (ff′)′ = 1 and (f²U′)′ = 0',
        vanishes(Rt - 2 * xi * dUs * dUs.T - sp.diag(-2 * cond[0], -cond[1], -cond[1] * sp.sin(th)**2), 'rational')
        and vanishes(f**2 * LapU - cond[2], 'rational'))
chi = sp.Function('chi')(*Y)
dl = [sp.diff(chi, y) for y in Y]
dN = [sp.diff(N, y) for y in Y]
Hl = hessian(chi, Gam, Y)
dK = sp.Matrix(3, 3, lambda i, j: deltaK_form(N, Hl[i, j], dN[i], dN[j], dl[i], dl[j]))
dV = momentum(dK, gami, Gam, Y)
dot = gami[0, 0] * U1 * dl[0]                                         # ∇U·∇χ
kappa = sp.Symbol('kappa')
u1, p, F = sp.symbols('u1 p F', positive=True)
SECOND = {U2: -2 * f1 * U1 / f, f2: -xi * f * U1**2}                 # (f²U′)′ = 0 and f″/f = −ξU′²
FIRST = {U1: u1, f1: p, f: F}
REST = p**2 - (1 + xi * F**2 * u1**2)                                 # (ff′)′ = 1 with f″/f = −ξU′²


def reduced(e):
    """e on the family: its second derivatives by the conditions, then its numerator's remainder on division by
    f′² − (1 + ξf²U′²) as a polynomial in f′."""
    e = e.subs(SECOND).doit().subs(FIRST)
    num = sp.expand(sp.fraction(sp.together(e))[0])
    return sp.expand(sp.rem(num, REST, p))


left = [reduced(dV[i] - bend_deltaV_form(kappa, N, dUs[i], dot)) for i in N3]
k_found = sp.solve(sp.Poly(left[0], *sp.ordered(left[0].atoms(sp.Derivative))).coeffs(), kappa, dict=True)
k_val = sp.factor(k_found[0][kappa]) if len(k_found) == 1 else None
terms = sum(not vanishes(e.subs(kappa, 2 * (1 - xi)), 'rational') for e in left)
C.check(SPHERICAL, 'family', 'on the family, δV_i less 2(1 − ξ)N ∂_iU (∇U·∇χ) leaves no terms, in the r, θ and φ '
        'components, for every χ(r, θ, φ)', terms == 0, detail=f'terms left {terms}')
C.check(SPHERICAL, 'coefficient', 'δV_i = κ N ∂_iU (∇U·∇χ) on the family with κ solved for: κ = 2(1 − ξ), '
        'display.selection.bend_momentum’s coefficient',
        k_val is not None and sp.expand(k_val - 2 * (1 - xi)) == 0, detail=f'κ = {k_val}')

# ---- second routes: Cartan's structure equations in an orthonormal coframe, apart from the coordinate code ---------
def cartan(coframe, Yc, eta):
    """For the coframe θ^a = e^a_μ dx^μ, the rows of `coframe`, orthonormal for the diagonal eta: the frame E_a^μ, the
    connection's frame components w[a][b][c] = ω^a_bc (ω^a_b = ω^a_bc θ^c), solved from dθ^a = −ω^a_b ∧ θ^b with
    ω_ab = −ω_ba as ω_abc = ½(c_abc + c_bca − c_cab), where dθ^a = ½ c^a_bc θ^b ∧ θ^c, and the Ricci tensor's frame
    components from Ω^a_b = dω^a_b + ω^a_c ∧ ω^c_b = ½ R^a_bcd θ^c ∧ θ^d, R_bd = R^a_bad. Returns the frame, w, the
    Ricci tensor, and what must vanish: the torsion dθ^a + ω^a_b ∧ θ^b and ω_ab + ω_ba."""
    n = len(Yc)
    I = range(n)
    E = coframe.inv().T                                                  # E[a, μ] = E_a^μ
    d = [[[sp.diff(coframe[a, nu], Yc[mu]) - sp.diff(coframe[a, mu], Yc[nu]) for nu in I] for mu in I] for a in I]
    c = [[[sp.Add(*[d[a][mu][nu] * E[b, mu] * E[k, nu] for mu in I for nu in I]) for k in I] for b in I] for a in I]
    low = [[[eta[a, a] * c[a][b][k] for k in I] for b in I] for a in I]
    wl = [[[(low[a][b][k] + low[b][k][a] - low[k][a][b]) / 2 for k in I] for b in I] for a in I]
    w = [[[eta[a, a] * wl[a][b][k] for k in I] for b in I] for a in I]
    form = [[[sp.Add(*[w[a][b][k] * coframe[k, mu] for k in I]) for mu in I] for b in I] for a in I]
    torsion = [d[a][mu][nu] + sp.Add(*[form[a][b][mu] * coframe[b, nu] - form[a][b][nu] * coframe[b, mu] for b in I])
               for a in I for mu in I for nu in I]
    metric = [wl[a][b][k] + wl[b][a][k] for a in I for b in I for k in I]
    Om = [[[[sp.diff(form[a][b][nu], Yc[mu]) - sp.diff(form[a][b][mu], Yc[nu])
             + sp.Add(*[form[a][k][mu] * form[k][b][nu] - form[a][k][nu] * form[k][b][mu] for k in I])
             for nu in I] for mu in I] for b in I] for a in I]
    ric = sp.Matrix(n, n, lambda b, k: sp.Add(*[Om[a][b][mu][nu] * E[a, mu] * E[k, nu]
                                                for a in I for mu in I for nu in I]))
    return E, w, ric, torsion + metric


def along(E, Yc, a, F):
    """The frame vector E_a acting on F."""
    return sp.Add(*[E[a, mu] * sp.diff(F, Yc[mu]) for mu in range(len(Yc))])


def frame_hessian(E, w, Yc, F):
    """D_aD_bF = E_a(E_b F) − ω^c_ba E_c F, since ∇_{E_a} E_b = ω^c_ba E_c."""
    n = len(Yc)
    return sp.Matrix(n, n, lambda a, b: along(E, Yc, a, along(E, Yc, b, F))
                     - sp.Add(*[w[k][b][a] * along(E, Yc, k, F) for k in range(n)]))


ETA4 = sp.diag(-1, 1, 1, 1)
Yc = (t, r, th, ph)
lapse = sp.exp(-U)
_, _, sphere, sphere_zero = cartan(sp.diag(1, sp.sin(th)), (th, ph), sp.eye(2))
cof = sp.diag(lapse, sp.exp(U), sp.exp(U) * f, sp.exp(U) * f * sp.sin(th))
E4, w4, Ric4, zero4 = cartan(cof, Yc, ETA4)
E3, w3, Ric3, zero3 = cartan(cof[1:, 1:], Y, sp.eye(3))
C.check(STATIC, 'coframe', 'the coframe’s connection is torsion-free and metric, in four dimensions and in three, and its '
        'curvature has the coordinate route’s sign: the unit sphere’s Ricci tensor is δ_ab',
        vanishes(zero4 + zero3 + sphere_zero, 'rational') and vanishes(sphere - sp.eye(2), 'rational'), route='second')
hessN = frame_hessian(E3, w3, Y, lapse)
lapN = hessN.trace()
Ein4 = Ric4 - ETA4 * sum(ETA4[a, a] * Ric4[a, a] for a in range(4)) / 2
C.check(STATIC, 'coframe_curvature', 'on the spherical held form, for every U(r) and f(r), by Cartan’s structure '
        'equations in the frame: R⁽⁴⁾_ab = R_ab − D_aD_bN/N, R⁽⁴⁾_0a = 0, N²R⁽⁴⁾_00 = R⁽⁴⁾_tt = N D²N and G_00 = G_nn = ½R',
        vanishes(Ric4[1:, 1:] - static_space_form(Ric3, hessN, lapse), 'rational')
        and vanishes(Ric4[0, 1:], 'rational')
        and vanishes(lapse**2 * Ric4[0, 0] - static_time_form(lapse, lapN), 'rational')
        and vanishes(Ein4[0, 0] - static_nn_form(Ric3.trace()), 'rational'), route='second')
grad = [along(E3, Y, a, chi) for a in N3]
C.check(STATIC, 'coframe_momentum', 'on the same, the momentum identity’s right side, −N(R_ab − D_aD_bN/N)χ^b − (D²N)χ_a, '
        'is −N(G_nn χ_a + G_ab χ^b) for every χ(r, θ, φ)',
        vanishes([tilt_form(lapse, Ein4[0, 0], grad[a], sp.Add(*[Ein4[a + 1, b + 1] * grad[b] for b in N3]))
                  - deltaV_form(lapse, Ric3.row(a), hessN.row(a), grad, lapN, grad[a],
                                dot=lambda x, y: sp.Add(*[x[j] * y[j] for j in N3])) for a in N3], 'rational'),
        route='second')
C.check(STATIC, 'coframe_plant', 'the coframe route tells a wrong form apart: R_ab + D_aD_bN/N is not R⁽⁴⁾_ab there',
        not vanishes(Ric4[1:, 1:] - (Ric3 + hessN / lapse), 'rational'), route='second')

# the member, f = ρ with ρ² = r² − ξm² and U′ = −m/ρ², by the same coframe
m = sp.Symbol('m', positive=True)
rho = sp.sqrt(r**2 - xi * m**2)
slope = -m / rho**2
EM, _, RicM, _ = cartan(sp.diag(lapse, sp.exp(U), sp.exp(U) * rho, sp.exp(U) * rho * sp.sin(th)), Yc, ETA4)
EinM = RicM - ETA4 * sum(ETA4[a, a] * RicM[a, a] for a in range(4)) / 2


def member(e):
    """U′, U″ and U‴ replaced by the member's −m/ρ² and its derivatives."""
    for k in (3, 2, 1):
        e = e.subs(sp.Derivative(U, (r, k)), sp.diff(slope, r, k - 1))
    return e


chiM = [along(EM, Yc, a, chi) for a in range(4)]
UM = [along(EM, Yc, a, U) for a in range(4)]
UdotM = sp.Add(*[UM[a] * chiM[a] for a in (1, 2, 3)])


def einstein_left(kappa_):
    """N(G_nn χ_a + G_ab χ^b) less κ' N ∂_aU (∇U·∇χ) on the member, in frame components, κ' = −kappa_."""
    return [member(lapse * (EinM[0, 0] * chiM[a] + sp.Add(*[EinM[a, b] * chiM[b] for b in (1, 2, 3)]))
                   - bend_deltaV_form(-kappa_, lapse, UM[a], UdotM)) for a in (1, 2, 3)]


terms = sum(not vanishes(e, 'rational') for e in einstein_left(2 * (1 - xi)))
C.check(SPHERICAL, 'einstein', 'on the member’s field, by the coframe, N(G_nn χ_a + G_ab χ^b) less −2(1 − ξ)N ∂_aU '
        '(∇U·∇χ) leaves no terms, in the r, θ and φ components, for every χ(r, θ, φ)', terms == 0,
        detail=f'terms left {terms}', route='second')
planted = sum(not vanishes(e, 'rational') for e in einstein_left(2 * (1 + xi)))
C.check(SPHERICAL, 'einstein_plant', 'the route tells a wrong coefficient apart: 2(1 + ξ) in place of 2(1 − ξ) leaves '
        'terms', planted > 0, detail=f'planted terms left {planted}', route='second')

# ---- displays ------------------------------------------------------------------------------------------------------
(dN_, dR, dDDN, dD2N, dRs, dGnn, dllow, dGchi, dUi, dUdL) = sp.symbols(
    'dN dR dDDN dD2N dRs dGnn dllow dGchi dUi dUdL')
NAMES = {dN_: 'N', dR: r'R_{ij}', dDDN: r'D_iD_jN', dD2N: r'D^{2}N', dRs: 'R', dGnn: r'G_{nn}',
         dllow: r'\partial_i\chi', dGchi: r'G_{ij} \chi^{j}', dUi: r'\partial_iU', dUdL: r'(\nabla U\cdot\nabla\chi)'}


def tex(form, *args):
    with sp.evaluate(False):
        e = form(*args)
    return sp.latex(e, symbol_names=NAMES, order='none')


C.display('display.selection.static_ricci_space', STATIC, tex(static_space_form, dR, dDDN, dN_), lhs=r'R^{(4)}_{ij}')
C.display('display.selection.static_ricci_time', STATIC, tex(static_time_form, dN_, dD2N), lhs=r'R^{(4)}_{tt}')
C.display('display.selection.static_einstein_nn', STATIC, tex(static_nn_form, dRs), lhs=r'G_{nn}')
C.display('display.selection.static_momentum', STATIC, tex(tilt_form, dN_, dGnn, dllow, dGchi), lhs=r'\delta V_i')
k_tex = sp.Mul(2, sp.expand(k_val / 2), evaluate=False)
C.display('display.selection.bend_spherical', SPHERICAL, tex(bend_deltaV_form, k_tex, dN_, dUi, dUdL)
          + r', \qquad \nabla U\cdot\nabla\chi = \gamma^{jk}\,\partial_jU\,\partial_k\chi', lhs=r'\delta V_i')
C.display('display.selection.bend_einstein', SPHERICAL,
          tex(bend_deltaV_form, sp.Mul(-2, sp.expand(k_val / 2), evaluate=False), dN_, dUi, dUdL),
          lhs=r'N \left(G_{nn} \partial_i\chi + G_{ij} \chi^{j}\right)')

sys.exit(C.finish())
