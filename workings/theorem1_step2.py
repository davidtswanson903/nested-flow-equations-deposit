#!/usr/bin/env python3
"""Selection (theorem.selection), the bend.

A static slicing (N, γ), with b = 0 and K = 0, is re-sliced by T = t − εχ(x). To first order in ε
    δγ = 0,   δN = 0,   δK_ij = −N D_iD_jχ − (∂_iN ∂_jχ + ∂_jN ∂_iχ),
and the momentum constraint V_i = D^jK_ij − D_iK changes by
    δV_i = −N (R_ij − D_iD_jN/N) χ^j − (D²N) χ_i,          χ^j = γ^jk ∂_kχ.
For γ = e^{2U} g̃ and N = e^{−U}
    R_ij − D_iD_jN/N = R̃_ij − 2 ∂_iU ∂_jU − g̃_ij Δ̃U,      D²N = −N e^{−2U} Δ̃U,
so that
    δV_i = −N (R̃_ij − 2 ∂_iU ∂_jU) χ^j + 2N e^{−2U} (Δ̃U) χ_i.
On the bend family R̃_ij = 2ξ ∂_iU ∂_jU the contracted Bianchi identity gives 2ξ (Δ̃U) ∂_jU = 0, so
Δ̃U = 0 wherever ξ ≠ 0 and ∇U ≠ 0, and there
    δV_i = 2(1 − ξ) N ∂_iU (∇U·∇χ),            ∇U·∇χ = γ^jk ∂_jU ∂_kχ,
which vanishes for every χ only at ξ = 1. At ξ = 0 the conformal form keeps 2N e^{−2U}(Δ̃U)χ_i, and δV
vanishes for every χ only where ∇U = 0.

Its steps, each worked at a point for general fields on two data sets (symbolic jets
with γ(p) = δ, reached by a linear change of coordinates since every quantity is a tensor, and random
rational jets with γ(p) a random positive matrix), and reached a second way on one member computed as
whole fields, g̃ = dr² + ρ² dΩ², ρ² = r² − ξm², U′ = −m/ρ²:
  step.selection.bend.strain        δK from the re-sliced ADM data
  step.selection.bend.momentum      the δV identity
  step.selection.bend.conformal     the held form's identities
  step.selection.bend.bianchi       Δ̃U = 0 on the bend family
  step.selection.bend.result        δV on the bend family, and ξ = 1
  step.selection.bend.member        the explicit member, Schwarzschild at ξ = 1
  step.selection.bend.stated_class  the class as §3 states it, on the member (for open.static_sector); second route
                                    the member's four-dimensional Einstein tensor, by Christoffel symbols of the first
                                    kind and the whole Riemann tensor written apart from adm.py, projected on the
                                    normal n = N⁻¹∂_t and on the slice

Writes paper/displays/display.*.tex and workings/out/theorem1_step2.json; exits 1 on any failure.
"""
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import (N3, PAIRS, TRIPLES, Checks, add, christoffel, christoffel_at, contract, divergence_at,  # noqa: E402
                 extrinsic_curvature, hessian, hessian_at, inverse_series, momentum, momentum_at,
                 raise_index, ricci, ricci_at, truncate, truncate_matrix, vanishes)

STRAIN = 'step.selection.bend.strain'
MOMENTUM = 'step.selection.bend.momentum'
CONFORMAL = 'step.selection.bend.conformal'
BIANCHI = 'step.selection.bend.bianchi'
RESULT = 'step.selection.bend.result'
MEMBER = 'step.selection.bend.member'
STATED = 'step.selection.bend.stated_class'

C = Checks('theorem1_step2', HERE.parent)
X = sp.symbols('x1:4', real=True)
P0 = {x: 0 for x in X}
eps = sp.Symbol('epsilon', real=True)
xi = sp.Symbol('xi', real=True)
E = sp.Symbol('E', positive=True)                      # e^{U} where it is kept whole
rng = random.Random(20261210)


# ---- the stated forms; each display is printed from the function its check uses, unevaluated --------
def deltaK_form(N, DDl, dNi, dNj, dli, dlj):
    return -N * DDl - (dNi * dlj + dNj * dli)


def deltaV_form(N, R, DDN, chi_up, D2N, chi_low, dot=lambda a, b: a * b):
    """dot contracts the row (R − DDN/N)_i· with χ^·; for the display it is a plain product."""
    return -N * dot(R - DDN / N, chi_up) - D2N * chi_low


def conformal_Q_form(Rt, UiUj, gt, LapU):
    return add(Rt, -2 * UiUj, -(gt * LapU))


def conformal_D2N_form(N, E2, LapU):
    """E2 = e^{−2U}."""
    return -N * E2 * LapU


def conformal_deltaV_form(N, Rt, UU, chi_up, E2, LapU, chi_low, dot=lambda a, b: a * b):
    return add(-N * dot(add(Rt, -2 * UU), chi_up), 2 * N * E2 * LapU * chi_low)


def bend_deltaV_form(kappa, N, Ui, UdotL):
    """UdotL = ∇U·∇χ = γ^jk ∂_jU ∂_kχ."""
    return kappa * N * Ui * UdotL


def balance_miss_form(xi_, N, UiUj):
    """The stated balance's miss at K = 0 on a bend member."""
    return 2 * (xi_ - 1) * N * UiUj


def scalar_miss_form(xi_, E2, Up2):
    """The stated scalar constraint's miss at K = 0 on a bend member, ½R; E2 = e^{−2U}, Up2 = U′²."""
    return (xi_ - 1) * E2 * Up2


def row_dot(a, b):
    return sp.Add(*[a[j] * b[j] for j in N3])


# ---- jets ----------------------------------------------------------------------------------------
def rq():
    return sp.Rational(rng.randint(-5, 5), rng.randint(2, 7))


def random_spd():
    M = sp.Matrix(3, 3, lambda i, j: sp.Rational(rng.randint(-3, 3), rng.randint(1, 4)))
    return M * M.T + sp.eye(3)


def matrix_field(tag, A0, rand=False):
    """A0 + A1 + A2: a symmetric field with value A0 at p and generic first and second derivatives there."""
    A1, A2 = sp.zeros(3), sp.zeros(3)
    for (i, j) in PAIRS:
        a = [rq() if rand else sp.Symbol(f'{tag}{i+1}{j+1}_{k+1}') for k in N3]
        A1[i, j] = A1[j, i] = sp.Add(*[a[k] * X[k] for k in N3])
        c = {}
        for (k, l) in PAIRS:
            c[(k, l)] = c[(l, k)] = rq() if rand else sp.Symbol(f'{tag}{i+1}{j+1}_{k+1}{l+1}')
        A2[i, j] = A2[j, i] = sp.Add(*[c[(k, l)] * X[k] * X[l] for k in N3 for l in N3]) / 2
    return A0 + A1 + A2, A1


def scalar_field(tag, f0, order, rand=False):
    """f0 plus terms through `order`, with generic coefficients at p."""
    a = [rq() if rand else sp.Symbol(f'{tag}_{k+1}') for k in N3]
    f = f0 + sp.Add(*[a[k] * X[k] for k in N3])
    if order >= 2:
        c = {}
        for (k, l) in PAIRS:
            c[(k, l)] = c[(l, k)] = rq() if rand else sp.Symbol(f'{tag}_{k+1}{l+1}')
        f += sp.Add(*[c[(k, l)] * X[k] * X[l] for k in N3 for l in N3]) / 2
    if order >= 3:
        d = {t: (rq() if rand else sp.Symbol('%s_%d%d%d' % (tag, t[0] + 1, t[1] + 1, t[2] + 1))) for t in TRIPLES}
        f += sp.Add(*[d[tuple(sorted((i, j, k)))] * X[i] * X[j] * X[k] for i in N3 for j in N3 for k in N3]) / 6
    return f


def connection(g, g1):
    """γ^−1 and Γ, each exact through degree 1 about p."""
    gi = inverse_series(g.subs(P0), g1, X, d=1)
    Gam = [[[truncate(e, X, 1) for e in row] for row in mat] for mat in christoffel(g, gi, X)]
    return gi, Gam


# ---- δK and the δV identity at a point -------------------------------------------------
n0 = sp.Symbol('n0', positive=True)
DATA = []
g, g1 = matrix_field('g', sp.eye(3))
DATA.append(('symbolic', 'symbolic jets, γ(p) = δ', g, g1, scalar_field('n', n0, 2), scalar_field('l', 0, 3)))
g, g1 = matrix_field('g', random_spd(), rand=True)
DATA.append(('random', 'random rational jets', g, g1, scalar_field('n', sp.Rational(rng.randint(2, 9), rng.randint(2, 5)), 2, True),
             scalar_field('l', 0, 3, True)))

for tag, name, g, g1, N, chi in DATA:
    gi, Gam = connection(g, g1)
    C.check(STRAIN, f'series_{tag}', f'γ^−1 is exact through degree 1 about p ({name})',
            vanishes(truncate_matrix(g * gi - sp.eye(3), X, 1)))
    dl = [sp.diff(chi, x) for x in X]
    dN = [sp.diff(N, x) for x in X]
    # the refoliation T = t − εχ:  γ' = γ − ε²N² ∂χ∂χ,  b'_i = −εN² ∂_iχ,  N'² = N² + b'_i b'^i
    ell = sp.Matrix(dl)
    bp = [-eps * N**2 * dl[i] for i in N3]
    gp = g - eps**2 * N**2 * ell * ell.T
    u = gi * ell
    gpi = gi + eps**2 * N**2 * (u * u.T) / (1 - eps**2 * N**2 * (ell.T * gi * ell)[0])   # Sherman–Morrison
    Np0 = sp.sqrt((N**2 + sp.Add(*[bp[i] * gpi[i, j] * bp[j] for i in N3 for j in N3])).subs(P0))
    Gp0 = christoffel_at(gp, gpi, X, P0)
    bp0 = [e.subs(P0) for e in bp]
    Dbp0 = sp.Matrix(3, 3, lambda i, j: sp.diff(bp[j], X[i]).subs(P0) - sp.Add(*[Gp0[k][i][j] * bp0[k] for k in N3]))
    Kp0 = (Dbp0 + Dbp0.T) / (2 * Np0)
    C.check(STRAIN, f'first_order_{tag}', f'δγ = 0, δN = 0 and K = 0 at ε = 0 ({name})',
            vanishes(gp.diff(eps).subs(eps, 0)) and vanishes(Np0.diff(eps).subs(eps, 0), 'rational')
            and vanishes(Kp0.subs(eps, 0)))
    # δK is needed through degree 1 about p, so its factors are cut there first
    N1, dl1 = truncate(N, X, 1), [truncate(e, X, 1) for e in dl]
    DDl = sp.Matrix(3, 3, lambda i, j: truncate(sp.diff(chi, X[i], X[j])
                                                - sp.Add(*[Gam[k][i][j] * dl1[k] for k in N3]), X, 1))
    dK = sp.Matrix(3, 3, lambda i, j: truncate(deltaK_form(N1, DDl[i, j], dN[i], dN[j], dl1[i], dl1[j]), X, 1))
    dK0 = Kp0.diff(eps).subs(eps, 0)
    C.check(STRAIN, f'strain_{tag}', f'the re-sliced ADM data give δK_ij = −N D_iD_jχ − (∂_iN ∂_jχ + ∂_jN ∂_iχ) ({name})',
            vanishes(dK0 - dK.subs(P0), 'rational'))
    dV = momentum_at(dK, gi, Gam, X, P0)
    R0, DDN0, gi0, N0 = ricci_at(Gam, X, P0), hessian_at(N, Gam, X, P0), gi.subs(P0), N.subs(P0)
    l_low = [e.subs(P0) for e in dl]
    l_up = raise_index(gi0, l_low)
    D2N0 = contract(gi0, DDN0)
    rhs = [deltaV_form(N0, R0.row(i), DDN0.row(i), l_up, D2N0, l_low[i], dot=row_dot) for i in N3]
    C.check(MOMENTUM, f'identity_{tag}', f'δV_i = −N(R_ij − D_iD_jN/N)χ^j − (D²N)χ_i ({name})',
            vanishes([dV[i] - rhs[i] for i in N3]))


# ---- the held form's identities at a point ---------------------------------------------------------
def exp_series(c, Uh):
    """e^{c Û} through degree 2, with Û = U − U(p)."""
    return truncate(1 + c * Uh + (c * Uh)**2 / 2, X, 2)


CONF = []
gt, gt1 = matrix_field('s', sp.eye(3))
CONF.append(('symbolic', 'symbolic jets, g̃(p) = δ', gt, gt1, scalar_field('u', 0, 2)))
gt, gt1 = matrix_field('s', random_spd(), rand=True)
CONF.append(('random', 'random rational jets', gt, gt1, scalar_field('u', 0, 2, True)))
for tag, name, gt, gt1, Uh in CONF:
    gam = truncate_matrix(E**2 * exp_series(2, Uh) * gt, X, 2)        # γ = e^{2U} g̃, e^{U(p)} = E
    N = exp_series(-1, Uh) / E                                         # N = e^{−U}
    gi, Gam = connection(gam, truncate_matrix(gam, X, 1) - gam.subs(P0))
    gti, Gt = connection(gt, gt1)
    R0, DDN0, N0, gi0 = ricci_at(Gam, X, P0), hessian_at(N, Gam, X, P0), N.subs(P0), gi.subs(P0)
    Rt0, gt0, gti0 = ricci_at(Gt, X, P0), gt.subs(P0), gti.subs(P0)
    dU = [sp.diff(Uh, x).subs(P0) for x in X]
    LapU = contract(gti0, hessian_at(Uh, Gt, X, P0))
    Q = sp.Matrix(3, 3, lambda i, j: conformal_Q_form(Rt0[i, j], dU[i] * dU[j], gt0[i, j], LapU))
    C.check(CONFORMAL, f'ricci_{tag}', f'R_ij − D_iD_jN/N = R̃_ij − 2∂_iU∂_jU − g̃_ij Δ̃U ({name})',
            vanishes(R0 - DDN0 / N0 - Q))
    C.check(CONFORMAL, f'laplacian_{tag}', f'D²N = −N e^(−2U) Δ̃U ({name})',
            vanishes(contract(gi0, DDN0) - conformal_D2N_form(N0, E**-2, LapU)))

# ---- the bend family ---------------------------------------------------------------------------------
gt, gt1 = matrix_field('s', sp.eye(3))
Uh = scalar_field('u', 0, 2)
gti, Gt = connection(gt, gt1)
dU = [sp.diff(Uh, x) for x in X]
grad2 = truncate(sp.Add(*[gti[k, l] * dU[k] * dU[l] for k in N3 for l in N3]), X, 1)
T = sp.Matrix(3, 3, lambda i, j: truncate(2 * xi * (dU[i] * dU[j] - gt[i, j] * grad2 / 2), X, 1))
div = divergence_at(T, gti, Gt, X, P0)
LapU = contract(gti.subs(P0), hessian_at(Uh, Gt, X, P0))
C.check(BIANCHI, 'divergence', '∇̃^i[2ξ(∂_iU ∂_jU − ½ g̃_ij |∇̃U|²)] = 2ξ (Δ̃U) ∂_jU, which the contracted Bianchi identity sets to zero',
        vanishes([div[j] - 2 * xi * LapU * dU[j].subs(P0) for j in N3]))

Nn = sp.Symbol('N', positive=True)
Uv = sp.symbols('U1:4', real=True)                     # ∂_iU
lv = sp.symbols('l1:4', real=True)                     # ∂_iχ
L = sp.Symbol('L', real=True)                          # Δ̃U
sg = sp.symbols('s11 s12 s13 s22 s23 s33', real=True)
gM = sp.Matrix(3, 3, lambda i, j: sg[PAIRS.index((min(i, j), max(i, j)))])
Rs = {(i, j): sp.Symbol(f'R{i+1}{j+1}', real=True) for (i, j) in PAIRS}
RtM = sp.Matrix(3, 3, lambda i, j: Rs[(min(i, j), max(i, j))])
gamI = gM.adjugate() / gM.det() / E**2                 # γ^ij = e^{−2U} g̃^ij
l_up = raise_index(gamI, lv)
Qs = sp.Matrix(3, 3, lambda i, j: conformal_Q_form(RtM[i, j], Uv[i] * Uv[j], gM[i, j], L))
UUM = sp.Matrix(3, 3, lambda i, j: Uv[i] * Uv[j])
# S2.3 gives R − DDN/N as Q whole, so Q goes in as R with DDN = 0
dVs = [deltaV_form(Nn, Qs.row(i), sp.zeros(1, 3), l_up, conformal_D2N_form(Nn, E**-2, L), lv[i], dot=row_dot)
       for i in N3]
conf = [conformal_deltaV_form(Nn, RtM.row(i), UUM.row(i), l_up, E**-2, L, lv[i], dot=row_dot) for i in N3]
C.check(RESULT, 'conformal_form', 'the δV identity and the held form’s give δV_i = −N(R̃_ij − 2∂_iU∂_jU)χ^j + 2N e^(−2U)(Δ̃U)χ_i',
        vanishes([dVs[i] - conf[i] for i in N3], 'rational'))
bend = {**{Rs[(i, j)]: 2 * xi * Uv[i] * Uv[j] for (i, j) in PAIRS}, L: 0}
UdotL = sp.Add(*[gamI[j, k] * Uv[j] * lv[k] for j in N3 for k in N3])
kappa = sp.Symbol('kappa')
ksol = sp.solve(sp.together(conf[0].subs(bend) - bend_deltaV_form(kappa, Nn, Uv[0], UdotL)), kappa)
kappa_val = sp.simplify(ksol[0]) if len(ksol) == 1 else None
C.check(RESULT, 'bend_family', 'on the bend family δV_i = κ N ∂_iU (∇U·∇χ) with κ solved for: κ = 2(1 − ξ)',
        kappa_val is not None and sp.expand(kappa_val - 2 * (1 - xi)) == 0
        and vanishes([conf[i].subs(bend) - bend_deltaV_form(kappa_val, Nn, Uv[i], UdotL) for i in N3], 'rational'),
        detail=f'κ = {kappa_val}')
xi_roots = sp.solve(kappa_val, xi)
C.check(RESULT, 'static_parameter', 'κ vanishes only at ξ = 1, so δV vanishes for every χ only there',
        xi_roots == [1], detail=f'roots {xi_roots}')
# At ξ = 0 the family has R̃ = 0, the Bianchi identity says nothing, and Δ̃U stays in δV. With g̃(p) = δ, reached by a
# linear change of coordinates, δV_i = M_ik ∂_kχ, and M = 0 forces ∇U = 0 and Δ̃U = 0.
flat_ = {**{Rs[(i, j)]: 0 for (i, j) in PAIRS}, **dict(zip(sg, (1, 0, 0, 1, 0, 1)))}
xi0 = sp.solve([sp.diff(conf[i].subs(flat_), lv[k]) for i in N3 for k in N3], [*Uv, L], dict=True)
C.check(RESULT, 'xi_zero', 'at ξ = 0, where R̃ = 0 and Δ̃U is free, δV vanishes for every χ only where ∇U = 0 and Δ̃U = 0',
        xi0 == [{**dict.fromkeys(Uv, 0), L: 0}], detail=f'solutions {xi0}')

# ---- an explicit member, as whole fields ---------------------------------------------------------------
r, th, ph = Y = sp.symbols('r theta phi', positive=True)
m = sp.Symbol('m', positive=True)
U = sp.Function('U')(r)
rho2 = r**2 - xi * m**2
gt = sp.diag(1, rho2, rho2 * sp.sin(th)**2)
gti = sp.diag(1, 1 / rho2, 1 / (rho2 * sp.sin(th)**2))
U1 = -m / rho2
U2 = sp.diff(U1, r)
U3 = sp.diff(U2, r)
Ufree = sp.symbols('Uprime1:4', real=True)


def on(e, shell=True):
    """U's derivatives replaced (on the member by U′ = −m/ρ² and its derivatives, else by free symbols),
    then e^{U} by E."""
    vals = (U1, U2, U3) if shell else Ufree
    for k in (3, 2, 1):
        e = e.subs(sp.Derivative(U, (r, k)), vals[k - 1])
    return e.subs(U, sp.log(E))


dUs = sp.Matrix([sp.diff(U, y) for y in Y])
Gt = christoffel(gt, gti, Y)
C.check(MEMBER, 'ricci', 'R̃_ij = 2ξ ∂_iU ∂_jU on the member', vanishes((ricci(Gt, Y) - 2 * xi * dUs * dUs.T).applyfunc(on), 'rational'))
C.check(BIANCHI, 'member', 'Δ̃U = 0 on the member', vanishes(on(contract(gti, hessian(U, Gt, Y))), 'rational'),
        route='second')
Us = sp.log((r + m) / (r - m)) / 2
Ra = r + m
C.check(MEMBER, 'potential', 'at ξ = 1, U = ½ log((r + m)/(r − m)) solves U′ = −m/ρ²', vanishes(sp.diff(Us, r) - U1.subs(xi, 1), 'rational'))
C.check(MEMBER, 'schwarzschild', 'at ξ = 1, N² = 1 − 2m/R, γ_rr = (1 − 2m/R)^−1, γ_θθ = R² with R = r + m',
        vanishes([sp.exp(-2 * Us) - (1 - 2 * m / Ra), sp.exp(2 * Us) - 1 / (1 - 2 * m / Ra),
                  sp.exp(2 * Us) * (r**2 - m**2) - Ra**2], 'rational'))
gam = sp.exp(2 * U) * gt
gami = sp.exp(-2 * U) * gti
N = sp.exp(-U)
Gam = christoffel(gam, gami, Y)
DDN = hessian(N, Gam, Y)
C.check(CONFORMAL, 'member_ricci', 'R_ij − D_iD_jN/N = 2(ξ − 1) ∂_iU ∂_jU on the member, computed whole',
        vanishes((ricci(Gam, Y) - DDN / N - 2 * (xi - 1) * dUs * dUs.T).applyfunc(on), 'rational'), route='second')
C.check(CONFORMAL, 'member_laplacian', 'D²N = 0 on the member, computed whole',
        vanishes(on(contract(gami, DDN)), 'rational'), route='second')
# the class's balance and scalar constraint as §3 states them, at K = 0 in vacuum, on this member
C.check(STATED, 'misses', 'at K = 0 the stated balance misses by 2(ξ − 1)N ∂_iU ∂_jU and H = ½R by (ξ − 1)e^(−2U) U′²',
        vanishes((-DDN + N * ricci(Gam, Y) - balance_miss_form(xi, N, dUs * dUs.T)).applyfunc(on), 'rational')
        and vanishes(on(contract(gami, ricci(Gam, Y)) / 2 - scalar_miss_form(xi, sp.exp(-2 * U), sp.diff(U, r)**2)),
                     'rational'),
        detail='so the bend family with ξ ≠ 1 is no static sector of the class as stated')


# second route: the member's four-dimensional Einstein tensor, by coordinate code of its own
def first_kind(g, Yc):
    """Γ_λμν = ½(∂_ν g_λμ + ∂_μ g_λν − ∂_λ g_μν), the Christoffel symbols of the first kind, as F[λ][μ][ν]."""
    n = len(Yc)
    return [[[(sp.diff(g[la, mu], Yc[nu]) + sp.diff(g[la, nu], Yc[mu]) - sp.diff(g[mu, nu], Yc[la])) / 2
              for nu in range(n)] for mu in range(n)] for la in range(n)]


def riemann_whole(g, Yc):
    """R^ρ_σμν = ∂_μΓ^ρ_νσ − ∂_νΓ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ − Γ^ρ_νλ Γ^λ_μσ, every component, with Γ^ρ_μν = g^ρλ Γ_λμν;
    and the inverse metric."""
    n = len(Yc)
    gi = g.inv()
    F = first_kind(g, Yc)
    S = [[[sp.Add(*[gi[rh, la] * F[la][mu][nu] for la in range(n)]) for nu in range(n)] for mu in range(n)]
         for rh in range(n)]
    out = {}
    for rh in range(n):
        for s in range(n):
            for mu in range(n):
                for nu in range(n):
                    out[rh, s, mu, nu] = (sp.diff(S[rh][nu][s], Yc[mu]) - sp.diff(S[rh][mu][s], Yc[nu])
                                          + sp.Add(*[S[rh][mu][la] * S[la][nu][s] - S[rh][nu][la] * S[la][mu][s]
                                                     for la in range(n)]))
    return out, gi


tc = sp.Symbol('t', real=True)
Yc = (tc,) + tuple(Y)
g4m = sp.diag(-sp.exp(-2 * U), sp.exp(2 * U) * gt[0, 0], sp.exp(2 * U) * gt[1, 1], sp.exp(2 * U) * gt[2, 2])
Rm4, g4mi = riemann_whole(g4m, Yc)
Ric4m = sp.Matrix(4, 4, lambda s, nu: sp.Add(*[Rm4[rh, s, rh, nu] for rh in range(4)]))       # R_σν = R^ρ_σρν
Ein4m = Ric4m - g4m * sp.Add(*[g4mi[a, b] * Ric4m[a, b] for a in range(4) for b in range(4)]) / 2
normal = [1 / N, 0, 0, 0]                                                                       # n^μ, N = e^{−U}
Gnn4 = sp.Add(*[Ein4m[a, b] * normal[a] * normal[b] for a in range(4) for b in range(4)])
slice_part = Ein4m[1:, 1:] - g4m[1:, 1:] * sp.Add(*[g4mi[a, b] * Ein4m[a, b] for a in range(4) for b in range(4)]) / 2


def on_member(e):
    """U′ and U″ replaced by the member's −m/ρ² and its derivative."""
    return e.subs(sp.Derivative(U, (r, 2)), U2).subs(sp.Derivative(U, r), U1)


C.check(STATED, 'einstein', 'from the member’s four-dimensional Einstein tensor, by coordinate code of its own: on the '
        'slice N R⁽⁴⁾_ij = N(G_ij − ½γ_ij G) = 2(ξ − 1)N ∂_iU ∂_jU, and on the normal G_nn = (ξ − 1)e^(−2U) U′², the '
        'balance’s and the scalar constraint’s misses by the static field’s curvature',
        vanishes((N * slice_part - balance_miss_form(xi, N, dUs * dUs.T)).applyfunc(on_member), 'rational')
        and vanishes(on_member(Gnn4 - scalar_miss_form(xi, sp.exp(-2 * U), sp.diff(U, r)**2)), 'rational'),
        route='second')
C.check(STATED, 'einstein_plant', 'the route tells a wrong form apart: (ξ + 1)e^(−2U) U′² is not G_nn on the member',
        not vanishes(on_member(Gnn4 - scalar_miss_form(-xi, -sp.exp(-2 * U), sp.diff(U, r)**2)), 'rational'),
        route='second')
chi = sp.Function('chi')(*Y)
ell = sp.Matrix([sp.diff(chi, y) for y in Y])
bp = [-eps * N**2 * ell[i] for i in N3]
gp = gam - eps**2 * N**2 * ell * ell.T
u = gami * ell
gpi = gami + eps**2 * N**2 * (u * u.T) / (1 - eps**2 * N**2 * (ell.T * gami * ell)[0])
Np = sp.sqrt(N**2 + sp.Add(*[bp[i] * gpi[i, j] * bp[j] for i in N3 for j in N3]))
dK = extrinsic_curvature(christoffel(gp, gpi, Y), Np, bp, Y).diff(eps).subs(eps, 0)
Hl = hessian(chi, Gam, Y)
dKf = sp.Matrix(3, 3, lambda i, j: deltaK_form(N, Hl[i, j], sp.diff(N, Y[i]), sp.diff(N, Y[j]), ell[i], ell[j]))
C.check(STRAIN, 'member', 'the re-sliced member gives δK_ij = −N D_iD_jχ − (∂_iN ∂_jχ + ∂_jN ∂_iχ) for every χ and U',
        vanishes((dK - dKf).applyfunc(lambda e: on(e, shell=False)), 'rational'), route='second')
dV = momentum(dKf, gami, Gam, Y)
expected = [bend_deltaV_form(kappa_val, N, sp.diff(U, r), gami[0, 0] * sp.diff(U, r) * sp.diff(chi, r)), 0, 0]
C.check(RESULT, 'member', 'the member’s momentum constraint, computed directly, gives δV = (κ e^(−3U) U′² ∂_rχ, 0, 0) for every χ(r, θ, φ)',
        vanishes([on(dV[i] - expected[i]) for i in N3], 'rational'), route='second')

# ---- displays --------------------------------------------------------------------------------------------------
(dN_, dDDl, ddNi, ddNj, ddli, ddlj, dR, dDDN, dlup, dD2N, dllow, dRt, dUU, dgt, dLap, dE2, dUi, dUdL) = sp.symbols(
    'dN dDDl ddNi ddNj ddli ddlj dR dDDN dlup dD2N dllow dRt dUU dgt dLap dE2 dUi dUdL')
NAMES = {dN_: 'N', dDDl: r'D_iD_j\chi', ddNi: r'\partial_i N', ddNj: r'\partial_j N', ddli: r'\partial_i\chi',
         ddlj: r'\partial_j\chi', dR: r'R_{ij}', dDDN: r'D_iD_jN', dlup: r'\chi^{j}', dD2N: r'D^{2}N',
         dllow: r'\partial_i\chi', dRt: r'\tilde R_{ij}', dUU: r'\partial_iU\,\partial_jU', dgt: r'\tilde g_{ij}',
         dLap: r'\tilde\Delta U', dE2: r'e^{-2U}', dUi: r'\partial_iU', dUdL: r'(\nabla U\cdot\nabla\chi)'}


def tex(form, *args):
    with sp.evaluate(False):
        e = form(*args)
    return sp.latex(e, symbol_names=NAMES, order='none')


kappa_disp = sp.Mul(2, sp.expand(kappa_val / 2), evaluate=False)
dxi, dUp2 = sp.symbols('dxi dUp2')
NAMES.update({dxi: r'\xi', dUp2: r"U'^{2}"})
C.display('display.selection.bend_strain', STRAIN, tex(deltaK_form, dN_, dDDl, ddNi, ddNj, ddli, ddlj),
          lhs=r'\delta K_{ij}')
C.display('display.selection.bend_momentum_identity', MOMENTUM, tex(deltaV_form, dN_, dR, dDDN, dlup, dD2N, dllow),
          lhs=r'\delta V_i')
C.display('display.selection.conformal_ricci', CONFORMAL, tex(conformal_Q_form, dRt, dUU, dgt, dLap),
          lhs=r'R_{ij} - \frac{D_iD_jN}{N}')
C.display('display.selection.conformal_laplacian', CONFORMAL, tex(conformal_D2N_form, dN_, dE2, dLap), lhs=r'D^{2}N')
C.display('display.selection.bend_momentum_conformal', RESULT,
          tex(conformal_deltaV_form, dN_, dRt, dUU, dlup, dE2, dLap, dllow), lhs=r'\delta V_i')
C.display('display.selection.bend_momentum', RESULT, tex(bend_deltaV_form, kappa_disp, dN_, dUi, dUdL)
          + r', \qquad \nabla U\cdot\nabla\chi = \gamma^{jk}\,\partial_jU\,\partial_k\chi', lhs=r'\delta V_i')
C.display('display.selection.static_parameter', RESULT, sp.latex(xi_roots[0]), lhs=r'\xi')
Ud, Upd, dlr = sp.symbols('U Uprime dlr')
rest = sp.simplify(expected[0] / kappa_val).subs(sp.diff(chi, r), dlr).subs(sp.Derivative(U, r), Upd).subs(U, Ud)
facs = sorted(sp.Mul.make_args(rest), key=lambda f: 0 if f.has(sp.exp) else 1 if f.has(Upd) else 2)
C.display('display.selection.member_momentum', RESULT,
          sp.latex(sp.Mul(kappa_disp, *facs, evaluate=False), symbol_names={Upd: "U'", dlr: r'\partial_r\chi'},
                   order='none'), lhs=r'\delta V_r')
C.display('display.static_sector.balance_miss', STATED, tex(balance_miss_form, dxi, dN_, dUU))
C.display('display.static_sector.scalar_miss', STATED, tex(scalar_miss_form, dxi, dE2, dUp2))

sys.exit(C.finish())
