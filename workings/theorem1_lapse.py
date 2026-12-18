#!/usr/bin/env python3
"""Selection (theorem.selection) with the lapse terms: the class's static sector (lemma.static_sector), and the
selection where ∇χ ≠ 0.

The bend family is the class's static sector at every ξ only if ξ enters the class's static equations, and it can
enter only through the lapse, a_i = ∂_i ln N. The list of Completeness (lemma.completeness) then holds every lapse
term the class's conditions allow, beside the lapse's Hessian −D_iD_jN: in the balance
N(ℓ1 a_ia_j + ℓ2 D_ia_j + ℓ3 γ_ij a·a + ℓ4 γ_ij D·a), in the scalar constraint ℓ5 a·a + ℓ6 D·a, with
a·a = γ^ij a_ia_j and D·a = γ^ij D_ia_j.

Its steps, each check filed under one:
  step.static_sector.held_form    the static equations in held form, γ = e^{2U} g̃ and N = e^{−U}, for every ℓ;
                                  second route the explicit member's fields, for every U(r)
  step.static_sector.lapse_terms  every bend member solves them only if ℓ2 = 0, ℓ3 = ℓ4, ℓ1 = 2(1 − ξ) and
                                  ℓ5 − ℓ6 = 1 − ξ: the lapse terms are ξ's, c5 γ_ij D²N and c6 D²N/N
  step.static_sector.bend_family  with them the static sector is R̃_ij = 2ξ ∂_iU∂_jU with Δ̃U = 0 whenever
                                  c6 ≠ (3c5 − 1)/2; second route the explicit member solves them for every ξ
  step.selection.flat.lapse       at p, a = 0, D_ia_j = h² and D·a = h:h, so ℓ1, ℓ3 and ℓ5 drop out there and ℓ2,
                                  ℓ4 and ℓ6 enter only beside c2, c4 and β; second route the rank, 6 of 12, there
  step.selection.flat.generic     where ∇χ ≠ 0 the residuals vanish for every χ only at Einstein's coefficients with
                                  every ℓ = 0, so ξ = 1 and c5 = c6 = 0; second route the same rank where N is
                                  irrational

Each sampled point is exact: a system that has a single solution on some slicings has at most that one on all of
them, and Einstein's member with no lapse term solves it on every slicing.

Writes paper/displays/display.*.tex and workings/out/theorem1_lapse.json; exits 1 on any failure.
"""
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402
from sympy.polys.matrices import DomainMatrix  # noqa: E402

from adm import (N3, PAIRS, TRIPLES, Checks, add, christoffel, contract, extrinsic_curvature, hessian,  # noqa: E402
                 hessian_at, inverse_series, lie_K_at, raise_index, ricci, ricci_at, truncate, truncate_matrix,
                 vanishes)

HELD = 'step.static_sector.held_form'
LAPSE = 'step.static_sector.lapse_terms'
SECTOR = 'step.static_sector.bend_family'
AT_P = 'step.selection.flat.lapse'
GENERIC = 'step.selection.flat.generic'

C = Checks('theorem1_lapse', HERE.parent)
X = sp.symbols('x1:4', real=True)
P0 = {x: 0 for x in X}
xi = sp.Symbol('xi', real=True)
E = sp.Symbol('E', positive=True)                      # e^{U} where it is kept whole
alpha, beta, c1, c2, c3, c4, c5, c6 = sp.symbols('alpha beta c1:7')
ELL = l1, l2, l3, l4, l5, l6 = sp.symbols('l1:7')      # ℓ1 … ℓ6
REL = {l1: 2 * (1 - xi), l2: 0, l3: l4, l5: 1 - xi + l6}          # what the bend family leaves of them
FIXED = {l1: 2 * (1 - xi), l2: 0, l3: c5, l4: c5, l5: 1 - xi + c6, l6: c6}
UNKNOWN = (alpha, beta, c1, c2, c3, c4) + ELL
rng = random.Random(20261211)


# ---- the stated forms; each display is printed from the function its check uses, unevaluated --------------
def static_balance_form(Rt, UU, HessU, gt, grad2, LapU, ls):
    """(1/N) times the balance's right side at K = 0 in vacuum, in held form."""
    m1, m2, m3, m4 = ls
    return add(Rt, add(m1, 2 * m2, -2) * UU, -(m2 * HessU), add(m3, -m2, -m4) * gt * grad2, -((1 + m4) * gt * LapU))


def static_scalar_form(E2, Rts, grad2, LapU, m5, m6):
    """The scalar constraint at K = 0 in held form; E2 = e^{−2U}, Rts = R̃."""
    return E2 * add(sp.Rational(1, 2) * Rts, add(m5, -m6, -1) * grad2, -((2 + m6) * LapU))


def sector_balance_form(Rt, xi_, UU, c5_, gt, LapU):
    return add(Rt, -(2 * xi_ * UU), -((1 + c5_) * gt * LapU))


def sector_scalar_form(E2, Rts, xi_, grad2, c6_, LapU):
    return E2 * add(sp.Rational(1, 2) * Rts, -(xi_ * grad2), -((2 + c6_) * LapU))


def sector_reduced_form(c5_, c6_, E2, LapU):
    """The scalar constraint where the static balance vanishes."""
    return (sp.Rational(1, 2) * (3 * c5_ - 1) - c6_) * E2 * LapU


def H_form(trh, hh):
    return sp.Rational(1, 2) * add((alpha - 1) * trh**2, (beta + 1) * hh)


def Bal_form(trh, hh, h, h2, delta):
    return add((c1 - 1) * trh * h, (c2 + 2) * h2, c3 * trh**2 * delta, c4 * hh * delta)


def quad(M, v):
    return sp.Add(*[M[i, j] * v[i] * v[j] for i in N3 for j in N3])


def outer(v):
    return sp.Matrix(3, 3, lambda i, j: v[i] * v[j])


# ---- jets ------------------------------------------------------------------------------------------------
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


def scalar_field(tag, f0, rand=False):
    """f0 plus terms through degree 2, with generic coefficients at p."""
    a = [rq() if rand else sp.Symbol(f'{tag}_{k+1}') for k in N3]
    c = {}
    for (k, l) in PAIRS:
        c[(k, l)] = c[(l, k)] = rq() if rand else sp.Symbol(f'{tag}_{k+1}{l+1}')
    return f0 + sp.Add(*[a[k] * X[k] for k in N3]) + sp.Add(*[c[(k, l)] * X[k] * X[l] for k in N3 for l in N3]) / 2


def connection(g, g1):
    """γ^−1 and Γ, each exact through degree 1 about p."""
    gi = inverse_series(g.subs(P0), g1, X, d=1)
    Gam = [[[truncate(e, X, 1) for e in row] for row in mat] for mat in christoffel(g, gi, X)]
    return gi, Gam


def exp_series(c, Uh):
    """e^{c Û} through degree 2, with Û = U − U(p)."""
    return truncate(1 + c * Uh + (c * Uh)**2 / 2, X, 2)


# ---- the static equations in held form, at a point, for every ℓ -----------------------------------------------
CONF = []
gt, gt1 = matrix_field('s', sp.eye(3))
CONF.append(('symbolic', 'symbolic jets, g̃(p) = δ', gt, gt1, scalar_field('u', 0)))
gt, gt1 = matrix_field('s', random_spd(), rand=True)
CONF.append(('random', 'random rational jets', gt, gt1, scalar_field('u', 0, True)))
for tag, name, gt, gt1, Uh in CONF:
    gam = truncate_matrix(E**2 * exp_series(2, Uh) * gt, X, 2)        # γ = e^{2U} g̃, e^{U(p)} = E
    N = exp_series(-1, Uh) / E                                         # N = e^{−U}
    gi, Gam = connection(gam, truncate_matrix(gam, X, 1) - gam.subs(P0))
    gti, Gt = connection(gt, gt1)
    g0, gi0, N0 = gam.subs(P0), gi.subs(P0), N.subs(P0)
    R0, DDN0 = ricci_at(Gam, X, P0), hessian_at(N, Gam, X, P0)
    lnN = -Uh - sp.log(E)
    a0 = [sp.diff(lnN, x).subs(P0) for x in X]
    Da0 = hessian_at(lnN, Gam, X, P0)                                  # D_i a_j
    aa, Da = quad(gi0, a0), contract(gi0, Da0)
    Rt0, gt0, gti0 = ricci_at(Gt, X, P0), gt.subs(P0), gti.subs(P0)
    dU = [sp.diff(Uh, x).subs(P0) for x in X]
    HessU = hessian_at(Uh, Gt, X, P0)
    LapU, grad2, Rts, UU = contract(gti0, HessU), quad(gti0, dU), contract(gti0, Rt0), outer(dU)
    C.check(HELD, f'acceleration_{tag}', f'a_i = −∂_iU and D_ia_j = −∇̃_i∇̃_jU + 2∂_iU∂_jU − g̃_ij|∇̃U|² ({name})',
            vanishes([a0[i] + dU[i] for i in N3]) and vanishes(Da0 - (-HessU + 2 * UU - gt0 * grad2)))
    C.check(HELD, f'traces_{tag}',
            f'a·a = e^(−2U)|∇̃U|², D·a = −e^(−2U)(Δ̃U + |∇̃U|²), R = e^(−2U)(R̃ − 2|∇̃U|² − 4Δ̃U) ({name})',
            vanishes([aa - grad2 / E**2, Da + (LapU + grad2) / E**2, contract(gi0, R0) - (Rts - 2 * grad2 - 4 * LapU) / E**2]))
    S = -DDN0 + N0 * (R0 + l1 * outer(a0) + l2 * Da0 + l3 * g0 * aa + l4 * g0 * Da)
    Hs = contract(gi0, R0) / 2 + l5 * aa + l6 * Da
    C.check(HELD, f'balance_{tag}', f'the static balance takes its held form for every ℓ ({name})',
            vanishes(S / N0 - static_balance_form(Rt0, UU, HessU, gt0, grad2, LapU, (l1, l2, l3, l4))))
    C.check(HELD, f'scalar_{tag}', f'the static scalar constraint takes its held form for every ℓ ({name})',
            vanishes(Hs - static_scalar_form(E**-2, Rts, grad2, LapU, l5, l6)))

# ---- an explicit member, as whole fields -------------------------------------------------------------------------
r, th, ph = Y = sp.symbols('r theta phi', positive=True)
m = sp.Symbol('m', positive=True)
U = sp.Function('U')(r)
rho2 = r**2 - xi * m**2
gtm = sp.diag(1, rho2, rho2 * sp.sin(th)**2)
gtim = sp.diag(1, 1 / rho2, 1 / (rho2 * sp.sin(th)**2))
U1 = -m / rho2
SHELL = (U1, sp.diff(U1, r), sp.diff(U1, r, 2))
FREE = sp.symbols('Uprime1:4', real=True)


def on(e, shell=True):
    """U's derivatives replaced (on the member by U′ = −m/ρ² and its derivatives, else by free symbols), then
    e^{U} by E."""
    vals = SHELL if shell else FREE
    for k in (3, 2, 1):
        e = e.subs(sp.Derivative(U, (r, k)), vals[k - 1])
    return e.subs(U, sp.log(E))


gamm, gamim, Nm = sp.exp(2 * U) * gtm, sp.exp(-2 * U) * gtim, sp.exp(-U)
Gm, Gtm = christoffel(gamm, gamim, Y), christoffel(gtm, gtim, Y)
Ricm, DDNm = ricci(Gm, Y), hessian(Nm, Gm, Y)
am = [sp.diff(-U, y) for y in Y]
Dam = hessian(-U, Gm, Y)                                               # D_i a_j = D_iD_j ln N
aam, Dtrm = quad(gamim, am), contract(gamim, Dam)
Sm = -DDNm + Nm * (Ricm + l1 * outer(am) + l2 * Dam + l3 * gamm * aam + l4 * gamm * Dtrm)
Hm = contract(gamim, Ricm) / 2 + l5 * aam + l6 * Dtrm
dUm = [sp.diff(U, y) for y in Y]
HessUm = hessian(U, Gtm, Y)
LapUm, grad2m, Rtm = contract(gtim, HessUm), quad(gtim, dUm), ricci(Gtm, Y)
C.check(HELD, 'member', 'the held forms hold on the member’s fields, computed whole, for every U(r)',
        vanishes((Sm / Nm - static_balance_form(Rtm, outer(dUm), HessUm, gtm, grad2m, LapUm, (l1, l2, l3, l4)))
                 .applyfunc(lambda e: on(e, shell=False)), 'rational')
        and vanishes(on(Hm - static_scalar_form(sp.exp(-2 * U), contract(gtim, Rtm), grad2m, LapUm, l5, l6), shell=False),
                     'rational'), route='second')

# every bend member solves the static equations only for these lapse terms
eqs = []
for e in list((Sm / Nm).applyfunc(on)) + [on(Hm * sp.exp(2 * U))]:
    num = sp.numer(sp.together(sp.expand(e)))
    if num != 0:
        eqs += sp.Poly(sp.expand(num), r, sp.sin(th), sp.cos(th)).coeffs()
Aell, _ = sp.linear_eq_to_matrix(eqs, ELL)
rank_ell = DomainMatrix.from_Matrix(Aell).convert_to(sp.QQ.frac_field(m, xi)).rank()
C.check(LAPSE, 'member', 'the member solves the static equations for every r and θ only if ℓ2 = 0, ℓ3 = ℓ4, ℓ1 = 2(1 − ξ) '
        'and ℓ5 − ℓ6 = 1 − ξ, two lapse terms left free',
        rank_ell == 4 and all(sp.simplify(e.subs(REL)) == 0 for e in eqs), detail=f'{len(eqs)} equations, rank {rank_ell}')

# ---- with those lapse terms, the static sector -----------------------------------------------------------------
Rs = {(i, j): sp.Symbol(f'R{i+1}{j+1}', real=True) for (i, j) in PAIRS}
Rsym = sp.Matrix(3, 3, lambda i, j: Rs[(min(i, j), max(i, j))])
Us = sp.symbols('U1:4', real=True)
Hsym = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'H{min(i, j)+1}{max(i, j)+1}', real=True))
L, Lq = sp.Symbol('L', real=True), sum(u**2 for u in Us)
fixed_b = static_balance_form(Rsym, outer(Us), Hsym, sp.eye(3), Lq, L, (FIXED[l1], FIXED[l2], FIXED[l3], FIXED[l4]))
fixed_s = static_scalar_form(E**-2, Rsym.trace(), Lq, L, FIXED[l5], FIXED[l6])
C.check(SECTOR, 'forms', 'with ξ’s term, c5 γ_ij D²N and c6 D²N/N the static equations are N(R̃_ij − 2ξ ∂_iU∂_jU − (1 + c5) g̃_ij Δ̃U) '
        'and e^(−2U)(½R̃ − ξ|∇̃U|² − (2 + c6)Δ̃U)',
        vanishes(fixed_b - sector_balance_form(Rsym, xi, outer(Us), c5, sp.eye(3), L))
        and vanishes(fixed_s - sector_scalar_form(E**-2, Rsym.trace(), xi, Lq, c6, L)))
Rsol = sp.solve(list(sector_balance_form(Rsym, xi, outer(Us), c5, sp.eye(3), L)), list(Rs.values()), dict=True)
C.check(SECTOR, 'reduced', 'where the static balance vanishes, the scalar constraint is ((3c5 − 1)/2 − c6) e^(−2U) Δ̃U, so it '
        'forces Δ̃U = 0, and then R̃_ij = 2ξ ∂_iU∂_jU, whenever c6 ≠ (3c5 − 1)/2',
        len(Rsol) == 1 and vanishes(sector_scalar_form(E**-2, Rsym.trace(), xi, Lq, c6, L).subs(Rsol[0])
                                    - sector_reduced_form(c5, c6, E**-2, L)))
C.check(SECTOR, 'member', 'the member solves both static equations for every ξ, c5 and c6, computed whole',
        vanishes(Sm.subs(FIXED).applyfunc(on), 'rational') and vanishes(on(Hm.subs(FIXED)), 'rational'), route='second')


# ---- flat spacetime: the slicing T = t − χ(x) ---------------------------------------------------------------------
def slicing(chi, exact):
    """ADM data of the slicing T = t − χ(x): γ, γ^−1, N, b (lowered), b (raised), v·v."""
    v = sp.Matrix([sp.diff(chi, x) for x in X])
    s = sp.expand((v.T * v)[0])
    b = [-e for e in v]
    if exact:
        g = sp.eye(3) - v * v.T
        gi = sp.eye(3) + v * v.T / (1 - s)
        return g, gi, 1 / sp.sqrt(1 - s), b, raise_index(gi, b), s
    g = truncate_matrix(sp.eye(3) - v * v.T, X, 3)                    # series about p, exact through degree 3
    gi = truncate_matrix(sp.eye(3) + v * v.T, X, 3)
    return g, gi, truncate(1 + s / 2, X, 3), b, [truncate(e, X, 3) for e in raise_index(gi, b)], s


def residuals(g, gi, N, b, bu, lnN, pt):
    """The general member's scalar constraint and balance residual at pt, as [H, B_11, B_12, …]."""
    Gam = christoffel(g, gi, X)
    K = extrinsic_curvature(Gam, N, b, X)
    g0, gi0, N0, K0 = g.subs(pt), gi.subs(pt), N.subs(pt), K.subs(pt)
    R0, DDN0, LHS0 = ricci_at(Gam, X, pt), hessian_at(N, Gam, X, pt), -lie_K_at(K, bu, X, pt)      # ∂_T K = 0
    a0 = [sp.diff(lnN, x).subs(pt) for x in X]
    Da0 = hessian_at(lnN, Gam, X, pt)
    trK, KdK, KK = contract(gi0, K0), contract(gi0 * K0 * gi0, K0), K0 * gi0 * K0
    aa, Da = quad(gi0, a0), contract(gi0, Da0)
    H = (contract(gi0, R0) + alpha * trK**2 + beta * KdK) / 2 + l5 * aa + l6 * Da
    rhs = -DDN0 + N0 * (R0 + c1 * trK * K0 + c2 * KK + c3 * trK**2 * g0 + c4 * KdK * g0
                        + l1 * outer(a0) + l2 * Da0 + l3 * g0 * aa + l4 * g0 * Da)
    B = rhs - LHS0
    return [sp.expand(H)] + [sp.expand(B[i, j]) for (i, j) in PAIRS], a0, Da0, K0, gi0


def cubic(v0):
    """χ = v0·x + ½ xᵀhx + ⅙ t(x, x, x) with random rational h and t."""
    hn = sp.zeros(3)
    for (i, j) in PAIRS:
        hn[i, j] = hn[j, i] = rq()
    tn = {t: rq() for t in TRIPLES}
    return (sp.Add(*[v0[i] * X[i] for i in N3]) + sp.Rational(1, 2) * sp.Add(*[hn[i, j] * X[i] * X[j] for i in N3 for j in N3])
            + sp.Rational(1, 6) * sp.Add(*[tn[tuple(sorted((i, j, k)))] * X[i] * X[j] * X[k]
                                           for i in N3 for j in N3 for k in N3]))


def exact_rows(v0):
    g, gi, N, b, bu, s = slicing(cubic(v0), exact=True)
    return residuals(g, gi, N, b, bu, -sp.log(1 - s) / 2, P0)[0]


def system(rows, unknown):
    A, rhs = sp.linear_eq_to_matrix(rows, unknown)
    return A, rhs


def rank_over(A, domain):
    return DomainMatrix.from_Matrix(A.applyfunc(sp.radsimp)).convert_to(domain).rank()


# ---- at p, h and t symbolic --------------------------------------------------------------------------------------
hs = sp.symbols('h11 h12 h13 h22 h23 h33')
h = sp.Matrix(3, 3, lambda i, j: hs[PAIRS.index((min(i, j), max(i, j)))])
tsym = {t: sp.Symbol('t%d%d%d' % tuple(a + 1 for a in t)) for t in TRIPLES}
chi = (sp.Rational(1, 2) * sp.Add(*[h[i, j] * X[i] * X[j] for i in N3 for j in N3])
       + sp.Rational(1, 6) * sp.Add(*[tsym[tuple(sorted((i, j, k)))] * X[i] * X[j] * X[k]
                                      for i in N3 for j in N3 for k in N3]))
g, gi, N, b, bu, s = slicing(chi, exact=False)
rows, a_p, Da_p, K_p, gi_p = residuals(g, gi, N, b, bu, truncate(s / 2, X, 3), P0)        # ln N = s/2 through degree 3
trh, hh, h2 = h.trace(), (h * h).trace(), h * h
C.check(AT_P, 'acceleration', 'at p, a = 0, D_ia_j = h² and D·a = h:h',
        all(e == 0 for e in a_p) and vanishes(Da_p - h2) and vanishes(contract(gi_p, Da_p) - hh))
shift = {beta: beta + 2 * l6, c2: c2 + l2, c4: c4 + l4}
Bp = sp.Matrix(3, 3, lambda i, j: rows[1 + PAIRS.index((min(i, j), max(i, j)))])
free_p = set().union(*[e.free_symbols for e in rows])
C.check(AT_P, 'residuals', 'at p the residuals are the stated ones with c2 + ℓ2, c4 + ℓ4 and β + 2ℓ6, free of ℓ1, ℓ3 and ℓ5',
        vanishes(rows[0] - H_form(trh, hh).subs(shift, simultaneous=True))
        and vanishes(Bp - Bal_form(trh, hh, h, h2, sp.eye(3)).subs(shift, simultaneous=True))
        and not (free_p & {l1, l3, l5}))


# ---- at points where ∇χ ≠ 0, exact --------------------------------------------------------------------------------
def rational_lapse():
    """v0 with 1 − v0·v0 a rational square, so that N is rational there."""
    while True:
        a, b_, c, n = rng.randint(-6, 6), rng.randint(-6, 6), rng.randint(-6, 6), rng.randint(5, 17)
        d2 = n * n - a * a - b_ * b_ - c * c
        if d2 > 0 and sp.sqrt(d2).is_Integer and (a, b_, c) != (0, 0, 0):
            return [sp.Rational(a, n), sp.Rational(b_, n), sp.Rational(c, n)]


V0 = [rational_lapse() for _ in range(5)]
gen_rows = [e for v0 in V0 for e in exact_rows(v0)]
A_gen, _ = system(gen_rows, UNKNOWN)
sol = sp.linsolve(gen_rows, UNKNOWN)
ONE = (1, -1, 1, -2, 0, 0, 0, 0, 0, 0, 0, 0)
C.check(GENERIC, 'twelve', 'where ∇χ ≠ 0 the residuals vanish only at Einstein’s coefficients with every ℓ = 0',
        rank_over(A_gen, sp.QQ) == 12 and sol == sp.FiniteSet(ONE),
        detail=f'5 slicings, v0 = {[tuple(v) for v in V0]}')
CLASS = (alpha, beta, c1, c2, c3, c4, c5, c6, xi)
sol_class = sp.linsolve([e.subs(FIXED) for e in gen_rows], CLASS)
C.check(GENERIC, 'class', 'with the static sector’s lapse terms, they vanish only at ξ = 1 and (α, β, c1, …, c6) = (1, −1, 1, −2, 0, 0, 0, 0)',
        sol_class == sp.FiniteSet((1, -1, 1, -2, 0, 0, 0, 0, 1)))
p_rows = [e for _ in range(5) for e in exact_rows([0, 0, 0])]
rank_p = rank_over(system(p_rows, UNKNOWN)[0], sp.QQ)
C.check(AT_P, 'rank', 'at points where ∇χ = 0 the residuals fix 6 of the 12 coefficients’ directions', rank_p == 6,
        route='second', detail=f'rank {rank_p}', values={'rank.flat_point': rank_p})
v_irr = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 4)]                 # 1 − v·v = 83/144
irr_rows = [e for _ in range(5) for e in exact_rows(v_irr)]
rank_irr = rank_over(system(irr_rows, UNKNOWN)[0], sp.QQ.algebraic_field(sp.sqrt(83)))
C.check(GENERIC, 'irrational', 'at a point where N = 12/√83 the coefficient system has rank 12 over Q(√83)', rank_irr == 12,
        route='second', detail=f'rank {rank_irr}')

# ---- displays --------------------------------------------------------------------------------------------------------
(dRt, dUU, dHess, dgt, dgrad, dLap, dE2, dRts, dxi, dc5, dc6, dl1, dl2, dl3, dl4, dl5, dl6) = sp.symbols(
    'dRt dUU dHess dgt dgrad dLap dE2 dRts dxi dc5 dc6 dl1 dl2 dl3 dl4 dl5 dl6')
NAMES = {dRt: r'\tilde R_{ij}', dUU: r'\partial_iU\,\partial_jU', dHess: r'\tilde\nabla_i\tilde\nabla_jU', dgt: r'\tilde g_{ij}',
         dgrad: r'|\tilde\nabla U|^{2}', dLap: r'\tilde\Delta U', dE2: r'e^{-2U}', dRts: r'\tilde R', dxi: r'\xi',
         dc5: 'c_5', dc6: 'c_6', dl1: r'\ell_1', dl2: r'\ell_2', dl3: r'\ell_3', dl4: r'\ell_4', dl5: r'\ell_5', dl6: r'\ell_6'}


def tex(form, *args):
    with sp.evaluate(False):
        e = form(*args)
    return sp.latex(e, symbol_names=NAMES, order='none')


BAL = r'\tfrac{1}{N}\,\mathcal B_{ij}\big|_{K=0}'
SCA = r'\mathcal H\big|_{K=0}'
C.display('display.static_sector.lapse_balance', HELD, tex(static_balance_form, dRt, dUU, dHess, dgt, dgrad, dLap,
                                                           (dl1, dl2, dl3, dl4)), lhs=BAL)
C.display('display.static_sector.lapse_scalar', HELD, tex(static_scalar_form, dE2, dRts, dgrad, dLap, dl5, dl6), lhs=SCA)
with sp.evaluate(False):
    rel_tex = r', \quad '.join(sp.latex(rel, symbol_names={l1: r'\ell_1', l2: r'\ell_2', l3: r'\ell_3', l4: r'\ell_4',
                                                           l5: r'\ell_5', l6: r'\ell_6'}, order='none')
                               for rel in (sp.Eq(l1, sp.Mul(2, sp.Add(1, -xi))), sp.Eq(l2, 0), sp.Eq(l3, l4),
                                           sp.Eq(sp.Add(l5, -l6), sp.Add(1, -xi))))
C.display('display.static_sector.lapse_fixed', LAPSE, rel_tex)
C.display('display.static_sector.balance', SECTOR, tex(sector_balance_form, dRt, dxi, dUU, dc5, dgt, dLap), lhs=BAL)
C.display('display.static_sector.scalar', SECTOR, tex(sector_scalar_form, dE2, dRts, dxi, dgrad, dc6, dLap), lhs=SCA)
C.display('display.static_sector.scalar_reduced', SECTOR, tex(sector_reduced_form, dc5, dc6, dE2, dLap),
          lhs=r'\mathcal H\big|_{\mathcal B=0}')
C.display('display.selection.flat_lapse', AT_P, r'a_i = 0, \quad D_ia_j = (h^{2})_{ij}')
(only_class,) = sol_class
C.display('display.selection.coefficients', GENERIC, sp.latex(sp.Tuple(*only_class[:8])),
          lhs=r'(\alpha, \beta, c_1, c_2, c_3, c_4, c_5, c_6)')
C.display('display.selection.flat_static_parameter', GENERIC, sp.latex(only_class[8]), lhs=r'\xi')

sys.exit(C.finish())
