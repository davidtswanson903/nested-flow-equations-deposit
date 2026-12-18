#!/usr/bin/env python3
"""Completeness (lemma.completeness) on fields: the blocks' weights and parities, and what removes each term the
class's list lacks.

The count (class_count.py) finds that the conditions allow more than the class's terms: γ_ij R and a second lapse
direction in the balance; the momentum constraint's D_iK, a^jK_ij and a_iK beside the class's one combination; and,
when the lapse's rate counts as motion, the terms with ν. The class also fixes three scales the list leaves free: the
scalar constraint's against κE, R_ij's in the balance, and the momentum constraint's against κJ. Here each freedom is
set against what Selection's two families (theorem.selection) and the content demand. Einstein's member solves
every flat slicing, so a member of the whole list solves one only where its deviations from Einstein's, term by
term, cancel there: the deviations flat slicings leave are the null space of the terms' values on them.

The member of the whole list: the scalar constraint ½q_H(R + K² − K:K) + … = κE, the balance with q_B R_ij and
s γ_ij R beside the class's terms, the momentum constraint q_M D^j(K_ij − γ_ij K) + … = κJ_i; Einstein's member is
q_H = q_B = q_M = 1 with s and every other added term zero.

Its steps, each check filed under one:
  step.completeness.blocks   each block's parity under time reversal and its weight under a change of the unit of
                             length, on random rational ADM data at a point, with the time; and the three-dimensional
                             identity that makes R_ij the whole curvature, on a random rational metric; second route
                             the flat slicings T = t − χ(x), where time reversal is χ → −χ and the change of unit
                             χ → λχ(x/λ), with the slice's fields from its embedding, and the identity on e^{2U}δ
                             computed whole
  step.completeness.flat     on flat slicings, at points where ∇χ ≠ 0 and N is rational, every term of each
                             equation's whole list, with ν, ν̇ and the volume form admitted: the deviations that vanish
                             on every one; first route the ADM fields, second route the embedding's, with its own
                             geometry
  step.completeness.static   on the bend family's member at ξ = 1, R = 0 and R_ij = D_iD_jN/N ≠ 0, so the static
                             equations fix q_B and leave q_H and s; first route the area coordinates, second the
                             isotropic, Cartesian
  step.completeness.content  with what both leave, the member is Einstein's with a shifted source, whose divergence,
                             at first order in the content and leading order in 1/c, is the flow's equation
                             (definition.flow) only at q_H = q_M = 1 and s = 0; second route the source built
                             covariantly, exactly, then expanded

Writes paper/displays/display.completeness.*.tex and workings/out/class_fields.json; exits 1 on any failure.
"""
import itertools
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402
from sympy.polys.matrices import DomainMatrix  # noqa: E402

from adm import (N3, PAIRS, Checks, christoffel, extrinsic_curvature, hessian, hessian_at, inverse_series,  # noqa: E402
                 lie_K_at, map_gamma, raise_index, ricci, ricci_at, truncate)

BLOCKS = 'step.completeness.blocks'
FLAT = 'step.completeness.flat'
STATIC = 'step.completeness.static'
CONTENT = 'step.completeness.content'

C = Checks('class_fields', HERE.parent)
X = sp.symbols('x1:4', real=True)
T = sp.Symbol('t', real=True)
P0 = {x: 0 for x in X}
rng = random.Random(20261210)
NAMES = ('K', 'DK', 'a', 'Da', 'R', 'nu', 'Dnu', 'nudot')
WEIGHT = {'K': 1, 'DK': 2, 'a': 1, 'Da': 2, 'R': 2, 'nu': 1, 'Dnu': 2, 'nudot': 2}
ODD = {'K': True, 'DK': True, 'a': False, 'Da': False, 'R': False, 'nu': True, 'Dnu': True, 'nudot': False}


def rq():
    return sp.Rational(rng.randint(-5, 5), rng.randint(2, 7))


def levi(i, j, k):
    return (i - j) * (j - k) * (k - i) // 2


def flat(block):
    """A block's components as one flat list."""
    if isinstance(block, sp.MatrixBase):
        return list(block)
    if isinstance(block, list):
        return [x for b in block for x in flat(b)]
    return [block]


def scale(block, f):
    if isinstance(block, sp.MatrixBase):
        return block.applyfunc(lambda e: f * e)
    if isinstance(block, list):
        return [scale(b, f) for b in block]
    return f * block


def zero(e):
    e = sp.expand(e)
    return e == 0 or sp.simplify(e) == 0


def same(A, B):
    return all(zero(x - y) for x, y in zip(flat(A), flat(B)))


def taylor(f, e, V, d=2):
    """f(e) through degree d in the variables V, for a polynomial e: Σ_k f⁽ᵏ⁾(e₀)/k! (e − e₀)ᵏ cut at degree d, e₀ its
    value at the origin (Taylor's theorem)."""
    e = sp.expand(e)
    e0 = e.subs({v: 0 for v in V})
    y = sp.Dummy('y')
    return truncate(sp.Add(*[sp.diff(f(y), y, k).subs(y, e0) / sp.factorial(k) * (e - e0) ** k
                             for k in range(d + 1)]), V, d)


def degree_part(M, V, d):
    """The part of each entry of M of total degree d in the variables V."""
    def part(e):
        p = sp.Poly(sp.expand(e), *V)
        return sp.Add(*[c * sp.Mul(*[x ** k for x, k in zip(V, mono)]) for mono, c in p.terms() if sum(mono) == d])
    return M.applyfunc(part)


def series_inverse(g, V):
    """γ⁻¹ exact through degree two, from γ's parts of degrees zero, one and two (adm.inverse_series)."""
    return inverse_series(degree_part(g, V, 0), degree_part(g, V, 1), V, degree_part(g, V, 2), d=2)


# ---- the first route: ADM data, with adm.py's geometry --------------------------------------------------------------
def blocks_adm(g, gi, N, b, V, time=None):
    """The blocks at the origin from ADM data, each field a polynomial in the variables V: γ and γ⁻¹ exact through
    degree two, N, and b lowered; fields of x and, if given, of the time. 1/N and ln N enter as Taylor polynomials,
    and every field is cut at degree two, all that blocks of weight two call on at the origin."""
    pt = {v: 0 for v in V}

    def cut(e):
        return truncate(e, V, 2)
    Gam = map_gamma(christoffel(g, gi, X), cut)
    Ninv, lnN = taylor(lambda y: 1 / y, N, V), taylor(sp.log, N, V)
    K = (extrinsic_curvature(Gam, 1, b, X, None if time is None else sp.diff(g, time)) * Ninv).applyfunc(cut)
    G0 = map_gamma(Gam, lambda e: e.subs(pt))
    K0 = K.subs(pt)
    DK0 = [[[sp.diff(K[i, j], X[k]).subs(pt) - sp.Add(*[G0[m][k][i] * K0[m, j] + G0[m][k][j] * K0[i, m] for m in N3])
             for j in N3] for i in N3] for k in N3]                    # DK0[k][i][j] = D_k K_ij
    bu = [cut(e) for e in raise_index(gi, b)]

    def rate(f):                                                       # N⁻¹(∂_t − ℒ_b) f, for a scalar f
        return cut(((sp.diff(f, time) if time is not None else 0) - sp.Add(*[bu[k] * sp.diff(f, X[k]) for k in N3]))
                   * Ninv)
    nu = rate(lnN)
    out = {'K': K0, 'DK': DK0, 'a': [sp.diff(lnN, x).subs(pt) for x in X], 'Da': hessian_at(lnN, Gam, X, pt),
           'R': ricci_at(Gam, X, pt), 'nu': nu.subs(pt), 'Dnu': [sp.diff(nu, x).subs(pt) for x in X],
           'nudot': rate(nu).subs(pt), 'g': g.subs(pt), 'gi': gi.subs(pt)}
    return out, (Gam, K, bu)


def slicing(chi):
    """ADM data of the flat slicing T = t − χ(x) about the origin: γ = 1 − ∇χ∇χ, its inverse, N = (1 − |∇χ|²)^(−1/2)
    and b = −∇χ, as polynomials through degree two."""
    v = sp.Matrix([sp.expand(sp.diff(chi, x)) for x in X])
    s = sp.expand((v.T * v)[0])
    g = (sp.eye(3) - v * v.T).applyfunc(lambda e: truncate(e, X, 2))
    return g, series_inverse(g, X), taylor(lambda y: (1 - y) ** sp.Rational(-1, 2), s, X), [-e for e in v]


# ---- the second route: the slice in Minkowski space, with its own geometry -------------------------------------------
def gamma_own(g, gi):
    """Γ^k_ij = ½ γ^kl (∂_i γ_lj + ∂_j γ_il − ∂_l γ_ij), written apart from adm.py."""
    out = [[[0] * 3 for _ in N3] for _ in N3]
    for k, i, j in itertools.product(N3, N3, N3):
        out[k][i][j] = sum(gi[k, l] * (sp.diff(g[l, j], X[i]) + sp.diff(g[i, l], X[j]) - sp.diff(g[i, j], X[l]))
                           for l in N3) / 2
    return out


def riemann_own(Gam, pt):
    """R^a_bcd = ∂_c Γ^a_db − ∂_d Γ^a_cb + Γ^a_ce Γ^e_db − Γ^a_de Γ^e_cb at pt, as Rm[a][b][c][d]."""
    G0 = [[[sp.sympify(Gam[a][b][c]).subs(pt) for c in N3] for b in N3] for a in N3]
    dG = {(a, b, c, d): sp.diff(Gam[a][b][c], X[d]).subs(pt) for a, b, c, d in itertools.product(N3, N3, N3, N3)}
    return [[[[dG[a, d, b, c] - dG[a, c, b, d] + sum(G0[a][c][e] * G0[e][d][b] - G0[a][d][e] * G0[e][c][b] for e in N3)
               for d in N3] for c in N3] for b in N3] for a in N3]


def ricci_own(Rm):
    return sp.Matrix(3, 3, lambda b, d: sum(Rm[a][b][a][d] for a in N3))


def blocks_embedding(chi):
    """The blocks at the origin of the slice t = χ(x) of Minkowski space, from its embedding X = (χ(x), x) and its
    unit normal n_μ = −N ∂_μ(t − χ): γ_ij = η(e_i, e_j), its inverse by Sherman and Morrison's formula,
    K_ij = −e_i^μ e_j^ν ∂_μ n_ν, and the lapse's rates along n, ν = n^μ ∂_μ ln N and ν̇ = n^μ ∂_μ ν; every field a
    Taylor polynomial cut at degree two."""
    def cut(e):
        return truncate(e, X, 2)
    v = [sp.expand(sp.diff(chi, x)) for x in X]
    s = sp.expand(sum(e ** 2 for e in v))
    g = sp.Matrix(3, 3, lambda i, j: cut((1 if i == j else 0) - v[i] * v[j]))     # η(e_i, e_j)
    w1 = taylor(lambda y: 1 / (1 - y), s, X)
    gi = sp.Matrix(3, 3, lambda i, j: cut((1 if i == j else 0) + v[i] * v[j] * w1))
    N = taylor(lambda y: (1 - y) ** sp.Rational(-1, 2), s, X)
    lnN = taylor(lambda y: -sp.log(1 - y) / 2, s, X)
    n_low = [-N] + [cut(N * e) for e in v]
    n_up = [N] + [cut(N * e) for e in v]                                          # η = diag(−1, 1, 1, 1)
    e = [[v[j]] + [1 if k == j else 0 for k in N3] for j in N3]                  # e_j^μ = ∂_j X^μ
    K = sp.Matrix(3, 3, lambda i, j: cut(-sum(e[j][mu] * sp.diff(n_low[mu], X[i]) for mu in range(4))))  # n is t-free
    Gam = [[[cut(x) for x in row] for row in plane] for plane in gamma_own(g, gi)]
    G0 = [[[Gam[k][i][j].subs(P0) for j in N3] for i in N3] for k in N3]
    K0 = K.subs(P0)
    DK0 = [[[sp.diff(K[i, j], X[k]).subs(P0) - sum(G0[m][k][i] * K0[m, j] + G0[m][k][j] * K0[i, m] for m in N3)
             for j in N3] for i in N3] for k in N3]
    dl = [sp.diff(lnN, x) for x in X]
    nu = cut(sum(n_up[1 + i] * dl[i] for i in N3))
    return {'K': K0, 'DK': DK0, 'a': [d.subs(P0) for d in dl],
            'Da': sp.Matrix(3, 3, lambda i, j: sp.diff(dl[j], X[i]).subs(P0) - sum(G0[k][i][j] * dl[k].subs(P0)
                                                                                   for k in N3)),
            'R': ricci_own(riemann_own(Gam, P0)), 'nu': nu.subs(P0), 'Dnu': [sp.diff(nu, x).subs(P0) for x in X],
            'nudot': sum(n_up[1 + i] * sp.diff(nu, X[i]) for i in N3).subs(P0), 'g': g.subs(P0), 'gi': gi.subs(P0)}


# ---- the terms of each equation's whole list, from the blocks at a point ---------------------------------------------
TERMS = {'scalar': ('R', 'K^2', 'K:K', 'a.a', 'D.a', 'nu^2', 'nu K', 'nudot'),
         'balance': ('R_ij', 'g R', 'K K_ij', 'K_ik K_kj', 'g K^2', 'g K:K', 'a_i a_j', 'D_i a_j', 'g a.a', 'g D.a',
                     'g nu^2', 'g nu K', 'nu K_ij', 'g nudot', 'eps D K', 'eps a K'),
         'momentum': ('D_j K_ij', 'D_i K', 'a_j K_ij', 'a_i K', 'D_i nu', 'a_i nu')}


def term_values(B):
    g, gi, K, DK, a, Da, R = B['g'], B['gi'], B['K'], B['DK'], B['a'], B['Da'], B['R']
    nu, Dnu, nd = B['nu'], B['Dnu'], B['nudot']
    trK = sum(gi[i, j] * K[i, j] for i in N3 for j in N3)
    KgK = K * gi * K
    KK = (gi * KgK).trace()
    Rs = (gi * R).trace()
    au = [sum(gi[i, j] * a[j] for j in N3) for i in N3]
    aa = sum(a[i] * au[i] for i in N3)
    Dda = (gi * Da).trace()
    vol = sp.sqrt(g.det())
    eps = {(i, j, k): vol * levi(i, j, k) for i in N3 for j in N3 for k in N3}
    DKup = [[[sum(gi[k, m] * gi[l, n] * DK[m][n][j] for m in N3 for n in N3) for j in N3] for l in N3] for k in N3]
    Kmix = [[sum(gi[l, n] * K[n, j] for n in N3) for j in N3] for l in N3]       # K^l_j

    def epsDK(i, j):
        return sum(eps[i, k, l] * DKup[k][l][j] for k in N3 for l in N3)

    def epsaK(i, j):
        return sum(eps[i, k, l] * au[k] * Kmix[l][j] for k in N3 for l in N3)

    def m(f):
        return [sp.expand(f(i, j)) for (i, j) in PAIRS]
    bal = {'R_ij': m(lambda i, j: R[i, j]), 'g R': m(lambda i, j: g[i, j] * Rs), 'K K_ij': m(lambda i, j: trK * K[i, j]),
           'K_ik K_kj': m(lambda i, j: KgK[i, j]), 'g K^2': m(lambda i, j: g[i, j] * trK ** 2),
           'g K:K': m(lambda i, j: g[i, j] * KK), 'a_i a_j': m(lambda i, j: a[i] * a[j]),
           'D_i a_j': m(lambda i, j: Da[i, j]), 'g a.a': m(lambda i, j: g[i, j] * aa),
           'g D.a': m(lambda i, j: g[i, j] * Dda), 'g nu^2': m(lambda i, j: g[i, j] * nu ** 2),
           'g nu K': m(lambda i, j: g[i, j] * nu * trK), 'nu K_ij': m(lambda i, j: nu * K[i, j]),
           'g nudot': m(lambda i, j: g[i, j] * nd), 'eps D K': m(lambda i, j: epsDK(i, j) + epsDK(j, i)),
           'eps a K': m(lambda i, j: epsaK(i, j) + epsaK(j, i))}
    sca = {'R': [Rs], 'K^2': [trK ** 2], 'K:K': [KK], 'a.a': [aa], 'D.a': [Dda], 'nu^2': [nu ** 2],
           'nu K': [nu * trK], 'nudot': [nd]}
    mom = {'D_j K_ij': [sum(gi[j, k] * DK[k][i][j] for j in N3 for k in N3) for i in N3],
           'D_i K': [sum(gi[j, k] * DK[i][j][k] for j in N3 for k in N3) for i in N3],
           'a_j K_ij': [sum(au[j] * K[i, j] for j in N3) for i in N3], 'a_i K': [a[i] * trK for i in N3],
           'D_i nu': list(Dnu), 'a_i nu': [a[i] * nu for i in N3]}
    vals = {'scalar': sca, 'balance': bal, 'momentum': mom}
    return {eq: {n: [sp.expand(x) for x in vals[eq][n]] for n in TERMS[eq]} for eq in TERMS}


def rational_lapse():
    """∇χ at the point with 1 − |∇χ|² a rational square, so that N is rational there."""
    while True:
        a, b_, c, n = rng.randint(-6, 6), rng.randint(-6, 6), rng.randint(-6, 6), rng.randint(5, 17)
        d2 = n * n - a * a - b_ * b_ - c * c
        if d2 > 0 and sp.sqrt(d2).is_Integer and (a, b_, c) != (0, 0, 0):
            return [sp.Rational(a, n), sp.Rational(b_, n), sp.Rational(c, n)]


def cubic():
    """χ = v0·x + ½ xᵀhx + ⅙ t(x, x, x) with random rational v0, h and t, v0 with N rational at the origin."""
    v0 = rational_lapse()
    chi = sp.Add(*[v0[i] * X[i] for i in N3])
    for d in (2, 3):
        for mono in itertools.combinations_with_replacement(X, d):
            chi += rq() * sp.Mul(*mono)
    return chi


# ==== step.completeness.blocks ======================================================================================
def random_spd():
    M = sp.Matrix(3, 3, lambda i, j: sp.Rational(rng.randint(-3, 3), rng.randint(1, 4)))
    return M * M.T + sp.eye(3)


V4 = (T,) + X


def jet(c0, V):
    """c0 plus random rational terms of degrees one and two in the variables V."""
    e = sp.sympify(c0)
    for d in (1, 2):
        for mono in itertools.combinations_with_replacement(V, d):
            e += rq() * sp.Mul(*mono)
    return e


g0 = random_spd()
GJ = sp.zeros(3)
for (i, j) in PAIRS:
    GJ[i, j] = GJ[j, i] = jet(g0[i, j], V4)
NJ = jet(1 + abs(rq()), V4)
BJ = [jet(rq(), V4) for _ in N3]


GIJ = series_inverse(GJ, V4)


def adm_blocks_at(subst, flip=1):
    g = GJ.subs(subst, simultaneous=True)
    gi = GIJ.subs(subst, simultaneous=True)
    N = NJ.subs(subst, simultaneous=True)
    b = [flip * e.subs(subst, simultaneous=True) for e in BJ]
    return blocks_adm(g, gi, N, b, V4, time=T)[0]


B_JET = adm_blocks_at({})
B_REV = adm_blocks_at({T: -T}, flip=-1)                                            # t → −t carries b to −b
LAM = sp.Rational(3, 2)
B_DIL = adm_blocks_at({v: v / LAM for v in V4})                                    # the unit of length divided by λ
C.check(BLOCKS, 'time reversal', 'under t → −t (b → −b) K, D_kK_ij, ν and D_iν change sign and a_i, D_ia_j, R_ij '
        'and ν̇ do not, on random rational data at a point',
        all(same(B_REV[n], scale(B_JET[n], -1 if ODD[n] else 1)) for n in NAMES)
        and all(any(x != 0 for x in flat(B_JET[n])) for n in NAMES))
C.check(BLOCKS, 'weights', 'under a change of the unit of length by λ each block scales as λ to minus its weight: '
        'one for K, a and ν, two for D_kK_ij, D_ia_j, R_ij, D_iν and ν̇',
        all(same(B_DIL[n], scale(B_JET[n], LAM ** -WEIGHT[n])) for n in NAMES), detail=f'λ {LAM}')

# the three-dimensional identity: R_abcd = γ_ac R_bd + γ_bd R_ac − γ_ad R_bc − γ_bc R_ad − ½R(γ_ac γ_bd − γ_ad γ_bc)
G3 = sp.zeros(3)
for (i, j) in PAIRS:
    G3[i, j] = G3[j, i] = jet(g0[i, j], X)
GI3 = series_inverse(G3, X)


def riemann_identity(g0_, Rm, Ric):
    Rdown = [[[[sum(g0_[a, e] * Rm[e][b][c][d] for e in N3) for d in N3] for c in N3] for b in N3] for a in N3]
    gi0 = g0_.inv()
    Rs = sum(gi0[i, j] * Ric[i, j] for i in N3 for j in N3)
    return all(zero(Rdown[a][b][c][d] - (g0_[a, c] * Ric[b, d] + g0_[b, d] * Ric[a, c] - g0_[a, d] * Ric[b, c]
                                              - g0_[b, c] * Ric[a, d]
                                              - Rs * (g0_[a, c] * g0_[b, d] - g0_[a, d] * g0_[b, c]) / 2))
               for a, b, c, d in itertools.product(N3, N3, N3, N3)), any(x != 0 for x in Ric)


Rm3 = riemann_own(gamma_own(G3, GI3), P0)
ok_id, nonzero = riemann_identity(G3.subs(P0), Rm3, ricci_own(Rm3))
C.check(BLOCKS, 'three dimensions', 'in three dimensions the curvature is its Ricci tensor’s: the identity holds on a '
        'random rational metric at a point, and its Ricci tensor agrees with adm.py’s',
        ok_id and nonzero and same(ricci_own(Rm3), ricci_at(christoffel(G3, GI3, X), X, P0)))

Uf = sp.Function('U')(*X)
GU = sp.exp(2 * Uf) * sp.eye(3)
GUI = sp.exp(-2 * Uf) * sp.eye(3)
GamU = gamma_own(GU, GUI)


def riemann_whole(Gam):
    return [[[[sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
               + sum(Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b] for e in N3)
               for d in N3] for c in N3] for b in N3] for a in N3]


RmU = riemann_whole(GamU)
RicU = ricci_own(RmU).applyfunc(sp.simplify)
ok_U, _ = riemann_identity(GU, RmU, RicU)
C.check(BLOCKS, 'conformally flat', 'the identity holds on e^{2U}δ for every U, computed whole', ok_U, route='second')

# second route: flat slicings, where time reversal is χ → −χ and the change of unit χ → λχ(x/λ)
CHI_B = cubic()
E_JET = blocks_embedding(CHI_B)
E_REV = blocks_embedding(-CHI_B)
E_DIL = blocks_embedding(LAM * CHI_B.subs({x: x / LAM for x in X}, simultaneous=True))
C.check(BLOCKS, 'flat slicings', 'on a flat slicing, its embedding’s fields: χ → −χ changes the sign of K, D_kK_ij, ν '
        'and D_iν alone, and χ → λχ(x/λ) scales each block as λ to minus its weight',
        all(same(E_REV[n], scale(E_JET[n], -1 if ODD[n] else 1)) for n in NAMES)
        and all(same(E_DIL[n], scale(E_JET[n], LAM ** -WEIGHT[n])) for n in NAMES)
        and all(any(x != 0 for x in flat(E_JET[n])) for n in NAMES), route='second')


# ==== step.completeness.flat ========================================================================================
def value_matrix(eq, values):
    """The equation's terms' values over every slicing, one row per component, over the rationals."""
    rows = []
    for V in values:
        ncomp = len(V[eq][TERMS[eq][0]])
        rows += [[sp.Rational(V[eq][n][c]) for n in TERMS[eq]] for c in range(ncomp)]
    return DomainMatrix([[sp.QQ(x.p, x.q) for x in row] for row in rows], (len(rows), len(TERMS[eq])), sp.QQ)


EXPECTED = {'scalar': [{'R': 1, 'K^2': 1, 'K:K': -1}],
            'balance': [{'R_ij': 1, 'K K_ij': 1, 'K_ik K_kj': -1}, {'g R': 1, 'g K^2': 1, 'g K:K': -1},
                        {'eps D K': 1}],
            'momentum': [{'D_j K_ij': 1, 'D_i K': -1}]}


def matches(eq, M):
    """The null space, the departures that vanish on every slicing, is exactly the span of the expected vectors: they
    lie in it, and its dimension is theirs."""
    exp = [[sp.QQ(d.get(n, 0)) for n in TERMS[eq]] for d in EXPECTED[eq]]
    E = DomainMatrix(exp, (len(exp), len(TERMS[eq])), sp.QQ).transpose()
    return len(TERMS[eq]) - M.rank() == len(exp) and (M * E).is_zero_matrix


SLICINGS = [cubic() for _ in range(10)]
V_ADM, V_EMB, einstein_ok = [], [], True
for chi in SLICINGS:
    g, gi, N, b = slicing(chi)
    Bk, (Gam, K, bu) = blocks_adm(g, gi, N, b, X)
    V_ADM.append(term_values(Bk))
    # Einstein's member there: ½(R + K² − K:K), D^j(K_ij − γ_ijK), and the balance's residual with ∂_T K = 0
    gi0, K0, R0 = Bk['gi'], Bk['K'], Bk['R']
    trK = sum(gi0[i, j] * K0[i, j] for i in N3 for j in N3)
    bal = (-hessian_at(N, Gam, X, P0) + N.subs(P0) * (R0 + trK * K0 - 2 * K0 * gi0 * K0)
           + lie_K_at(K, bu, X, P0)).applyfunc(sp.expand)
    sc = V_ADM[-1]['scalar']
    mo = V_ADM[-1]['momentum']
    einstein_ok &= (sp.expand(sc['R'][0] + sc['K^2'][0] - sc['K:K'][0]) == 0 and bal.is_zero_matrix
                    and all(x - y == 0 for x, y in zip(mo['D_j K_ij'], mo['D_i K'])))
    V_EMB.append(term_values(blocks_embedding(chi)))
C.check(FLAT, 'einstein', 'Einstein’s member solves every flat slicing used: its scalar constraint, balance and '
        'momentum constraint vanish at each point', einstein_ok, detail=f'slicings {len(SLICINGS)}')
FLAT_NULL, ok1, ok2, agree = {}, True, True, True
for eq in TERMS:
    M1, M2 = value_matrix(eq, V_ADM), value_matrix(eq, V_EMB)
    ok1 &= matches(eq, M1)
    ok2 &= matches(eq, M2)
    agree &= M1 == M2
    FLAT_NULL[eq] = (len(TERMS[eq]), M1.rank(), len(TERMS[eq]) - M1.rank())
C.check(FLAT, 'null spaces', 'on flat slicings the only deviations from Einstein’s member that vanish are R + K² − K:K '
        'in the scalar constraint; R_ij + KK_ij − K_ikK^k_j, γ_ij(R + K² − K:K) and the symmetrized εDK in the balance; '
        'D^jK_ij − D_iK in the momentum constraint: every term with ν, every lapse term and εaK is removed', ok1,
        detail='; '.join(f'{eq} terms {n} rank {r} null {k}' for eq, (n, r, k) in FLAT_NULL.items()))
C.check(FLAT, 'embedding', 'the same null spaces from the embedding’s fields, and the same values term by term',
        ok2 and agree, route='second')


# ==== step.completeness.static ======================================================================================
qH, qB, qM, s_, kap = sp.symbols('q_H q_B q_M s kappa')
mass = sp.Symbol('m', positive=True)
r, th, ph = Y = sp.symbols('r theta phi', positive=True)


def general_static(R_, Rs_, DDN_, N_, g_):
    """The whole list's static equations once flat slicings have spoken: ½q_H R = 0 and
    −D_iD_jN + N(q_B R_ij + s γ_ij R) = 0 (every lapse term and every term with K or ν gone)."""
    return [qH * Rs_ / 2] + [(-DDN_ + N_ * (qB * R_ + s_ * g_ * Rs_))[i, j] for (i, j) in PAIRS]


def static_solution(eqs):
    eqs = [sp.simplify(e) for e in eqs if sp.simplify(e) != 0]
    return sp.solve(eqs, [qB], dict=True)


ga = sp.diag(1 / (1 - 2 * mass / r), r ** 2, r ** 2 * sp.sin(th) ** 2)
Na = sp.sqrt(1 - 2 * mass / r)
GamA = christoffel(ga, ga.inv(), Y)
RicA = ricci(GamA, Y).applyfunc(sp.simplify)
RsA = sp.simplify(sum(ga.inv()[i, j] * RicA[i, j] for i in N3 for j in N3))
DDNA = hessian(Na, GamA, Y).applyfunc(sp.simplify)
NaX = Na
solA = static_solution(general_static(RicA, RsA, DDNA, Na, ga))
C.check(STATIC, 'area coordinates', 'on the member at ξ = 1 in area coordinates R = 0 and R_ij = D_iD_jN/N ≠ 0, so the '
        'static equations hold only at q_B = 1, for every q_H and s',
        RsA == 0 and (RicA - DDNA / NaX).applyfunc(sp.simplify).is_zero_matrix and not RicA.is_zero_matrix
        and solA == [{qB: 1}])

rho = sp.sqrt(sum(x ** 2 for x in X))
psi = 1 + mass / (2 * rho)
gI = psi ** 4 * sp.eye(3)
NI = (1 - mass / (2 * rho)) / (1 + mass / (2 * rho))
GamI = gamma_own(gI, gI.inv())
ok_I, solI = True, None
for pt in ({X[0]: 1, X[1]: 2, X[2]: 2}, {X[0]: 2, X[1]: 3, X[2]: 6}):
    RicI = ricci_own(riemann_own(GamI, pt)).applyfunc(sp.simplify)
    gI0 = gI.subs(pt)
    RsI = sp.simplify(sum(gI0.inv()[i, j] * RicI[i, j] for i in N3 for j in N3))
    df = [sp.diff(NI, x).subs(pt) for x in X]
    DDNI = sp.Matrix(3, 3, lambda i, j: sp.diff(NI, X[i], X[j]).subs(pt)
                     - sum(GamI[k][i][j].subs(pt) * df[k] for k in N3)).applyfunc(sp.simplify)
    N0 = sp.simplify(NI.subs(pt))
    ok_I &= RsI == 0 and (RicI - DDNI / N0).applyfunc(sp.simplify).is_zero_matrix and not RicI.is_zero_matrix
    solI = static_solution(general_static(RicI, RsI, DDNI, N0, gI0))
    ok_I &= solI == [{qB: 1}]
C.check(STATIC, 'isotropic', 'the same in isotropic Cartesian coordinates, at two points', ok_I, route='second')


# ==== step.completeness.content =====================================================================================
E, N_ = sp.symbols('E N')
Ssym = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'S_{min(i, j)}{max(i, j)}'))
delta = sp.eye(3)


def balance_source(E_, S_):
    """The balance's content term in an orthonormal frame at the point: κN(½(S − E)γ_ij − S_ij)."""
    return kap * N_ * ((S_.trace() - E_) / 2 * delta - S_)


# The member's balance carries s N γ_ij (R + K² − K:K), which its scalar constraint sets to 2sκNE/q_H γ_ij; Einstein's
# member with source (E', J', S') has the balance's content term at (E', S'). Solve for S'.
Ep = E / qH
Sp = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'Sp_{min(i, j)}{max(i, j)}'))
sol = sp.solve(list(balance_source(Ep, Sp) - balance_source(E, Ssym) - 2 * s_ * kap * N_ * Ep * delta),
               list(set(Sp)), dict=True)
shift = sp.simplify(sol[0][Sp[0, 0]] - Ssym[0, 0]) if sol else None
shifted_ok = (len(sol) == 1 and shift is not None
              and all(sp.simplify(sol[0][Sp[i, j]] - Ssym[i, j] - (shift if i == j else 0)) == 0 for (i, j) in PAIRS))
C.check(CONTENT, 'shifted source', 'with q_H, q_M and s the member is Einstein’s with the source E/q_H, J/q_M and '
        'S_ij + (E′ − E + 4sE′)γ_ij, E′ = E/q_H', shifted_ok and sp.simplify(shift - (Ep - E + 4 * s_ * Ep)) == 0)
S_claim = Ssym + (Ep - E + 4 * s_ * Ep) * delta
C.check(CONTENT, 'substituted', 'the claimed source substituted back gives the member’s balance term for term, and '
        'its trace', (balance_source(Ep, S_claim) - balance_source(E, Ssym) - 2 * s_ * kap * N_ * Ep * delta)
        .applyfunc(sp.simplify).is_zero_matrix
        and sp.simplify((S_claim - Ssym).trace() - 3 * (Ep - E + 4 * s_ * Ep)) == 0, route='second')

# The divergence at first order in the content: linear jets of ρ, v and τ at the point, in flat spacetime.
c = sp.Symbol('c', positive=True)
w = sp.Symbol('w', positive=True)                                                 # w = 1/c
r0, rt = sp.symbols('rho0 rho_t')
rx = sp.symbols('rho_x1:4')
v0 = sp.symbols('v0_1:4')
vt = sp.symbols('vt_1:4')
vx = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'vx_{i + 1}{j + 1}'))
tau0 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'tau_{min(i, j) + 1}{max(i, j) + 1}'))
taux = [[[sp.Symbol(f'taux_{min(i, j) + 1}{max(i, j) + 1}_{k + 1}') for k in N3] for j in N3] for i in N3]
RHO = r0 + rt * T + sum(rx[k] * X[k] for k in N3)
VEL = [v0[i] + vt[i] * T + sum(vx[i, k] * X[k] for k in N3) for i in N3]
TAU = sp.Matrix(3, 3, lambda i, j: tau0[i, j] + sum(taux[i][j][k] * X[k] for k in N3))
PT = {T: 0, **P0}
JETS = [r0, *rx, *v0, *vx, *[tau0[i, j] for i in N3 for j in range(i, 3)],
        *[taux[i][j][k] for i in N3 for j in range(i, 3) for k in N3]]


def at(e):
    return sp.expand(e.subs(PT))


# the flow's equation (definition.flow) where the depth is flat: continuity and Euler at the point, solved for the
# time derivatives
cont = at(sp.diff(RHO, T) + sum(sp.diff(RHO * VEL[i], X[i]) for i in N3))
euler = [at(sp.diff(RHO * VEL[i], T) + sum(sp.diff(RHO * VEL[i] * VEL[j] + TAU[i, j], X[j]) for j in N3)) for i in N3]
EQ1 = sp.solve([cont] + euler, [rt, *vt], dict=True)[0]
lam = Ep / E - 1 + 4 * s_ * Ep / E


def leading(div_t, div_s):
    """The coefficient equations of the divergence's leading orders once the flow's equation (definition.flow)
    holds: every jet's coefficient, at each order, of the divergence brought over one denominator."""
    eqs = []
    for e in [div_t] + div_s:
        e = sp.expand(sp.numer(sp.together(sp.expand(e).subs(EQ1))))
        for coeff in sp.Poly(e, *JETS).coeffs():
            eqs += sp.Poly(coeff, c, w).coeffs()
    return [q for q in eqs if q != 0]


def scales(eqs):
    """The solutions with both scales nonzero: a zero scale leaves its equation without its source."""
    return [d for d in sp.solve(eqs, [qH, qM, s_], dict=True) if d.get(qH, 1) != 0 and d.get(qM, 1) != 0]


# first route: the components at leading order, E′ = ρc²/q_H, J′ = ρcv/q_M, S′ = ρvv + τ + λρc²δ
Ep_f, Jp_f = RHO * c ** 2 / qH, [RHO * c * VEL[i] / qM for i in N3]
Sp_f = sp.Matrix(3, 3, lambda i, j: RHO * VEL[i] * VEL[j] + TAU[i, j] + lam * RHO * c ** 2 * delta[i, j])
div_t1 = at(sp.diff(Ep_f, T) / c + sum(sp.diff(Jp_f[i], X[i]) for i in N3))
div_s1 = [at(sp.diff(Jp_f[i], T) / c + sum(sp.diff(Sp_f[i, j], X[j]) for j in N3)) for i in N3]
eqs1 = leading(div_t1, div_s1)
sol1 = scales(eqs1)
C.check(CONTENT, 'flow', 'the shifted source’s divergence, at first order in the content and leading order in '
        '1/c, vanishes with the flow’s equation for every flow only at q_H = q_M = 1 and s = 0',
        sol1 == [{qH: 1, qM: 1, s_: 0}], detail=f'{len(eqs1)} coefficient equations')

# second route: the source built covariantly in Minkowski space, x⁰ = ct, exactly, then expanded in w = 1/c
gam = 1 / sp.sqrt(1 - sum(VEL[i] ** 2 for i in N3) * w ** 2)
u = [gam] + [gam * VEL[i] * w for i in N3]                                       # u^μ = γ(1, v/c)
Tfull = sp.Matrix(4, 4, lambda m_, n_: RHO * u[m_] * u[n_] / w ** 2 + (TAU[m_ - 1, n_ - 1] if m_ and n_ else 0))
E2, J2 = Tfull[0, 0], [Tfull[0, i + 1] for i in N3]                            # E = T(n, n), J_i = T^{0i}, n = ∂_0
E2p = E2 / qH
Tp = sp.Matrix(4, 4, lambda m_, n_: E2p if m_ == n_ == 0 else (J2[max(m_, n_) - 1] / qM if m_ == 0 or n_ == 0
                                                              else Tfull[m_, n_] + (E2p - E2 + 4 * s_ * E2p)
                                                              * (1 if m_ == n_ else 0)))
div2 = [sp.diff(Tp[0, nn], T) * w + sum(sp.diff(Tp[i + 1, nn], X[i]) for i in N3) for nn in range(4)]
ser = [sp.series(at(d), w, 0, 1).removeO() for d in div2]                       # through w⁰
eqs2 = leading(ser[0], ser[1:])
sol2 = scales(eqs2)
C.check(CONTENT, 'covariant', 'the same from the source built covariantly, exactly, and expanded in 1/c', sol2 == sol1,
        route='second', detail=f'{len(eqs2)} coefficient equations')

# ---- displays ----------------------------------------------------------------------------------------------------
TEX = {'R': 'R', 'K^2': 'K^2', 'K:K': r'K^i{}_jK^j{}_i', 'R_ij': 'R_{ij}', 'K K_ij': 'KK_{ij}',
       'K_ik K_kj': r'K_{ik}K^k{}_j', 'g R': r'\gamma_{ij}R', 'g K^2': r'\gamma_{ij}K^2',
       'g K:K': r'\gamma_{ij}K^k{}_lK^l{}_k', 'eps D K': r'\varepsilon_{ikl}D^kK^l{}_j + \varepsilon_{jkl}D^kK^l{}_i',
       'D_j K_ij': 'D^jK_{ij}', 'D_i K': 'D_iK'}


def combo(d):
    out = ''
    for n, k in d.items():
        sign = '-' if k < 0 else ('+' if out else '')
        out += f' {sign} {TEX[n]}' if out else f'{sign}{TEX[n]}'
    return out.strip()


C.display('display.completeness.flat_null', FLAT, r';\quad '.join(
    r',\ '.join(r'\big(' + combo(d) + r'\big)' if len(d) > 1 else combo(d) for d in EXPECTED[eq]) for eq in TERMS))
C.display('display.completeness.static_fixed', STATIC, sp.latex(solA[0][qB]), lhs=r'q_{\mathcal B}')
LT = {qH: r'q_{\mathcal H}', qM: r'q_{\mathcal M}', s_: 's', E: 'E'}
C.display('display.completeness.source', CONTENT,
          r"E' = " + sp.latex(Ep, symbol_names=LT) + r",\quad J'_i = \frac{J_i}{q_{\mathcal M}},\quad S'_{ij} = S_{ij} + "
          + r"\Big(" + sp.latex(sp.factor(shift), symbol_names=LT) + r"\Big)\gamma_{ij}")
C.display('display.completeness.content_values', CONTENT,
          sp.latex(sp.Tuple(*[sol1[0][q] for q in (qH, qM, s_)])), lhs=r'(q_{\mathcal H}, q_{\mathcal M}, s)')

sys.exit(C.finish())
