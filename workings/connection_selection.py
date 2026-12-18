#!/usr/bin/env python3
"""Maxwell's equations (theorem.maxwell), the rest of its steps: the connection's equations, counted and selected,
their charge, Gauss and the medium.

The connection A_μ enters the content as ∂_μS − (q/m)A_μ and changes as A_μ → A_μ + (1/k)∂_μζ, k = q/(mλ), so kA_μ
carries one derivative's dimension (k, not g, which names the metric). A term of the connection's equation, which has a vector's rank and two
derivatives' dimension, is then linear in A with two derivatives (curvature counting two), quadratic in A with one, or
cubic in A with none. Under time reversal the content's current j^ν = q n u^ν keeps its time part and turns its space
part, and so does A_μ (A_t even, A_i odd); a term keeps the equation's parity when it does the same.

Its steps, each check filed under one:
  step.maxwell.class      every term those conditions allow, as the dimension of the span of its candidates' values on
                          random rational jets of a curved metric and a connection at a point, with each one's parity
                          under t → −t computed on the jets; second route an enumerator of its own, apart from the
                          candidates and the jets: at a point in an orthonormal frame, every contraction to one free
                          index of the blocks a term may hold (A, ∇A, ∇∇A, the curvature, the volume form), on random
                          integer data whose ∇∇A has the antisymmetric part the curvature fixes, its spans counted and
                          its parity found by reversing the data
  step.maxwell.selection  the candidates' change under A → A + (1/k)∂ζ at random points: it vanishes for every ζ and A
                          only at ∇_μF^{μν}'s coefficients; second route the commutator
                          □∇^νζ − ∇^ν□ζ = R^ν_μ∇^μζ on the held form for every U and ζ, computed whole, with the three
                          changes independent there
  step.maxwell.charge     ∇_ν∇_μF^{μν} = 0 for every connection, on jets of a curved metric at a point; second route
                          (1/√−g)∂_ν∂_μ(√−g F^{μν}) on the held form, computed whole; the current's conservation is
                          continuity for the charge's coordinate density; and the Coulomb limit fixes μ₀ in
                          ∇_μF^{νμ} = μ₀j^ν, the order the held form's signature sets, at the vacuum permeability
  step.maxwell.gauss      the time component is ∂_iΠ^i = q n_q, Π^i = √−g F^{ti}/(μ₀c), on the held form with g̃ flat,
                          for every metric of that form; Π = ε₀E in flat space and ε₀e^{2U}E on the held form's
                          metric (definition.held_form); second route Minkowski space with its own partial
                          derivatives
  step.maxwell.medium     on the held form's metric (definition.held_form) with g̃ flat the constitutive relations
                          of √−g F^{μν} are a medium's with ε = μ = e^{2U}; second route the conformal invariance
                          of √−g g^{μα}g^{νβ} in four dimensions, the metric conformal to one whose light moves at
                          ce^{−2U}

Writes paper/displays/display.maxwell.*.tex and workings/out/connection_selection.json; exits 1 on any failure.
"""
import itertools
import pathlib
import random
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from sympy.polys.matrices import DomainMatrix  # noqa: E402

from adm import Checks, inverse_series, truncate  # noqa: E402

CLASS = 'step.maxwell.class'
SELECT = 'step.maxwell.selection'
CHARGE = 'step.maxwell.charge'
GAUSS = 'step.maxwell.gauss'
MEDIUM = 'step.maxwell.medium'

C = Checks('connection_selection', HERE.parent)
t = sp.Symbol('t', real=True)
X = sp.symbols('x1:4', real=True)
V4 = (t,) + X
N4 = range(4)
PT = {v: 0 for v in V4}
rng = random.Random(20261210)


def rq(den=7):
    return sp.Rational(rng.randint(-5, 5), rng.randint(2, den))


def poly(c0, deg):
    """c0 plus random rational terms of degrees one to deg in t and x."""
    e = sp.sympify(c0)
    for d in range(1, deg + 1):
        for mono in itertools.combinations_with_replacement(V4, d):
            e += rq() * sp.Mul(*mono)
    return e


def levi4(idx):
    """The permutation symbol [abcd]."""
    p = list(idx)
    if len(set(p)) < 4:
        return 0
    sign = 1
    for i in range(4):
        for j in range(i + 1, 4):
            if p[i] > p[j]:
                sign = -sign
    return sign


def parts(M, d):
    def part(e):
        pl = sp.Poly(sp.expand(e), *V4)
        return sp.Add(*[cf * sp.Mul(*[v ** k for v, k in zip(V4, mono)]) for mono, cf in pl.terms() if sum(mono) == d])
    return M.applyfunc(part)


# ==== four-dimensional geometry on jets at the origin =================================================================
class Jet:
    """A metric and its inverse as polynomials about the origin, the inverse exact through degree two, with its
    Christoffel symbols cut at degree one; every covariant derivative taken from them."""

    def __init__(self, g):
        self.g = g
        self.gi = inverse_series(parts(g, 0), parts(g, 1), V4, parts(g, 2), d=2)
        self.g0, self.gi0 = g.subs(PT), self.gi.subs(PT)
        dg = [[[sp.diff(g[a, b], v) for v in V4] for b in N4] for a in N4]          # dg[a][b][c] = ∂_c g_ab
        self.G = [[[truncate(sp.Add(*[self.gi[a, d] * (dg[d][c][b] + dg[d][b][c] - dg[b][c][d]) for d in N4]) / 2, V4, 1)
                    for c in N4] for b in N4] for a in N4]                          # Γ^a_bc
        self.G0 = [[[e.subs(PT) for e in row] for row in plane] for plane in self.G]
        G, G0 = self.G, self.G0
        dG = {(a, b, c, d): sp.diff(G[a][b][c], V4[d]).subs(PT) for a, b, c, d in itertools.product(N4, N4, N4, N4)}
        self.Ric0 = sp.Matrix(4, 4, lambda b, d: sum(dG[a, d, b, a] - dG[a, a, b, d]
                                                    + sum(G0[a][a][e] * G0[e][d][b] - G0[a][d][e] * G0[e][a][b]
                                                          for e in N4) for a in N4))   # R_bd = R^a_bad
        self.R0 = sum(self.gi0[a, b] * self.Ric0[a, b] for a in N4 for b in N4)
        self.vol0 = sp.sqrt(-self.g0.det())

    def up(self, w, deg=2):
        return [truncate(sum(self.gi[a, b] * w[b] for b in N4), V4, deg) for a in N4]

    def nabla_up(self, Vu, deg=1):
        """∇_b V^a as T[b][a], cut at degree deg."""
        return [[truncate(sp.diff(Vu[a], V4[b]) + sum(self.G[a][b][c] * Vu[c] for c in N4), V4, deg) for a in N4]
                for b in N4]

    def nabla_mixed_at(self, T):
        """∇_c T_b^a at the origin, as D[c][b][a]."""
        G0 = self.G0
        T0 = [[T[b][a].subs(PT) for a in N4] for b in N4]
        return [[[sp.diff(T[b][a], V4[c]).subs(PT) + sum(G0[a][c][d] * T0[b][d] - G0[d][c][b] * T0[d][a] for d in N4)
                  for a in N4] for b in N4] for c in N4]

    def eps_up0(self):
        """ε^{abcd} at the origin, −[abcd]/√−g."""
        return {idx: -levi4(idx) / self.vol0 for idx in itertools.product(N4, N4, N4, N4) if levi4(idx)}


def candidates(J, A, gc):
    """Every candidate term of the connection's equation at the origin, a vector with its index up: the linear ones
    (□A^ν, ∇^ν∇_μA^μ, ∇_μ∇^νA^μ, R^ν_μA^μ, RA^ν and ε^{νμαβ}∇_μ∇_αA_β), the quadratic ones with g (A^μ∇_μA^ν,
    A^ν∇_μA^μ, A_μ∇^νA^μ and ε^{νμαβ}A_μ∇_αA_β) and the cubic one with g², A_μA^μA^ν."""
    gi0, g0 = J.gi0, J.g0
    Au = J.up(A)
    T = J.nabla_up(Au)                                  # ∇_b A^a
    D = J.nabla_mixed_at(T)                             # ∇_c ∇_b A^a
    T0 = [[T[b][a].subs(PT) for a in N4] for b in N4]
    A0 = [e.subs(PT) for e in A]
    Au0 = [e.subs(PT) for e in Au]
    div = sum(T[a][a] for a in N4)
    ddiv = [sp.diff(div, v).subs(PT) for v in V4]       # ∇_c ∇_μ A^μ
    eps = J.eps_up0()
    # ∇_μ∇_αA_β = g_βb ∇_μ∇_αA^b
    DDlow = [[[sum(g0[bb, b] * D[mu][al][b] for b in N4) for bb in N4] for al in N4] for mu in N4]
    Tlow = [[sum(g0[bb, b] * T0[al][b] for b in N4) for bb in N4] for al in N4]          # ∇_αA_β
    AA = sum(A0[a] * Au0[a] for a in N4)
    out = {
        'box': [sum(gi0[c, b] * D[c][b][nu] for c in N4 for b in N4) for nu in N4],
        'grad div': [sum(gi0[nu, c] * ddiv[c] for c in N4) for nu in N4],
        'div grad': [sum(gi0[nu, b] * D[mu][b][mu] for b in N4 for mu in N4) for nu in N4],
        'ric A': [sum(gi0[nu, a] * J.Ric0[a, m] * Au0[m] for a in N4 for m in N4) for nu in N4],
        'R A': [J.R0 * Au0[nu] for nu in N4],
        'eps DDA': [sum(e * DDlow[mu][al][be] for (n_, mu, al, be), e in eps.items() if n_ == nu) for nu in N4],
        'A DA': [gc * sum(Au0[mu] * T0[mu][nu] for mu in N4) for nu in N4],
        'A divA': [gc * Au0[nu] * sum(T0[a][a] for a in N4) for nu in N4],
        'A gradA': [gc * sum(gi0[nu, b] * A0[mu] * T0[b][mu] for b in N4 for mu in N4) for nu in N4],
        'eps A DA': [gc * sum(e * A0[mu] * Tlow[al][be] for (n_, mu, al, be), e in eps.items() if n_ == nu)
                     for nu in N4],
        'A A A': [gc ** 2 * AA * Au0[nu] for nu in N4],
    }
    return {k: [sp.expand(x) for x in v] for k, v in out.items()}


LINEAR = ('box', 'grad div', 'div grad', 'ric A', 'R A')
QUAD = ('A DA', 'A divA', 'A gradA', 'eps A DA')
NAMES = LINEAR + ('eps DDA',) + QUAD + ('A A A',)


def random_metric(deg=2):
    """A Lorentzian metric whose value at the origin is LᵀηL, η = diag(−1, 1, 1, 1), for a random rational L near the
    identity, so that √−g there is |det L|, rational; with random terms of degrees one to deg."""
    L = sp.Matrix(4, 4, lambda a, b: (1 if a == b else 0) + sp.Rational(rng.randint(-2, 2), 11))
    g0 = L.T * sp.diag(-1, 1, 1, 1) * L
    g = sp.zeros(4)
    for a in N4:
        for b in range(a, 4):
            g[a, b] = g[b, a] = poly(g0[a, b], deg)
    return g


def qq_rank(rows):
    rows = [[sp.Rational(x) for x in r] for r in rows]
    M = DomainMatrix([[sp.QQ(x.p, x.q) for x in r] for r in rows], (len(rows), len(rows[0])), sp.QQ)
    return M.rank()


def stack(samples, names):
    """Each candidate's values over every sample, as one column; the matrix's rows the components."""
    return [[s[n][k] for n in names] for s in samples for k in N4]


# ==== step.maxwell.class =============================================================================================
GC = sp.Rational(3, 5)
SAMPLES, REVERSED = [], []
for _ in range(4):
    gm = random_metric()
    A = [poly(rq(), 2) for _ in N4]
    J = Jet(gm)
    SAMPLES.append(candidates(J, A, GC))
    # time reversal: g'(t, x) = T*g, so g'_tt and g'_ij keep their form at −t and g'_ti turns; A'_t keeps, A'_i turns
    flip = {t: -t}
    gr = sp.Matrix(4, 4, lambda a, b: (-1 if (a == 0) != (b == 0) else 1) * gm[a, b].subs(flip, simultaneous=True))
    Ar = [(1 if a == 0 else -1) * A[a].subs(flip, simultaneous=True) for a in N4]
    REVERSED.append(candidates(Jet(gr), Ar, GC))
dim_linear = qq_rank(stack(SAMPLES, LINEAR))
dim_quad = qq_rank(stack(SAMPLES, QUAD))
dim_all = qq_rank(stack(SAMPLES, NAMES))
eps_zero = all(x == 0 for s in SAMPLES for x in s['eps DDA'])
P = (1, -1, -1, -1)                                       # the current's parity: j^t kept, j^i turned


def parity(name):
    """+1 where the term turns as the current does, −1 where it turns the other way."""
    same_ = all(r[name][k] == P[k] * s[name][k] for s, r in zip(SAMPLES, REVERSED) for k in N4)
    other = all(r[name][k] == -P[k] * s[name][k] for s, r in zip(SAMPLES, REVERSED) for k in N4)
    return 1 if same_ and not other else -1 if other and not same_ else 0


PAR = {n: parity(n) for n in NAMES if n != 'eps DDA'}
KEPT = [n for n in NAMES if n != 'eps DDA' and PAR[n] == 1 and n != 'div grad']
REMOVED = [n for n in NAMES if n != 'eps DDA' and PAR[n] == -1]
C.check(CLASS, 'count', 'on curved jets the linear candidates span four dimensions (∇_μ∇^νA^μ = ∇^ν∇_μA^μ + R^ν_μA^μ), '
        'the volume-form one vanishes, the quadratic ones span four and the cubic one one, all independent',
        dim_linear == 4 and eps_zero and dim_quad == 4 and dim_all == 9,
        detail=f'linear {dim_linear}; quadratic {dim_quad}; all {dim_all}')
C.check(CLASS, 'evenness', 'under time reversal every linear term, the cubic one and ε^{νμαβ}A_μ∇_αA_β turn as the '
        'current does, and A^μ∇_μA^ν, A^ν∇_μA^μ and A_μ∇^νA^μ the other way: evenness removes those three',
        all(PAR[n] == 1 for n in LINEAR + ('eps A DA', 'A A A')) and sorted(REMOVED) == sorted(QUAD[:3]),
        detail=f'removed {len(REMOVED)}')


def held(Ue):
    """The held form's metric with g̃ flat, −e^{−2U}dt² + e^{2U}δ."""
    return sp.diag(-sp.exp(-2 * Ue), sp.exp(2 * Ue), sp.exp(2 * Ue), sp.exp(2 * Ue))


# second route: every contraction of the blocks, counted on random data at a point, apart from the candidates and jets
ETA = np.diag([-1, 1, 1, 1]).astype(np.int64)
FLIP = np.array([-1, 1, 1, 1], dtype=np.int64)             # t → −t on one lower index in the orthonormal frame
CURRENT = np.array([1, -1, -1, -1], dtype=np.int64)        # how the current turns, j^t kept and j^i turned
SLOT = 'abcdefghijklmnopqrstuvwx'
erng = random.Random(20261211)


def volume_form():
    """[abcd], the volume form's components in an orthonormal frame up to its sign convention."""
    e = np.zeros((4,) * 4, dtype=np.int64)
    for perm in itertools.permutations(range(4)):
        swaps = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        e[perm] = -1 if swaps % 2 else 1
    return e


def ri(k=3):
    return erng.randint(-k, k)


def random_symmetric():
    M = np.zeros((4, 4), dtype=np.int64)
    for a in range(4):
        for b in range(a, 4):
            M[a, b] = M[b, a] = ri()
    return M


def kulkarni_nomizu(h, k):
    """(h ⊙ k)_abcd = h_ac k_bd + h_bd k_ac − h_ad k_bc − h_bc k_ad, an algebraic curvature tensor for symmetric h, k:
    antisymmetric in each pair, symmetric under their exchange, and obeying the first Bianchi identity."""
    return (np.einsum('ac,bd->abcd', h, k) + np.einsum('bd,ac->abcd', h, k)
            - np.einsum('ad,bc->abcd', h, k) - np.einsum('bc,ad->abcd', h, k))


def point_data(curvature=None):
    """The blocks at a point, lower indices, integers: A_a; T_ab = ∇_aA_b; an algebraic curvature tensor R_abcd, a sum
    of three Kulkarni–Nomizu products; and W_abc = 2∇_a∇_bA_c = 2S_abc − R^d_cab A_d, S symmetric in a and b, so
    that ∇_a∇_bA_c − ∇_b∇_aA_c = −R^d_cab A_d. A curvature passed in replaces the product sum (the planted form)."""
    A = np.array([ri() for _ in range(4)], dtype=np.int64)
    T = np.array([[ri() for _ in range(4)] for _ in range(4)], dtype=np.int64)
    R = curvature if curvature is not None else sum(kulkarni_nomizu(random_symmetric(), random_symmetric())
                                                    for _ in range(3))
    S = np.zeros((4, 4, 4), dtype=np.int64)
    for a in range(4):
        for b in range(a, 4):
            for c in range(4):
                S[a, b, c] = S[b, a, c] = ri()
    W = 2 * S - np.einsum('de,ecab,d->abc', ETA, R, A)
    return {'A': A, 'T': T, 'R': R, 'W': W, 'eps': volume_form()}


def reversed_data(d):
    """The blocks after t → −t: each index turned by FLIP, and each A carrying the sign of the current's reversal, so
    that A_t keeps its sign and A_i turns; the volume form's components unchanged."""
    def turn(x, sign):
        for axis in range(x.ndim):
            shape = [1] * x.ndim
            shape[axis] = 4
            x = x * FLIP.reshape(shape)
        return sign * x
    return {'A': turn(d['A'], -1), 'T': turn(d['T'], -1), 'W': turn(d['W'], -1), 'R': turn(d['R'], 1),
            'eps': d['eps']}


def pairings(slots):
    if not slots:
        yield []
        return
    first = slots[0]
    for i in range(1, len(slots)):
        for rest in pairings(slots[1:i] + slots[i + 1:]):
            yield [(first, slots[i])] + rest


def contractions(blocks, d):
    """Every contraction of the blocks' product to one free index, raised with η: one 4-vector for each choice of the
    free slot and each pairing of the rest."""
    arrays = [d[b] for b in blocks]
    total = sum(a.ndim for a in arrays)
    out = []
    for free in range(total):
        rest = [s for s in range(total) if s != free]
        for pairs in pairings(rest):
            letter = [''] * total
            letter[free] = 'y'
            operands, subscripts = [], []
            for i, (u, v) in enumerate(pairs):
                letter[u], letter[v] = SLOT[2 * i], SLOT[2 * i + 1]
                operands.append(ETA)
                subscripts.append(SLOT[2 * i] + SLOT[2 * i + 1])
            k = 0
            for arr in arrays:
                operands.append(arr)
                subscripts.append(''.join(letter[k:k + arr.ndim]))
                k += arr.ndim
            operands.append(ETA)
            subscripts.append('yz')
            out.append(np.einsum(','.join(subscripts) + '->z', *operands, optimize=True))
    return out


BLOCKS = {
    'linear': [('W',), ('R', 'A'), ('eps', 'W'), ('eps', 'R', 'A')],
    'quadratic': [('A', 'T'), ('eps', 'A', 'T')],
    'cubic': [('A', 'A', 'A'), ('eps', 'A', 'A', 'A')],
}


def columns(samples, products):
    """Each contraction's values over every sample, one column apiece."""
    cols = []
    for blocks in products:
        each = [contractions(blocks, s) for s in samples]
        cols += [np.concatenate([e[j] for e in each]) for j in range(len(each[0]))]
    return cols


def exact_rank(cols):
    """The rank over the rationals of the columns, distinct and nonzero ones kept, by elimination in fractions."""
    rows = [[Fraction(int(x)) for x in c] for c in {tuple(int(x) for x in c) for c in cols} if any(c)]
    rank = 0
    for j in range(len(rows[0]) if rows else 0):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][j] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i][j] != 0:
                f = rows[i][j] / rows[rank][j]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def turning(blocks, samples):
    """+1 where every contraction of the blocks turns as the current does under t → −t, −1 where every one turns the
    other way, 0 otherwise or where all vanish."""
    before = columns(samples, [blocks])
    after = columns([reversed_data(s) for s in samples], [blocks])
    sign = np.tile(CURRENT, len(samples))
    nonzero = [(b, a) for b, a in zip(before, after) if b.any()]
    if not nonzero:
        return 0
    if all((a == sign * b).all() for b, a in nonzero):
        return 1
    if all((a == -sign * b).all() for b, a in nonzero):
        return -1
    return 0


POINTS = [point_data() for _ in range(4)]
spans = {name: exact_rank(columns(POINTS, products)) for name, products in BLOCKS.items()}
spans['all'] = exact_rank(sum((columns(POINTS, products) for products in BLOCKS.values()), []))
volume_linear = exact_rank(columns(POINTS, [('eps', 'W'), ('eps', 'R', 'A')]))
counted = sum(len(columns(POINTS[:1], [b])) for products in BLOCKS.values() for b in products)
C.check(CLASS, 'contractions', 'counted apart, every contraction of the blocks to one free index: the linear ones span '
        'four dimensions, those with the volume form vanish, the quadratic ones span four and the cubic ones one, nine '
        'in all', spans['linear'] == 4 and volume_linear == 0 and spans['quadratic'] == 4 and spans['cubic'] == 1
        and spans['all'] == 9, route='second',
        detail=f"contractions {counted}; linear {spans['linear']}; quadratic {spans['quadratic']}; "
               f"cubic {spans['cubic']}; all {spans['all']}")
TURN = {blocks: turning(blocks, POINTS) for products in BLOCKS.values() for blocks in products
        if exact_rank(columns(POINTS, [blocks]))}
removed = exact_rank(columns(POINTS, [b for b, s in TURN.items() if s == -1]))
C.check(CLASS, 'contractions_evenness', 'counted apart, under t → −t the linear and cubic contractions and the '
        'quadratic one with the volume form turn as the current does, and the quadratic ones without it the other way, '
        'spanning three: evenness removes three',
        TURN == {('W',): 1, ('R', 'A'): 1, ('A', 'T'): -1, ('eps', 'A', 'T'): 1, ('A', 'A', 'A'): 1} and removed == 3,
        route='second', detail=f'removed {removed}')


def without_bianchi():
    """A planted curvature: antisymmetric in each pair and symmetric under their exchange, but without the first
    Bianchi identity (a random symmetric form on bivectors)."""
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    B = np.zeros((4,) * 4, dtype=np.int64)
    for i, (a, b) in enumerate(pairs):
        for j, (c, d) in enumerate(pairs[i:], start=i):
            v = ri()
            for (p, q, s) in ((a, b, 1), (b, a, -1)):
                for (u, w, s2) in ((c, d, 1), (d, c, -1)):
                    B[p, q, u, w] = B[u, w, p, q] = s * s2 * v
    return B


planted = exact_rank(columns([point_data(without_bianchi()) for _ in range(4)], BLOCKS['linear']))
C.check(CLASS, 'contractions_plant', 'the count tells a wrong curvature apart: without the first Bianchi identity the '
        'linear contractions span more than four', planted > 4, route='second', detail=f'planted linear {planted}')


# ==== step.maxwell.selection =========================================================================================
SEL = ('box', 'grad div', 'ric A', 'R A', 'eps A DA', 'A A A')
rows, rows_all = [], []
for _ in range(4):
    gm = random_metric()
    J = Jet(gm)
    A = [poly(rq(), 3) for _ in N4]
    zeta = poly(0, 3)
    Az = [A[a] + sp.diff(zeta, V4[a]) / GC for a in N4]
    before, after = candidates(J, A, GC), candidates(J, Az, GC)
    rows += [[after[n][k] - before[n][k] for n in SEL] for k in N4]
    rows_all += [[after[n][k] - before[n][k] for n in NAMES if n not in ('div grad', 'eps DDA')] for k in N4]
M = DomainMatrix([[sp.QQ(sp.Rational(x).p, sp.Rational(x).q) for x in r] for r in rows], (len(rows), len(SEL)), sp.QQ)
null = M.to_Matrix().nullspace()
vec = (null[0] / null[0][0]) if len(null) == 1 else None
MAXWELL = sp.Matrix([1, -1, -1, 0, 0, 0])
n_all = len(NAMES) - 2
M_all = sp.Matrix(rows_all)
null_all = DomainMatrix([[sp.QQ(sp.Rational(x).p, sp.Rational(x).q) for x in r] for r in rows_all],
                        (len(rows_all), n_all), sp.QQ).rank()
C.check(SELECT, 'jets', 'the change under A → A + (1/k)∂ζ vanishes for every ζ and A only on the line of '
        '(□A^ν, ∇^ν∇_μA^μ, R^ν_μA^μ, RA^ν) = (1, −1, −1, 0) with every nonlinear term zero, which is ∇_μF^{μν}; '
        'without evenness the same', vec == MAXWELL and n_all - null_all == 1,
        detail=f'null {len(null)}; without evenness null {n_all - null_all}')

# second route: the commutator on the held form, whole, and the three changes independent there
Uf = sp.Function('U')(*V4)
zf = sp.Function('zeta')(*V4)
gH = held(Uf)
giH = sp.diag(-sp.exp(2 * Uf), *[sp.exp(-2 * Uf)] * 3)
dgH = [[[sp.diff(gH[a, b], v) for v in V4] for b in N4] for a in N4]
GH = [[[sp.simplify(sum(giH[a, d] * (dgH[d][c][b] + dgH[d][b][c] - dgH[b][c][d]) for d in N4) / 2) for c in N4]
       for b in N4] for a in N4]


def nab_vec(Vu):
    return [[sp.diff(Vu[a], V4[b]) + sum(GH[a][b][c] * Vu[c] for c in N4) for a in N4] for b in N4]


def nab_mixed(T):
    return [[[sp.diff(T[b][a], V4[c]) + sum(GH[a][c][d] * T[b][d] - GH[d][c][b] * T[d][a] for d in N4) for a in N4]
             for b in N4] for c in N4]


RicH = sp.Matrix(4, 4, lambda b, d: sum(sp.diff(GH[a][d][b], V4[a]) - sp.diff(GH[a][a][b], V4[d])
                                        + sum(GH[a][a][e] * GH[e][d][b] - GH[a][d][e] * GH[e][a][b] for e in N4)
                                        for a in N4))
gradz = [sum(giH[a, b] * sp.diff(zf, V4[b]) for b in N4) for a in N4]             # ∇^a ζ
DD = nab_mixed(nab_vec(gradz))
box_grad = [sum(giH[c, b] * DD[c][b][nu] for c in N4 for b in N4) for nu in N4]   # □∇^νζ
box_z = sum(nab_vec(gradz)[a][a] for a in N4)                                      # □ζ
grad_box = [sum(giH[nu, c] * sp.diff(box_z, V4[c]) for c in N4) for nu in N4]      # ∇^ν□ζ
ric_grad = [sum(giH[nu, a] * RicH[a, m] * gradz[m] for a in N4 for m in N4) for nu in N4]
commutator_ok = all(sp.simplify(sp.expand(box_grad[nu] - grad_box[nu] - ric_grad[nu])) == 0 for nu in N4)
Rs_H = sum(giH[a, b] * RicH[a, b] for a in N4 for b in N4)
specific = {Uf: (t * X[0] + X[1] ** 2 - X[0] * X[2] / 3) / 5, zf: X[0] ** 3 + t * X[1] * X[2] - t ** 2 * X[2]}
pts = [{t: sp.Rational(1, 3), X[0]: sp.Rational(1, 2), X[1]: -1, X[2]: sp.Rational(2, 3)},
       {t: -1, X[0]: sp.Rational(1, 4), X[1]: sp.Rational(1, 2), X[2]: 1}]


three = []
for pt in pts:
    for nu in N4:
        three.append([sp.N(e.subs(specific).doit().subs(pt), 40) for e in (grad_box[nu], ric_grad[nu], Rs_H * gradz[nu])])
three_rank = sp.Matrix(three).rank(iszerofunc=lambda v: abs(v) < 1e-25)
C.check(SELECT, 'held form', 'on the held form, for every U(t, x) and ζ, □∇^νζ − ∇^ν□ζ = R^ν_μ∇^μζ, computed whole, and '
        '∇^ν□ζ, R^ν_μ∇^μζ and R∇^νζ are independent there: the linear terms change by (c₁ + c₂)∇^ν□ζ '
        '+ (c₁ + c₃)R^ν_μ∇^μζ + c₄R∇^νζ, zero only at (1, −1, −1, 0)', commutator_ok and three_rank == 3,
        route='second', detail=f'rank {three_rank}')


# ==== step.maxwell.charge ============================================================================================
ok_charge = True
for _ in range(2):
    J = Jet(random_metric())
    A = [poly(rq(), 3) for _ in N4]
    Fdown = [[sp.diff(A[b], V4[a]) - sp.diff(A[a], V4[b]) for b in N4] for a in N4]
    Fup = [[truncate(sum(J.gi[m, a] * J.gi[n_, b] * Fdown[a][b] for a in N4 for b in N4), V4, 2) for n_ in N4]
           for m in N4]
    # J^ν = ∇_μF^{μν} = ∂_μF^{μν} + Γ^μ_μλF^{λν} + Γ^ν_μλF^{μλ}, then ∇_νJ^ν = ∂_νJ^ν + Γ^ν_νλJ^λ
    Jv = [truncate(sum(sp.diff(Fup[m][n_], V4[m]) for m in N4)
                   + sum(J.G[m][m][l] * Fup[l][n_] + J.G[n_][m][l] * Fup[m][l] for m in N4 for l in N4), V4, 1)
          for n_ in N4]
    divJ = sum(sp.diff(Jv[n_], V4[n_]) for n_ in N4).subs(PT) + sum(J.G0[n_][n_][l] * Jv[l].subs(PT)
                                                                     for n_ in N4 for l in N4)
    ok_charge &= sp.expand(divJ) == 0 and any(e.subs(PT) != 0 for e in Jv)
C.check(CHARGE, 'identity', 'for every connection on a curved metric ∇_ν∇_μF^{μν} = 0, on random rational jets at a '
        'point', ok_charge)

Af = [sp.Function(f'A{a}')(*V4) for a in N4]
sqrtg = sp.exp(2 * Uf)                                                             # √−g of the held form
FH = [[sum(giH[m, a] * giH[n_, b] * (sp.diff(Af[b], V4[a]) - sp.diff(Af[a], V4[b])) for a in N4 for b in N4)
       for n_ in N4] for m in N4]
JH = [sum(sp.diff(sqrtg * FH[m][n_], V4[m]) for m in N4) / sqrtg for n_ in N4]
C.check(CHARGE, 'held form', 'on the held form, for every U and connection, (1/√−g)∂_ν(√−g ∇_μF^{μν}) = 0, computed '
        'whole', sp.simplify(sp.expand(sum(sp.diff(sqrtg * JH[n_], V4[n_]) for n_ in N4))) == 0, route='second')

# the current: ∇_ν(q n u^ν) = 0 is ∂_t n_q + ∂_i(n_q v^i) = 0 for the charge's coordinate density n_q = √−g n u^t
nf = sp.Function('n')(*V4)
vf = [sp.Function(f'v{i + 1}')(*V4) for i in range(3)]
ut = sp.Function('u_t')(*V4)
u = [ut] + [ut * e for e in vf]
cont_cov = sum(sp.diff(sqrtg * nf * u[a], V4[a]) for a in N4) / sqrtg
nq = sqrtg * nf * ut
cont_coord = sp.diff(nq, t) + sum(sp.diff(nq * vf[i], X[i]) for i in range(3))
C.check(CHARGE, 'current', 'the current q n u^ν is conserved exactly when the charge’s coordinate density '
        'n_q = √−g n u^t obeys continuity, ∂_t n_q + ∂_i(n_q v^i) = 0', sp.simplify(cont_cov * sqrtg - cont_coord) == 0)

# the Coulomb limit: static, flat, A_i = 0, u^t = 1; with c restored, g_tt = −c². The coupling fixes A_t's sign:
# iħD_tψ = iħ(∂_t − i(q/ħ)A_t)ψ against Schrödinger's iħ∂_tψ − qφψ for a charge in the potential φ
c, eps0, qch = sp.symbols('c varepsilon_0 q', positive=True)
mu0 = sp.Symbol('mu_0')
hbar = sp.Symbol('hbar', positive=True)
At_s, phi_s, psi_s = sp.symbols('A_t phi psi')
At_sol = sp.solve(sp.Eq(sp.I * hbar * (-sp.I * qch / hbar * At_s) * psi_s, -qch * phi_s * psi_s), At_s)
phi = sp.Function('phi')(*X)
nX = sp.Function('n')(*X)
eta = sp.diag(-c ** 2, 1, 1, 1)
etai = eta.inv()
Ast = [-phi, 0, 0, 0]
Fst = [[sum(etai[m, a] * etai[n_, b] * (sp.diff(Ast[b], V4[a]) - sp.diff(Ast[a], V4[b])) for a in N4 for b in N4)
        for n_ in N4] for m in N4]
gauss_t = sum(sp.diff(Fst[0][m], V4[m]) for m in N4)                              # ∂_μF^{tμ}
coulomb = {sp.Derivative(phi, X[0], 2): -qch * nX / eps0 - sp.diff(phi, X[1], 2) - sp.diff(phi, X[2], 2)}
mu0_sol = sp.solve(sp.Eq(sp.expand(gauss_t).subs(coulomb), mu0 * qch * nX), mu0)
r_ = sp.Symbol('r', positive=True)
th, ph_ = sp.symbols('theta varphi', real=True)
phi_pt = qch / (4 * sp.pi * eps0 * r_)                                             # a point charge's potential
flux = sp.integrate(sp.integrate(-sp.diff(phi_pt, r_) / c ** 2 * r_ ** 2 * sp.sin(th), (th, 0, sp.pi)), (ph_, 0, 2 * sp.pi))
mu0_flux = sp.solve(sp.Eq(flux, mu0 * qch), mu0)                                   # ∮F^{tr} dA = μ₀ q, F^{ti} = −∂_iφ/c²
C.check(CHARGE, 'coulomb', 'the coupling fixes A_t = −φ, and the Coulomb limit, ∇²φ = −q n/ε₀, then fixes μ₀ in '
        '∇_μF^{νμ} = μ₀ j^ν, the order this signature sets, at 1/(ε₀c²), the vacuum permeability',
        At_sol == [-phi_s] and mu0_sol == [1 / (eps0 * c ** 2)])
C.check(CHARGE, 'point charge', 'the same from a point charge’s flux through a sphere about it', mu0_flux == mu0_sol,
        route='second')

# ==== step.maxwell.gauss and step.maxwell.medium =====================================================================
Uc = sp.Function('U')(*V4)
gC = sp.diag(-c ** 2 * sp.exp(-2 * Uc), *[sp.exp(2 * Uc)] * 3)
giC = gC.inv()
sqrtC = sp.sqrt(sp.factor(-gC.det()))
sqrtC = c * sp.exp(2 * Uc)
assert sp.simplify(sqrtC ** 2 + gC.det()) == 0
dgC = [[[sp.diff(gC[a, b], v) for v in V4] for b in N4] for a in N4]
GC4 = [[[sp.simplify(sum(giC[a, d] * (dgC[d][cc][b] + dgC[d][b][cc] - dgC[b][cc][d]) for d in N4) / 2) for cc in N4]
        for b in N4] for a in N4]
FC = [[sum(giC[m, a] * giC[n_, b] * (sp.diff(Af[b], V4[a]) - sp.diff(Af[a], V4[b])) for a in N4 for b in N4)
       for n_ in N4] for m in N4]
div_t = sum(sp.diff(FC[0][m], V4[m]) for m in N4) + sum(GC4[m][m][l] * FC[0][l] + GC4[0][m][l] * FC[l][m]
                                                       for m in N4 for l in N4)       # ∇_μF^{tμ}
Pi = [sqrtC * FC[0][i] / (mu0 * c) for i in range(1, 4)]
gauss_ok = sp.simplify(sp.expand(div_t * sqrtC / (mu0 * c) - sum(sp.diff(Pi[i], X[i]) for i in range(3)))) == 0
E_field = [sp.diff(Af[0], X[i]) - sp.diff(Af[i + 1], t) for i in range(3)]         # E_i = −∂_iφ − ∂_tA_i, A_t = −φ
Pi_held = [sp.simplify(e.subs(mu0, mu0_sol[0])) for e in Pi]
held_ok = all(sp.simplify(Pi_held[i] - eps0 * sp.exp(2 * Uc) * E_field[i]) == 0 for i in range(3))
flat_ok = all(sp.simplify(Pi_held[i].subs(Uc, 0).doit() - eps0 * E_field[i]) == 0 for i in range(3))
C.check(GAUSS, 'time component', 'on the held form’s metric with g̃ flat, for every U(t, x), the time component '
        '∇_μF^{tμ} = μ₀ j^t is ∂_iΠ^i = q n_q with Π^i = √−g F^{ti}/(μ₀c) and n_q = √−g n u^t/c; with μ₀ as the '
        'Coulomb limit fixes it Π = ε₀e^{2U}E, and Π = ε₀E in flat space', gauss_ok and held_ok and flat_ok)
# second route: Minkowski space, its own partial derivatives
Fm = [[sum(etai[m, a] * etai[n_, b] * (sp.diff(Af[b], V4[a]) - sp.diff(Af[a], V4[b])) for a in N4 for b in N4)
       for n_ in N4] for m in N4]
lhs_t = sum(sp.diff(Fm[0][m], V4[m]) for m in N4) * c / (mu0_sol[0] * c)          # √−η = c
C.check(GAUSS, 'minkowski', 'in Minkowski space ∂_μF^{tμ}√−η/(μ₀c) = ∇·(ε₀E)', sp.simplify(
    lhs_t - sum(sp.diff(eps0 * E_field[i].subs(Uc, 0), X[i]) for i in range(3))) == 0, route='second')

# the medium: √−g g^{μα}g^{νβ} against Minkowski's, ε from the (t, i) block, 1/μ from the (i, j) block
ratio_e = sp.simplify((sqrtC * giC[0, 0] * giC[1, 1]) / (c * etai[0, 0] * etai[1, 1]))
ratio_m = sp.simplify((sqrtC * giC[1, 1] * giC[2, 2]) / (c * etai[1, 1] * etai[2, 2]))
eps_r, mu_r = ratio_e, 1 / ratio_m
C.check(MEDIUM, 'constitutive', 'on the held form’s metric with g̃ flat √−g F^{μν} gives D = ε₀εE and H = B/(μ_v μ) with '
        'ε = μ = e^{2U}', sp.simplify(eps_r - sp.exp(2 * Uc)) == 0 and sp.simplify(mu_r - sp.exp(2 * Uc)) == 0)
# second route: conformal invariance, g = e^{2U} ĝ with ĝ = −c²e^{−4U}dt² + δ
gh_ = sp.diag(-c ** 2 * sp.exp(-4 * Uc), 1, 1, 1)
ghi = gh_.inv()
sqrth = c * sp.exp(-2 * Uc)
conf = all(sp.simplify(sqrtC * giC[m, a] * giC[n_, b] - sqrth * ghi[m, a] * ghi[n_, b]) == 0
           for m in N4 for n_ in N4 for a in N4 for b in N4)
speed = c * sp.exp(-2 * Uc)                                                         # ĝ's null rays: speed² = −ĝ_tt/ĝ_xx
C.check(MEDIUM, 'conformal', 'g = e^{2U}ĝ, and √−g g^{μα}g^{νβ} = √−ĝ ĝ^{μα}ĝ^{νβ} in four dimensions: Maxwell’s '
        'equations are ĝ’s, whose light moves at ce^{−2U}, an index e^{2U} with index² = εμ',
        conf and sp.simplify(gC - sp.exp(2 * Uc) * gh_).is_zero_matrix
        and sp.simplify(speed ** 2 + gh_[0, 0] / gh_[1, 1]) == 0
        and sp.simplify((c / speed) ** 2 - eps_r * mu_r) == 0 and sp.simplify(c / speed - eps_r) == 0, route='second')

# ---- displays ------------------------------------------------------------------------------------------------------
TEX = {'box': r'\nabla_\mu\nabla^\mu A^\nu', 'grad div': r'\nabla^\nu\nabla_\mu A^\mu', 'ric A': r'R^\nu{}_\mu A^\mu',
       'R A': r'RA^\nu', 'A DA': r'k\,A^\mu\nabla_\mu A^\nu', 'A divA': r'k\,A^\nu\nabla_\mu A^\mu',
       'A gradA': r'k\,A_\mu\nabla^\nu A^\mu', 'eps A DA': r'k\,\varepsilon^{\nu\mu\alpha\beta}A_\mu\nabla_\alpha A_\beta',
       'A A A': r'k^2A_\mu A^\mu A^\nu'}
C.display('display.maxwell.class_terms', CLASS, r',\ '.join(TEX[n] for n in KEPT))
C.display('display.maxwell.odd_terms', CLASS, r',\ '.join(TEX[n] for n in REMOVED))
C.display('display.maxwell.selection', SELECT, sp.latex(sp.Tuple(*vec[:4])), lhs=r'(c_1, c_2, c_3, c_4)')
C.display('display.maxwell.commutator', SELECT, r'R^\nu{}_\mu\nabla^\mu\zeta',
          lhs=r'\nabla_\mu\nabla^\mu\nabla^\nu\zeta - \nabla^\nu\nabla_\mu\nabla^\mu\zeta')
C.display('display.maxwell.coulomb', CHARGE, sp.latex(mu0_sol[0], symbol_names={eps0: r'\varepsilon_0'}),
          lhs=r'\mu_0')
C.display('display.maxwell.gauss', GAUSS, r'\varepsilon_0 e^{2U}E_i', lhs=r'\Pi^i = \frac{\sqrt{-g}\,F^{ti}}{\mu_0 c}')
C.display('display.maxwell.medium', MEDIUM, r'\varepsilon = \mu = ' + sp.latex(eps_r.subs(Uc, sp.Symbol('U'))))

sys.exit(C.finish())
