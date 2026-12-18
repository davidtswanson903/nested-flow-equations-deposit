#!/usr/bin/env python3
"""Completeness (lemma.completeness): the class's list, counted. Every term the class's conditions allow, in each
of its three equations.

The conditions, as the class's equations carry them (definition.strain_class, hypothesis.class):
  local          each term a polynomial, at a point, in the fields and finitely many of their derivatives there;
  covariant      each term a tensor on the slice under every relabeling of space, so the shift enters only through
                 the strain K_ij and the balance's own (∂_t − ℒ_b), and N only through a_i = ∂_i ln N and the one
                 factor N its left side calls for (a constant change of time's unit, t → st, scales N and ∂_t alike);
  no length      every term of one equation carries the same number of derivatives, the strain carrying one: two in
                 the scalar constraint, the balance and the momentum constraint;
  second order in the motion   at most the strain's square, which with no length is all two derivatives allow;
  even under time reversal     each term with its equation's parity: K is odd, so the scalar constraint and the
                 balance keep the terms even in K and the momentum constraint, whose source J is odd, the odd ones.

Its building blocks, each with its weight (derivatives), parity under time reversal and rank: γ_ij (0, even, 2);
K_ij (1, odd, 2); a_i (1, even, 1); R_ij (2, even, 2), the whole curvature in three dimensions; D_ia_j (2, even, 2,
symmetric, since a is a gradient); D_kK_ij (2, odd, 3). The blocks' weights and parities are computed on fields in
class_fields.py. Two choices the documents leave open are carried, each counted both ways: whether the volume form
ε_ijk may enter (a term odd under reflection of space), and whether the lapse's own rate ν = N⁻¹(∂_t − ℒ_b) ln N
(1, odd, 0), with its gradient D_iν (2, odd, 1), and its rate ν̇ = N⁻¹(∂_t − ℒ_b)ν (2, even, 0) count as motion:
L0 neither, L1 ν, L2 ν and ν̇.

Its steps, each check filed under one:
  step.completeness.count     every contraction of the blocks of weight two, in each equation, under each choice: the
                              named terms span them all and are independent, so their number is the list's dimension;
                              computed by exact polynomial algebra on generic components; second route the
                              contractions enumerated apart, as index strings, the dimension the rank of their values
                              on random rational tensors
  step.completeness.evenness  what evenness removes: the terms of the wrong parity in each equation, under each choice.
                              Without the volume form it removes nothing, under every choice: each block of weight one
                              has the parity of its rank plus one and each of weight two the parity of its rank, so
                              every term of weight two is odd under time reversal exactly when its rank is odd, and a
                              term of the equation's rank already has the equation's parity. Only ε_ijk, of rank three,
                              changes a term's rank by an odd number, and with it evenness removes the balance's two
                              volume-form terms and nothing else
  step.completeness.list      the class's own terms against the whole list: the dimension they span, and the terms
                              that complete it

Writes paper/displays/display.completeness.*.tex and workings/out/class_count.json; exits 1 on any failure.
"""
import fractions
import itertools
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402
from sympy.polys.matrices import DomainMatrix  # noqa: E402

from adm import N3, PAIRS, Checks  # noqa: E402

COUNT = 'step.completeness.count'
EVEN = 'step.completeness.evenness'
LIST = 'step.completeness.list'

C = Checks('class_count', HERE.parent)

# The blocks: rank, weight, parity under time reversal (1 odd), and the symmetry of their slots.
SPEC = {'K': (2, 1, 1, 'sym'), 'a': (1, 1, 0, ''), 'R': (2, 2, 0, 'sym'), 'Da': (2, 2, 0, 'sym'),
        'DK': (3, 2, 1, 'last'), 'nu': (0, 1, 1, ''), 'Dnu': (1, 2, 1, ''), 'nudot': (0, 2, 0, '')}
CHOICES = {'L0': ('K', 'a', 'R', 'Da', 'DK'), 'L1': ('K', 'a', 'R', 'Da', 'DK', 'nu', 'Dnu'),
           'L2': ('K', 'a', 'R', 'Da', 'DK', 'nu', 'Dnu', 'nudot')}
RATE = {'L0': 'no lapse rate', 'L1': 'the lapse rate ν', 'L2': 'ν and its rate'}
EPS = {'P0': 'no volume form', 'P1': 'the volume form admitted'}
EQUATIONS = {'scalar': (0, 0), 'balance': (2, 0), 'momentum': (1, 1)}  # rank, the equation's own parity


def monomials(blocks, weight=2):
    """Every multiset of blocks whose weights add to `weight`."""
    out = []
    for n in range(1, weight + 1):
        for combo in itertools.combinations_with_replacement(blocks, n):
            if sum(SPEC[b][1] for b in combo) == weight:
                out.append(combo)
    return out


def levi(i, j, k):
    return (i - j) * (j - k) * (k - i) // 2


# ---- the first route: every contraction as a pairing of slots, on generic symbolic components ----------------------
def symbolic_blocks():
    """Each block's components in an orthonormal frame at the point, generic symbols with the block's symmetry."""
    out = {}
    for name, (rank, _, _, sym) in SPEC.items():
        if rank == 0:
            out[name] = sp.Symbol(name)
        elif rank == 1:
            out[name] = [sp.Symbol(f'{name}_{i}') for i in N3]
        elif rank == 2:
            out[name] = [[sp.Symbol(f'{name}_{min(i, j)}{max(i, j)}') for j in N3] for i in N3]
        else:
            out[name] = [[[sp.Symbol(f'{name}_{k}_{min(i, j)}{max(i, j)}') for j in N3] for i in N3] for k in N3]
    return out


SYM = symbolic_blocks()


def pairings(items):
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        for rest in pairings(items[1:k] + items[k + 1:]):
            yield [(first, items[k])] + rest


def component(factors, slots, values):
    """The product of the factors with each slot given its value."""
    out = sp.Integer(1)
    for f, name in enumerate(factors):
        idx = [values[(f, s)] for s in range(len(slots[f]))]
        if name == 'eps':
            v = levi(*idx)
            if v == 0:
                return sp.Integer(0)
            out *= v
        else:
            t = SYM[name]
            for i in idx:
                t = t[i]
            out *= t
    return out


def contractions(mono, rank, eps):
    """Each contraction of the monomial (with ε if asked) to a tensor of the given rank, as its list of components:
    the free slots taken in order, every other slot paired. For rank two the result is symmetrized, and γ_ij times a
    scalar is the contraction whose two free slots are the metric's own; a metric contracted with a slot only renames
    it, so it enters no other way."""
    factors = list(mono) + (['eps'] if eps else [])
    slots = [list(range(3 if n == 'eps' else SPEC[n][0])) for n in factors]
    flat = [(f, s) for f, sl in enumerate(slots) for s in sl]
    found = []
    for free in itertools.permutations(flat, rank):
        rest = [x for x in flat if x not in free]
        if len(rest) % 2:
            continue
        for pairs in pairings(rest):
            found.append(evaluate(factors, slots, free, pairs, rank))
    if rank == 2:  # γ_ij times each scalar contraction
        for comps in contractions(mono, 0, eps):
            found.append([comps[0] if i == j else sp.Integer(0) for (i, j) in PAIRS])
    return found


def evaluate(factors, slots, free, pairs, rank):
    outs = []
    targets = PAIRS if rank == 2 else [(i,) for i in N3] if rank == 1 else [()]
    for tv in targets:
        total = sp.Integer(0)
        orders = [tv, tv[::-1]] if rank == 2 and tv[0] != tv[1] else [tv]
        for order in orders:
            for pv in itertools.product(N3, repeat=len(pairs)):
                values = {slot: order[n] for n, slot in enumerate(free)}
                for (x, y), v in zip(pairs, pv):
                    values[x] = values[y] = v
                total += component(factors, slots, values)
        if rank == 2 and tv[0] == tv[1]:
            total *= 2
        outs.append(sp.expand(total))
    return outs


def span_rank(vectors):
    """The dimension of the space the vectors span, each a list of polynomials, by exact linear algebra on their
    coefficients."""
    keys, rows = {}, []
    for vec in vectors:
        row = {}
        for c, e in enumerate(vec):
            if e == 0:
                continue
            for mono, coeff in sp.Poly(e, *sorted(e.free_symbols, key=str)).as_dict().items():
                gens = tuple(sorted(e.free_symbols, key=str))
                key = (c, tuple((str(g), p) for g, p in zip(gens, mono) if p))
                row[keys.setdefault(key, len(keys))] = sp.Rational(coeff)
        rows.append(row)
    if not keys:
        return 0
    M = sp.zeros(len(rows), len(keys))
    for r, row in enumerate(rows):
        for k, v in row.items():
            M[r, k] = v
    return DomainMatrix.from_Matrix(M).convert_to(sp.QQ).rank()


def candidates_first(equation, choice, eps_choice):
    """Every contraction for an equation under a choice, grouped by parity (time, space)."""
    rank, _ = EQUATIONS[equation]
    groups = {}
    for mono in monomials(CHOICES[choice]):
        tpar = sum(SPEC[b][2] for b in mono) % 2
        for eps in ((False, True) if eps_choice == 'P1' else (False,)):
            for vec in contractions(mono, rank, eps):
                if any(e != 0 for e in vec):
                    groups.setdefault((tpar, int(eps)), []).append(vec)
    return groups


# ---- the named terms, on the symbolic components -----------------------------------------------------------------
def sym_terms():
    K, a, R, Da, DK = (SYM[n] for n in ('K', 'a', 'R', 'Da', 'DK'))
    nu, Dnu, nudot = SYM['nu'], SYM['Dnu'], SYM['nudot']
    trK = sum(K[i][i] for i in N3)
    KK = sum(K[i][j] * K[j][i] for i in N3 for j in N3)
    Rs = sum(R[i][i] for i in N3)
    aa = sum(a[i] ** 2 for i in N3)
    Dda = sum(Da[i][i] for i in N3)

    def m(f):
        return [sp.expand(f(i, j)) for (i, j) in PAIRS]

    def d(i, j):
        return 1 if i == j else 0

    def v(f):
        return [sp.expand(f(i)) for i in N3]

    def epsDK(i, j):
        return sum(levi(i, k, l) * DK[k][l][j] + levi(j, k, l) * DK[k][l][i] for k in N3 for l in N3)

    def epsaK(i, j):
        return sum(levi(i, k, l) * a[k] * K[l][j] + levi(j, k, l) * a[k] * K[l][i] for k in N3 for l in N3)
    return {
        'scalar': {'R': [Rs], 'K^2': [trK ** 2], 'K:K': [KK], 'a.a': [aa], 'D.a': [Dda],
                   'nu^2': [nu ** 2], 'nu K': [nu * trK], 'nudot': [nudot]},
        'balance': {'R_ij': m(lambda i, j: R[i][j]), 'g R': m(lambda i, j: d(i, j) * Rs),
                    'K K_ij': m(lambda i, j: trK * K[i][j]), 'K_ik K_kj': m(lambda i, j: sum(K[i][k] * K[k][j] for k in N3)),
                    'g K^2': m(lambda i, j: d(i, j) * trK ** 2), 'g K:K': m(lambda i, j: d(i, j) * KK),
                    'a_i a_j': m(lambda i, j: a[i] * a[j]), 'D_i a_j': m(lambda i, j: Da[i][j]),
                    'g a.a': m(lambda i, j: d(i, j) * aa), 'g D.a': m(lambda i, j: d(i, j) * Dda),
                    'g nu^2': m(lambda i, j: d(i, j) * nu ** 2), 'g nu K': m(lambda i, j: d(i, j) * nu * trK),
                    'nu K_ij': m(lambda i, j: nu * K[i][j]), 'g nudot': m(lambda i, j: d(i, j) * nudot),
                    'eps D K': m(epsDK), 'eps a K': m(epsaK)},
        'momentum': {'D_j K_ij': v(lambda i: sum(DK[j][i][j] for j in N3)), 'D_i K': v(lambda i: sum(DK[i][j][j] for j in N3)),
                     'a_j K_ij': v(lambda i: sum(a[j] * K[i][j] for j in N3)), 'a_i K': v(lambda i: a[i] * trK),
                     'D_i nu': v(lambda i: Dnu[i]), 'a_i nu': v(lambda i: a[i] * nu)},
    }


# Which named terms belong to which choice, and their parity (time, space).
NEEDS = {'nu^2': 'L1', 'nu K': 'L1', 'nudot': 'L2', 'g nu^2': 'L1', 'g nu K': 'L1', 'nu K_ij': 'L1',
         'g nudot': 'L2', 'D_i nu': 'L1', 'a_i nu': 'L1', 'eps D K': 'P1', 'eps a K': 'P1'}
ODD = {'eps D K': (1, 1), 'eps a K': (1, 1), 'D_j K_ij': (1, 0), 'D_i K': (1, 0), 'a_j K_ij': (1, 0), 'a_i K': (1, 0),
       'D_i nu': (1, 0), 'a_i nu': (1, 0)}


def admitted(name, choice, eps_choice):
    need = NEEDS.get(name)
    if need is None:
        return True
    if need == 'P1':
        return eps_choice == 'P1'
    return need <= choice


# ---- the second route: the contractions as index strings, their values on random rational tensors --------------------
F = fractions.Fraction
rng = random.Random(20261210)


def rq():
    return F(rng.randint(-9, 9), rng.randint(1, 7))


def sample():
    """Random rational blocks with each block's symmetry."""
    s = {}
    for name, (rank, _, _, sym) in SPEC.items():
        if rank == 0:
            s[name] = rq()
        elif rank == 1:
            s[name] = [rq() for _ in N3]
        elif rank == 2:
            t = [[None] * 3 for _ in N3]
            for i in N3:
                for j in range(i, 3):
                    t[i][j] = t[j][i] = rq()
            s[name] = t
        else:
            t = [[[None] * 3 for _ in N3] for _ in N3]
            for k in N3:
                for i in N3:
                    for j in range(i, 3):
                        t[k][i][j] = t[k][j][i] = rq()
            s[name] = t
    return s


SAMPLES = [sample() for _ in range(16)]  # more samples than any list has terms, so a rank is never capped by them


def strings(n_slots, rank):
    """Every way to write the slots as letters: the free letters 'i' (and 'j') once each, the dummy letters twice
    each, the dummies named in order of first appearance."""
    out = []

    def grow(prefix, used_free, next_dummy, open_dummies):
        if len(prefix) == n_slots:
            if used_free == rank and not open_dummies:
                out.append(tuple(prefix))
            return
        for f in 'ij'[:rank]:
            if f not in prefix:
                grow(prefix + [f], used_free + 1, next_dummy, open_dummies)
        for d in sorted(open_dummies):
            grow(prefix + [d], used_free, next_dummy, open_dummies - {d})
        if n_slots - len(prefix) - 1 >= len(open_dummies) + 1:
            d = 'pqrstuvw'[next_dummy]
            grow(prefix + [d], used_free, next_dummy + 1, open_dummies | {d})
    grow([], 0, 0, frozenset())
    return out


def value(factors, letters, s, free):
    """The contraction the letters name, its free letters at the given values, summed over the dummies."""
    dummies = sorted(set(letters) - set('ij'))
    total = F(0)
    for dv in itertools.product(N3, repeat=len(dummies)):
        at = dict(zip(dummies, dv)) | free
        prod = F(1)
        pos = 0
        for name in factors:
            r = 3 if name == 'eps' else SPEC[name][0]
            idx = [at[x] for x in letters[pos:pos + r]]
            pos += r
            if name == 'eps':
                prod *= levi(*idx)
            else:
                t = s[name]
                for i in idx:
                    t = t[i]
                prod *= t
            if prod == 0:
                break
        total += prod
    return total


def numeric_vector(factors, letters, rank):
    out = []
    for s in SAMPLES:
        if rank == 0:
            out.append(value(factors, letters, s, {}))
        elif rank == 1:
            out += [value(factors, letters, s, {'i': i}) for i in N3]
        else:
            out += [value(factors, letters, s, {'i': i, 'j': j}) + value(factors, letters, s, {'i': j, 'j': i})
                    for (i, j) in PAIRS]
    return out


def numeric_trace_vector(scalar_vec):
    """γ_ij times a scalar, sample by sample."""
    out = []
    for x in scalar_vec:
        out += [2 * x if i == j else F(0) for (i, j) in PAIRS]
    return out


def fraction_rank(rows):
    """Gaussian elimination over the rationals."""
    rows = [list(r) for r in rows if any(r)]
    rank, col = 0, 0
    ncols = len(rows[0]) if rows else 0
    while rank < len(rows) and col < ncols:
        piv = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if piv is None:
            col += 1
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        p = rows[rank][col]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                f = rows[r][col] / p
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[rank])]
        rank += 1
        col += 1
    return rank


def candidates_second(equation, choice, eps_choice):
    rank, _ = EQUATIONS[equation]
    groups = {}
    blocks = CHOICES[choice]
    for n in (1, 2):
        for mono in itertools.combinations_with_replacement(blocks, n):
            if sum(SPEC[b][1] for b in mono) != 2:
                continue
            tpar = sum(SPEC[b][2] for b in mono) % 2
            for eps in ((0, 1) if eps_choice == 'P1' else (0,)):
                factors = list(mono) + (['eps'] if eps else [])
                n_slots = sum(3 if f == 'eps' else SPEC[f][0] for f in factors)
                for letters in strings(n_slots, rank):
                    vec = numeric_vector(factors, letters, rank)
                    if any(vec):
                        groups.setdefault((tpar, eps), []).append(vec)
                if rank == 2:
                    for letters in strings(n_slots, 0):
                        vec = numeric_trace_vector(numeric_vector(factors, letters, 0))
                        if any(vec):
                            groups.setdefault((tpar, eps), []).append(vec)
    return groups


def num_terms(s):
    """The named terms on one random sample, written out apart from the first route's."""
    K, a, R, Da, DK, nu, Dnu, nd = (s[n] for n in ('K', 'a', 'R', 'Da', 'DK', 'nu', 'Dnu', 'nudot'))
    trK = sum(K[i][i] for i in N3)
    KK = sum(K[i][j] * K[i][j] for i in N3 for j in N3)
    Rs, aa, Dda = sum(R[i][i] for i in N3), sum(x * x for x in a), sum(Da[i][i] for i in N3)

    def sym(f):
        return [f(i, j) + f(j, i) for (i, j) in PAIRS]

    def g(x):
        return [2 * x if i == j else F(0) for (i, j) in PAIRS]
    return {
        'scalar': {'R': [Rs], 'K^2': [trK * trK], 'K:K': [KK], 'a.a': [aa], 'D.a': [Dda], 'nu^2': [nu * nu],
                   'nu K': [nu * trK], 'nudot': [nd]},
        'balance': {'R_ij': sym(lambda i, j: R[i][j]), 'g R': g(Rs), 'K K_ij': sym(lambda i, j: trK * K[i][j]),
                    'K_ik K_kj': sym(lambda i, j: sum(K[i][k] * K[k][j] for k in N3)), 'g K^2': g(trK * trK),
                    'g K:K': g(KK), 'a_i a_j': sym(lambda i, j: a[i] * a[j]), 'D_i a_j': sym(lambda i, j: Da[i][j]),
                    'g a.a': g(aa), 'g D.a': g(Dda), 'g nu^2': g(nu * nu), 'g nu K': g(nu * trK),
                    'nu K_ij': sym(lambda i, j: nu * K[i][j]), 'g nudot': g(nd),
                    'eps D K': sym(lambda i, j: sum(levi(i, k, l) * DK[k][l][j] for k in N3 for l in N3)),
                    'eps a K': sym(lambda i, j: sum(levi(i, k, l) * a[k] * K[l][j] for k in N3 for l in N3))},
        'momentum': {'D_j K_ij': [sum(DK[j][i][j] for j in N3) for i in N3],
                     'D_i K': [sum(DK[i][j][j] for j in N3) for i in N3],
                     'a_j K_ij': [sum(a[j] * K[i][j] for j in N3) for i in N3], 'a_i K': [a[i] * trK for i in N3],
                     'D_i nu': [Dnu[i] for i in N3], 'a_i nu': [a[i] * nu for i in N3]},
    }


NUM = [num_terms(s) for s in SAMPLES]


def num_named(equation, name):
    return [x for t in NUM for x in t[equation][name]]


SYMT = sym_terms()

# The class's own terms (definition.strain_class), as the directions they span once their coefficients range: the
# scalar constraint's ½R, αK², βK:K, (1 − ξ)a·a and c6 D²N/N = c6(D·a + a·a); the balance's R_ij, c1 to c4,
# −D_iD_jN/N = −(D_ia_j + a_ia_j), 2(1 − ξ)a_ia_j and c5 γ_ij D²N/N; the momentum constraint's D^j(K_ij − γ_ij K).
CLASS = {'scalar': [['R'], ['K^2'], ['K:K'], ['a.a'], ['D.a', 'a.a']],
         'balance': [['R_ij'], ['K K_ij'], ['K_ik K_kj'], ['g K^2'], ['g K:K'], ['a_i a_j'], ['D_i a_j', 'a_i a_j'],
                     ['g D.a', 'g a.a']],
         'momentum': [['D_j K_ij', '-D_i K']]}
# What completes the class's span to the whole list with neither choice: found by the list step, stated here to be
# checked there.
OUTSIDE = {'scalar': [], 'balance': ['g R', 'g a.a'], 'momentum': ['D_i K', 'a_j K_ij', 'a_i K']}
TEX = {'R': 'R', 'K^2': 'K^2', 'K:K': r'K^i{}_jK^j{}_i', 'a.a': r'a_ia^i', 'D.a': r'D_ia^i', 'nu^2': r'\nu^2',
       'nu K': r'\nu K', 'nudot': r'\dot\nu', 'R_ij': 'R_{ij}', 'g R': r'\gamma_{ij}R', 'K K_ij': 'KK_{ij}',
       'K_ik K_kj': r'K_{ik}K^k{}_j', 'g K^2': r'\gamma_{ij}K^2', 'g K:K': r'\gamma_{ij}K^k{}_lK^l{}_k',
       'a_i a_j': 'a_ia_j', 'D_i a_j': 'D_ia_j', 'g a.a': r'\gamma_{ij}a_ka^k', 'g D.a': r'\gamma_{ij}D_ka^k',
       'g nu^2': r'\gamma_{ij}\nu^2', 'g nu K': r'\gamma_{ij}\nu K', 'nu K_ij': r'\nu K_{ij}',
       'g nudot': r'\gamma_{ij}\dot\nu', 'eps D K': r'\varepsilon_{ikl}D^kK^l{}_j + \varepsilon_{jkl}D^kK^l{}_i',
       'eps a K': r'\varepsilon_{ikl}a^kK^l{}_j + \varepsilon_{jkl}a^kK^l{}_i', 'D_j K_ij': 'D^jK_{ij}',
       'D_i K': 'D_iK', 'a_j K_ij': 'a^jK_{ij}', 'a_i K': 'a_iK', 'D_i nu': r'D_i\nu', 'a_i nu': r'a_i\nu'}


def combo_sym(equation, names):
    vecs = [SYMT[equation][n.lstrip('-')] for n in names]
    signs = [-1 if n.startswith('-') else 1 for n in names]
    return [sp.expand(sum(s * v[c] for s, v in zip(signs, vecs))) for c in range(len(vecs[0]))]


def combo_num(equation, names):
    vecs = [num_named(equation, n.lstrip('-')) for n in names]
    signs = [-1 if n.startswith('-') else 1 for n in names]
    return [sum(s * v[c] for s, v in zip(signs, vecs)) for c in range(len(vecs[0]))]


def named(equation, choice, eps_choice):
    return [n for n in SYMT[equation] if admitted(n, choice, eps_choice)]


CASES = [(ch, ep) for ch in CHOICES for ep in EPS]

# ---- the count ---------------------------------------------------------------------------------------------------
DIM1, DIM2, GROUPS1, GROUPS2 = {}, {}, {}, {}
for eq in EQUATIONS:
    ok1 = ok2 = agree = True
    for ch, ep in CASES:
        g1 = candidates_first(eq, ch, ep)
        allv = [v for vs in g1.values() for v in vs]
        names = named(eq, ch, ep)
        nv = [SYMT[eq][n] for n in names]
        d_all, d_named, d_both = span_rank(allv), span_rank(nv), span_rank(allv + nv)
        ok1 &= d_all == d_named == d_both == len(names)
        DIM1[eq, ch, ep], GROUPS1[eq, ch, ep] = d_all, {k: span_rank(v) for k, v in g1.items()}
        g2 = candidates_second(eq, ch, ep)
        allv2 = [v for vs in g2.values() for v in vs]
        nv2 = [num_named(eq, n) for n in names]
        e_all, e_named, e_both = fraction_rank(allv2), fraction_rank(nv2), fraction_rank(allv2 + nv2)
        ok2 &= e_all == e_named == e_both == len(names)
        DIM2[eq, ch, ep], GROUPS2[eq, ch, ep] = e_all, {k: fraction_rank(v) for k, v in g2.items()}
        agree &= DIM2[eq, ch, ep] == DIM1[eq, ch, ep] and GROUPS2[eq, ch, ep] == GROUPS1[eq, ch, ep]
    dims = '; '.join(f'{ch} {ep} {DIM1[eq, ch, ep]}' for ch, ep in CASES)
    C.check(COUNT, eq, f'the {eq} equation: the named terms span every contraction the conditions allow and are '
            'independent, under each choice', ok1, detail=dims)
    C.check(COUNT, f'{eq} values', f'the {eq} equation: the same, on random rational tensors, with the same '
            'dimension in each parity under each choice', ok2 and agree, route='second',
            detail='; '.join(f'{ch} {ep} {DIM2[eq, ch, ep]}' for ch, ep in CASES))

# ---- what evenness removes ---------------------------------------------------------------------------------------
REMOVED = {}
for eq, (_, own) in EQUATIONS.items():
    for ch, ep in CASES:
        REMOVED[eq, ch, ep] = sum(d for (tp, _), d in GROUPS1[eq, ch, ep].items() if tp != own)
odd_names = {eq: [n for n in SYMT[eq] if ODD.get(n, (0, 0))[0] != EQUATIONS[eq][1]] for eq in EQUATIONS}
C.check(EVEN, 'none without the volume form', 'with no volume form evenness removes nothing in any equation, '
        'under each choice of the lapse rate', all(REMOVED[eq, ch, 'P0'] == 0 for eq in EQUATIONS for ch in CHOICES),
        detail='; '.join(f'{eq} {ch} {REMOVED[eq, ch, "P0"]}' for eq in EQUATIONS for ch in CHOICES))
C.check(EVEN, 'the volume form', 'with the volume form evenness removes from the balance the two terms with ε, '
        'odd under time reversal and under reflection, and nothing else in any equation; no term with ε survives it',
        all(REMOVED[eq, ch, 'P1'] == (2 if eq == 'balance' else 0) for eq in EQUATIONS for ch in CHOICES)
        and odd_names == {'scalar': [], 'balance': ['eps D K', 'eps a K'], 'momentum': []}
        and all(GROUPS1[eq, ch, 'P1'].get((EQUATIONS[eq][1], 1), 0) == 0 for eq in EQUATIONS for ch in CHOICES),
        detail='; '.join(f'{eq} {ch} {REMOVED[eq, ch, "P1"]}' for eq in EQUATIONS for ch in CHOICES))
ok = True
for eq, (_, own) in EQUATIONS.items():
    for ch, ep in CASES:
        removed2 = sum(d for (tp, _), d in GROUPS2[eq, ch, ep].items() if tp != own)
        named_odd = [num_named(eq, n) for n in named(eq, ch, ep) if ODD.get(n, (0, 0))[0] != own]
        ok &= removed2 == REMOVED[eq, ch, ep] == (fraction_rank(named_odd) if named_odd else 0)
C.check(EVEN, 'values', 'on random rational tensors the terms of the wrong parity span the same dimensions, '
        'and are the named odd terms', ok, route='second')

# ---- the class's own terms against the list ----------------------------------------------------------------------
SPAN1, SPAN2 = {}, {}
ok1 = ok2 = True
for eq in EQUATIONS:
    cls1 = [combo_sym(eq, c) for c in CLASS[eq]]
    cls2 = [combo_num(eq, c) for c in CLASS[eq]]
    SPAN1[eq], SPAN2[eq] = span_rank(cls1), fraction_rank(cls2)
    out1 = [SYMT[eq][n] for n in OUTSIDE[eq]]
    out2 = [num_named(eq, n) for n in OUTSIDE[eq]]
    full = DIM1[eq, 'L0', 'P0']
    # each outside term raises the span by one, and together they reach the whole list
    steps1 = [span_rank(cls1 + out1[:k]) for k in range(len(out1) + 1)]
    steps2 = [fraction_rank(cls2 + out2[:k]) for k in range(len(out2) + 1)]
    ok1 &= steps1 == list(range(SPAN1[eq], full + 1)) and SPAN1[eq] + len(out1) == full
    ok2 &= steps2 == list(range(SPAN2[eq], full + 1)) and SPAN2[eq] == SPAN1[eq]
    # every term a choice adds lies outside the class's span
    for ch, ep in CASES:
        extra = [n for n in named(eq, ch, ep) if n in NEEDS]
        ok1 &= span_rank(cls1 + out1 + [SYMT[eq][n] for n in extra]) == DIM1[eq, ch, ep]
        ok2 &= fraction_rank(cls2 + out2 + [num_named(eq, n) for n in extra]) == DIM1[eq, ch, ep]
C.check(LIST, 'span', 'the class’s terms span fewer directions than the list in the balance and the momentum '
        'constraint; the stated outside terms, and each term a choice admits, complete them',
        ok1, detail='; '.join(f'{eq} {SPAN1[eq]} of {DIM1[eq, "L0", "P0"]}' for eq in EQUATIONS))
C.check(LIST, 'span values', 'the same spans on random rational tensors', ok2, route='second',
        detail='; '.join(f'{eq} {SPAN2[eq]} of {DIM2[eq, "L0", "P0"]}' for eq in EQUATIONS))


# ---- displays ----------------------------------------------------------------------------------------------------
def triple(f):
    return '(' + ', '.join(str(f(eq)) for eq in EQUATIONS) + ')'


# Each triple is (scalar constraint, balance, momentum constraint), the order the statements name them in.
C.display('display.completeness.dimensions', COUNT, triple(lambda eq: DIM1[eq, 'L0', 'P0']))
C.display('display.completeness.rate', COUNT,
          triple(lambda eq: DIM1[eq, 'L1', 'P0']) + r'\ \text{with } \nu,\quad '
          + triple(lambda eq: DIM1[eq, 'L2', 'P0']) + r'\ \text{with } \nu \text{ and } \dot\nu')
C.display('display.completeness.rate_terms', COUNT,
          r',\ '.join(TEX[n] for eq in EQUATIONS for n in named(eq, 'L2', 'P0') if n in NEEDS))
C.display('display.completeness.class_span', LIST, triple(lambda eq: SPAN1[eq]))
C.display('display.completeness.outside', LIST,
          r';\quad '.join(r',\ '.join(TEX[n] for n in OUTSIDE[eq]) for eq in EQUATIONS if OUTSIDE[eq]))
C.display('display.completeness.odd', EVEN, r',\quad '.join(TEX[n] for n in odd_names['balance']))

sys.exit(C.finish())
