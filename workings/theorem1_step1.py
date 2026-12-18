#!/usr/bin/env python3
"""Selection (theorem.selection) on flat slicings, and Independence (lemma.independence): the class's residuals
on flat spacetime.

Minkowski spacetime, ds² = −dt² + dx·dx, carries the slicing T = t − χ(x). With v = ∇χ its slices have
    γ_ij = δ_ij − v_i v_j,    b_i = −v_i,    N = (1 − v·v)^(−1/2),
and no coefficient depends on T, so ∂_T K = 0. The class is
    H = ½(R + α K² + β K:K),
    (∂_T − ℒ_b)K_ij = −D_iD_jN + N(R_ij + c1 K K_ij + c2 K_ik K^k_j + c3 γ_ij K² + c4 γ_ij K:K),
and a member's residuals on a slicing are H and Bal_ij = (right side) − (left side).

Its steps, each check filed under one:
  step.selection.flat.slicing    for every v, γ^−1 inverts γ and (N, b, γ) rebuild ds² = −(dT + v·dx)² + dx·dx
  step.selection.flat.point      at p, where χ and ∇χ vanish and Hess χ = h, with χ's quadratic and cubic
                                 parts symbolic: N = 1, b = 0, K = −h, R_ij = −(tr h)h + h², D_iD_jN = h²,
                                 (∂_T − ℒ_b)K = −2h²; second route the slice's embedding, K = −∂_i∂_jχ/W for
                                 every χ, and Gauss's equation for a flat ambient
  step.selection.flat.einstein   at a generic rational point x0, with exact γ^−1 and N, Einstein's member
                                 (1, −1, 1, −2, 0, 0) holds and a member off it fails; second route Gauss's
                                 equation at x0
  step.selection.flat.residuals  H = ½[(α − 1)(tr h)² + (β + 1) h:h] and
                                 Bal = (c1 − 1)(tr h)h + (c2 + 2)h² + c3(tr h)²δ + c4(h:h)δ at p, free of
                                 χ's cubic part
  step.independence.monomials    the coefficient equations' single solution; second route the ranks 2 and
                                 4 of the monomials over random symmetric matrices

Writes paper/displays/display.*.tex and workings/out/theorem1_step1.json; exits 1 on any failure.
"""
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import (N3, PAIRS, TRIPLES, Checks, add, christoffel, contract, extrinsic_curvature,  # noqa: E402
                 hessian_at, lie_K_at, momentum_at, raise_index, ricci_at, truncate, truncate_matrix,
                 vanishes)

SLICING = 'step.selection.flat.slicing'
POINT = 'step.selection.flat.point'
EINSTEIN_STEP = 'step.selection.flat.einstein'
RESIDUALS = 'step.selection.flat.residuals'
MONOMIALS = 'step.independence.monomials'

C = Checks('theorem1_step1', HERE.parent)
X = sp.symbols('x1:4', real=True)
P0 = {x: 0 for x in X}
alpha, beta, c1, c2, c3, c4 = COEFFS = sp.symbols('alpha beta c1 c2 c3 c4')
EINSTEIN = dict(zip(COEFFS, (1, -1, 1, -2, 0, 0)))
rng = random.Random(20261209)


# ---- the class's residuals at one point, and their stated forms ----------------------------
def residuals(g0, gi0, N0, K0, R0, DDN0, LHS0):
    trK = contract(gi0, K0)
    KdK = contract(gi0 * K0 * gi0, K0)                 # K:K = K^ij K_ij
    KK = K0 * gi0 * K0                                 # K_ik K^k_j
    H = (contract(gi0, R0) + alpha * trK**2 + beta * KdK) / 2
    rhs = -DDN0 + N0 * (R0 + c1 * trK * K0 + c2 * KK + c3 * trK**2 * g0 + c4 * KdK * g0)
    return H, rhs - LHS0


# Each display is printed from the function its check uses, unevaluated so that it keeps this shape.
def H_form(trh, hh):
    return sp.Rational(1, 2) * add((alpha - 1) * trh**2, (beta + 1) * hh)


def Bal_form(trh, hh, h, h2, delta):
    return add((c1 - 1) * trh * h, (c2 + 2) * h2, c3 * trh**2 * delta, c4 * hh * delta)


def slicing(chi, exact):
    """ADM data of the slicing T = t − χ(x): γ, γ^−1, N, b (lowered), b (raised)."""
    v = sp.Matrix([sp.diff(chi, x) for x in X])
    s = sp.expand((v.T * v)[0])
    b = [-e for e in v]
    if exact:
        g = sp.eye(3) - v * v.T
        gi = sp.eye(3) + v * v.T / (1 - s)
        N = 1 / sp.sqrt(1 - s)
        return g, gi, N, b, raise_index(gi, b), s
    # series about p, exact through degree 3: more than the two derivatives taken there
    g = truncate_matrix(sp.eye(3) - v * v.T, X, 3)
    gi = truncate_matrix(sp.eye(3) + v * v.T, X, 3)
    N = truncate(1 + s / 2, X, 3)
    return g, gi, N, b, [truncate(e, X, 3) for e in raise_index(gi, b)], s


def at_point(g, gi, N, b, bu, pt):
    Gam = christoffel(g, gi, X)
    K = extrinsic_curvature(Gam, N, b, X)
    return dict(Gam=Gam, K=K, g0=g.subs(pt), gi0=gi.subs(pt), N0=N.subs(pt), b0=[e.subs(pt) for e in b],
                K0=K.subs(pt), R0=ricci_at(Gam, X, pt), DDN0=hessian_at(N, Gam, X, pt),
                LHS0=-lie_K_at(K, bu, X, pt))             # ∂_T K = 0


def mul3(a, b):
    """The product's terms through degree 3, which need only the factors' terms through degree 3."""
    return truncate(truncate(a, X, 3) * truncate(b, X, 3), X, 3)


# ---- the slice at p, h and t symbolic --------------------------------------------------------
hs = sp.symbols('h11 h12 h13 h22 h23 h33')
h = sp.Matrix(3, 3, lambda i, j: hs[PAIRS.index((min(i, j), max(i, j)))])
tsym = {t: sp.Symbol('t%d%d%d' % tuple(a + 1 for a in t)) for t in TRIPLES}
chi = (sp.Rational(1, 2) * sp.Add(*[h[i, j] * X[i] * X[j] for i in N3 for j in N3])
       + sp.Rational(1, 6) * sp.Add(*[tsym[tuple(sorted((i, j, k)))] * X[i] * X[j] * X[k]
                                      for i in N3 for j in N3 for k in N3]))
g, gi, N, b, bu, s = slicing(chi, exact=False)
C.check(POINT, 'series', 'the series for γ^−1 and N are exact through degree 3, past the two derivatives taken at p',
        vanishes(sp.Matrix(3, 3, lambda i, j: sp.Add(*[mul3(g[i, k], gi[k, j]) for k in N3])) - sp.eye(3))
        and mul3(mul3(N, N), 1 - s) == 1)
A = at_point(g, gi, N, b, bu, P0)
trh, hh, h2 = h.trace(), (h * h).trace(), h * h
C.check(POINT, 'frame', 'N = 1, b = 0 and γ = δ at p',
        A['N0'] == 1 and all(e == 0 for e in A['b0']) and A['g0'] == sp.eye(3))
C.check(POINT, 'strain', 'K = −h at p', vanishes(A['K0'] + h))
C.check(POINT, 'ricci', 'R_ij = −(tr h) h + h² at p', vanishes(A['R0'] - (-trh * h + h2)))
C.check(POINT, 'lapse', 'D_iD_jN = h² at p', vanishes(A['DDN0'] - h2))
C.check(POINT, 'balance_left', '(∂_T − ℒ_b)K = −2h² at p', vanishes(A['LHS0'] + 2 * h2))
Hres, Bal = residuals(A['g0'], A['gi0'], A['N0'], A['K0'], A['R0'], A['DDN0'], A['LHS0'])
Hres, Bal = sp.expand(Hres), Bal.applyfunc(sp.expand)
C.check(RESIDUALS, 'scalar', 'the scalar constraint misses by ½[(α − 1)(tr h)² + (β + 1) h:h]',
        vanishes(Hres - H_form(trh, hh)))
C.check(RESIDUALS, 'balance', 'the balance misses by (c1 − 1)(tr h)h + (c2 + 2)h² + c3(tr h)²δ + c4(h:h)δ',
        vanishes(Bal - Bal_form(trh, hh, h, h2, sp.eye(3))))
free = set().union(Hres.free_symbols, *[e.free_symbols for e in Bal])
C.check(RESIDUALS, 'cubic', 'the cubic part of χ enters neither residual', not (free & set(tsym.values())))
trK0 = contract(A['gi0'], A['K0'])
C.check(POINT, 'gauss', 'Gauss for a flat ambient, R_ij = −K K_ij + K_ik K^k_j, holds at p',
        vanishes(A['R0'] - (-trK0 * A['K0'] + A['K0'] * A['gi0'] * A['K0'])), route='second')


# ---- the slicing for every v, and the machinery at a generic point with exact data ------------------
def rq():
    return sp.Rational(rng.randint(-7, 7), rng.randint(3, 9))


hn = sp.zeros(3)
for (i, j) in PAIRS:
    hn[i, j] = hn[j, i] = rq()
tn = {t: rq() for t in TRIPLES}
chi_n = (sp.Rational(1, 2) * sp.Add(*[hn[i, j] * X[i] * X[j] for i in N3 for j in N3])
         + sp.Rational(1, 6) * sp.Add(*[tn[tuple(sorted((i, j, k)))] * X[i] * X[j] * X[k]
                                        for i in N3 for j in N3 for k in N3]))
g, gi, N, b, bu, s = slicing(chi_n, exact=True)
while True:
    x0 = [sp.Rational(rng.randint(-5, 5), rng.randint(4, 9)) for _ in N3]
    pt = dict(zip(X, x0))
    if sp.Rational(1, 20) < s.subs(pt) < sp.Rational(3, 5) and 0 not in x0:
        break
vs = sp.Matrix(sp.symbols('v1:4', real=True))
sv = (vs.T * vs)[0]
gv, giv, bv, Nv = sp.eye(3) - vs * vs.T, sp.eye(3) + vs * vs.T / (1 - sv), -vs, 1 / sp.sqrt(1 - sv)
bvu = giv * bv
g4 = sp.zeros(4)                                       # the 4-metric rebuilt from (N, b, γ), coordinates (T, x)
g4[0, 0] = -Nv**2 + (bv.T * bvu)[0]
for i in N3:
    g4[0, i + 1] = g4[i + 1, 0] = bv[i]
    for j in N3:
        g4[i + 1, j + 1] = gv[i, j]
mink = sp.diag(-1, 1, 1, 1)                            # −(dT + v·dx)² + dx·dx, from t = T + χ(x)
for i in N3:
    mink[0, i + 1] = mink[i + 1, 0] = -vs[i]
    for j in N3:
        mink[i + 1, j + 1] -= vs[i] * vs[j]
C.check(SLICING, 'rebuild',
        'for every v, γ^−1 = δ + v v^T/(1 − v·v) inverts γ and (N, b, γ) rebuild ds² = −(dT + v·dx)² + dx·dx',
        vanishes(gv * giv - sp.eye(3), 'rational') and vanishes(g4 - mink, 'rational'))
B = at_point(g, gi, N, b, bu, pt)
H_E, Bal_E = residuals(B['g0'], B['gi0'], B['N0'], B['K0'], B['R0'], B['DDN0'], B['LHS0'])
C.check(EINSTEIN_STEP, 'scalar', 'Einstein’s member gives H = 0 at a generic point x0',
        vanishes(H_E.subs(EINSTEIN), 'rational'), detail=f'x0 = {tuple(x0)}, v·v = {s.subs(pt)}')
C.check(EINSTEIN_STEP, 'balance', 'Einstein’s member satisfies the balance at x0',
        vanishes(Bal_E.subs(EINSTEIN), 'rational'))
C.check(EINSTEIN_STEP, 'momentum', 'the momentum constraint V = D^jK_ij − D_iK vanishes at x0',
        vanishes(momentum_at(B['K'], gi, B['Gam'], X, pt), 'rational'))
OFF = {**EINSTEIN, c3: 1}
C.check(EINSTEIN_STEP, 'off_member', 'a member off Einstein’s (c3 = 1) fails the balance at x0',
        not vanishes(Bal_E.subs(OFF), 'rational'))

# ---- the embedding route ---------------------------------------------------------------------------------
Kemb = -sp.hessian(chi_n, X) / sp.sqrt(1 - s)
C.check(POINT, 'embedding', 'the embedding’s K = −∂_i∂_jχ / W equals the ADM K at x0',
        vanishes(B['K0'] - Kemb.subs(pt), 'rational'), route='second')
trKx = contract(B['gi0'], B['K0'])
C.check(EINSTEIN_STEP, 'gauss', 'Gauss for a flat ambient holds at x0, which gives Einstein’s H = 0 there',
        vanishes(B['R0'] - (-trKx * B['K0'] + B['K0'] * B['gi0'] * B['K0']), 'rational'), route='second')
F = sp.Function('chi')(*X)
gF, giF, NF, bF, buF, sF = slicing(F, exact=True)
KF = extrinsic_curvature(christoffel(gF, giF, X), NF, bF, X)
KembF = -sp.Matrix(3, 3, lambda i, j: sp.diff(F, X[i], X[j])) / sp.sqrt(1 - sF)
p = sp.symbols('p1:4', real=True)
q = {(i, j): sp.Symbol(f'q{i+1}{j+1}', real=True) for (i, j) in PAIRS}
second = {sp.diff(F, X[i], X[j]): q[(min(i, j), max(i, j))] for i in N3 for j in N3}
first = {sp.diff(F, X[i]): p[i] for i in N3}
C.check(POINT, 'embedding_any', 'K = −∂_i∂_jχ / W for every function χ',
        vanishes((KF - KembF).applyfunc(lambda e: e.subs(second).subs(first)), 'rational'), route='second')

# ---- Independence (lemma.independence) ---------------------------------------------------------------------
eqs = [c for e in [Hres, *Bal] for c in sp.Poly(e, *hs).coeffs()]
sol = sp.solve(eqs, COEFFS, dict=True)
C.check(MONOMIALS, 'solve', 'the coefficient equations of both residuals have the single solution (1, −1, 1, −2, 0, 0)',
        len(sol) == 1 and sol[0] == EINSTEIN, detail=f'{len(eqs)} coefficient equations')


def rand_sym():
    M = sp.zeros(3)
    for (i, j) in PAIRS:
        M[i, j] = M[j, i] = sp.Rational(rng.randint(-9, 9), rng.randint(1, 7))
    return M


samples = [rand_sym() for _ in range(3)]
scal = sp.Matrix([[S.trace()**2 for S in samples], [(S * S).trace() for S in samples]])
structures = [lambda S: S.trace() * S, lambda S: S * S, lambda S: S.trace()**2 * sp.eye(3),
              lambda S: (S * S).trace() * sp.eye(3)]
tens = sp.Matrix([sum(([f(S)[i, j] for (i, j) in PAIRS] for S in samples), []) for f in structures])
rank_scal, rank_tens = scal.rank(), tens.rank()
C.check(MONOMIALS, 'rank_scalar', '(tr h)², h:h have rank 2 over random symmetric h', rank_scal == 2,
        route='second', values={'rank.monomials_scalar': rank_scal})
C.check(MONOMIALS, 'rank_tensor', '(tr h)h, h², (tr h)²δ, (h:h)δ have rank 4 over random symmetric h',
        rank_tens == 4, route='second', values={'rank.monomials_tensor': rank_tens})

# ---- displays, each under its key and filed under the step that verifies it --------------------------------
TRH, HH, HIJ, H2IJ, DIJ = sp.symbols('TRH HH HIJ H2IJ DIJ')
NAMES = {TRH: r'(\operatorname{tr}h)', HH: r'h{:}h', HIJ: r'h_{ij}', H2IJ: r'(h^{2})_{ij}', DIJ: r'\delta_{ij}'}


def tex(form, *args):
    with sp.evaluate(False):
        e = form(*args)
    return sp.latex(e, symbol_names=NAMES, order='none')


C.display('display.selection.flat_residual_scalar', RESIDUALS, tex(H_form, TRH, HH))
C.display('display.selection.flat_residual_balance', RESIDUALS, tex(Bal_form, TRH, HH, HIJ, H2IJ, DIJ))
C.display('display.independence.coefficients', MONOMIALS, sp.latex(sp.Tuple(*[sol[0][c] for c in COEFFS])),
          lhs=r'(\alpha, \beta, c_1, c_2, c_3, c_4)')

sys.exit(C.finish())
