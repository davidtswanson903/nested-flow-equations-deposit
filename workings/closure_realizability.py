#!/usr/bin/env python3
"""The closed stress against a flow beneath: τ_c is no covariance of one, and in one dimension no positive filter of
one gives its force (the §4 remark, proposition.flow_beneath, open.filter_closure).

With u = (λ/2)∇ln n the osmotic velocity, τ_c = (λ²/4)(∇n∇n/n − I∇²n) = n u u − (λ²/4)I∇²n. A positive filter makes
an unresolved stress a covariance, positive semidefinite (Vreman, Geurts and Kuerten 1994, cited, not shown here).

Its four steps, each check filed under it:
  step.flow_beneath.realizability   at a minimum of the density, where n > 0 and ∇n = 0, τ_c = −(λ²/4)∇²n I, negative
                                    definite where ∇²n > 0; on n₀(1 + εΣcos kxᵢ) at its minimum, −(3/4)λ²εk²n₀ I.
                                    Second route: the same density's τ_c by numerical differentiation, its eigenvalues
  step.flow_beneath.osmotic_split   τ_c's first term n u u is n times the covariance of the two ends' drifts v ± u at
                                    equal weights; its isotropic part's force is the diffusion of the osmotic current,
                                    −∇·(−(λ²/4)I∇²n) = (λ/2)∇²(n u). Second route: an explicit density, exactly at
                                    rational points
  step.filter_closure.one_dimension in one dimension a divergence-free stress is constant, zero where the density and
                                    the stress vanish far out; a flow beneath slower than c has stress between 0 and
                                    c²n; two packets in phase, ψ = e^(−(x−a)²) + e^(−(x+a)²), give at their midpoint
                                    n'(0) = 0 and τ_c(0) = −4λ²(2a² − 1)e^(−2a²), negative for 2a² > 1, where n(0) is a
                                    positive minimum; τ_c/n → λ² in the tails. A node is apart: n = x²e^(−x²) gives
                                    τ_c(0) = λ²/2. Second route: the same values by numerical differentiation
  step.filter_closure.convex_test   the test ∫τ:∇∇|x − x₀|: in one dimension ∇∇|x| = 2δ, so the test is 2τ(x₀) and
                                    finds the midpoint's sign; in three, ∇∇|x| = (I − r̂r̂)/r, positive semidefinite,
                                    the test sees τ only through ∇·τ, and τ_c's value is its first term's, at least 0,
                                    plus 2πλ²n(x₀): no obstruction. Second route: the test by quadrature on two
                                    anisotropic packets in three dimensions, and a divergence-free stress's test zero

Writes workings/out/closure_realizability.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

REAL = 'step.flow_beneath.realizability'
SPLIT = 'step.flow_beneath.osmotic_split'
ONE = 'step.filter_closure.one_dimension'
CONVEX = 'step.filter_closure.convex_test'

C_ = Checks('closure_realizability', HERE.parent)
lam, eps, k, n0, c = sp.symbols('lambda epsilon k n_0 c', positive=True)
X = sp.symbols('x y z', real=True)


def tau_c(n, xs):
    grad = sp.Matrix([sp.diff(n, q) for q in xs])
    lap = sum(sp.diff(n, q, 2) for q in xs)
    return (lam**2 / 4) * (grad * grad.T / n - sp.eye(len(xs)) * lap)


# ---- realizability ------------------------------------------------------------------------------------------------
H = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'h{min(i, j)}{max(i, j)}', real=True))
n_min = n0 + sp.Rational(1, 2) * (sp.Matrix(X).T * H * sp.Matrix(X))[0] + sum(sp.Symbol(f'g{i}') * X[i]**3 for i in range(3))
at0 = {q: 0 for q in X}
tau_min = tau_c(n_min, X).subs(at0)
C_.check(REAL, 'minimum', 'where n > 0 has a minimum (∇n = 0, Hessian H), τ_c = −(λ²/4)(tr H) I: its first term vanishes, '
         'so τ_c is negative definite wherever ∇²n = tr H > 0',
         sp.simplify(tau_min + (lam**2 / 4) * H.trace() * sp.eye(3)) == sp.zeros(3, 3))
n_cos = n0 * (1 + eps * sum(sp.cos(k * q) for q in X))
at_min = {q: sp.pi / k for q in X}
grad_cos = [sp.simplify(sp.diff(n_cos, q).subs(at_min)) for q in X]
tau_cos = sp.simplify(tau_c(n_cos, X).subs(at_min))
C_.check(REAL, 'cosine', 'on n₀(1 + εΣcos kxᵢ) at its minimum xᵢ = π/k: n = n₀(1 − 3ε), ∇n = 0, and '
         'τ_c = −(3/4)λ²εk²n₀ I',
         sp.simplify(n_cos.subs(at_min) - n0 * (1 - 3 * eps)) == 0 and grad_cos == [0, 0, 0]
         and sp.simplify(tau_cos + sp.Rational(3, 4) * lam**2 * eps * k**2 * n0 * sp.eye(3)) == sp.zeros(3, 3))

mp.mp.dps = 30
vals = {'n0': mp.mpf(2), 'eps': mp.mpf('0.2'), 'k': mp.mpf('1.3'), 'lam': mp.mpf('0.7')}


def n_num(x, y, z):
    return vals['n0'] * (1 + vals['eps'] * (mp.cos(vals['k'] * x) + mp.cos(vals['k'] * y) + mp.cos(vals['k'] * z)))


p0 = [mp.pi / vals['k']] * 3
grad_num = [mp.diff(n_num, p0, tuple(1 if j == i else 0 for j in range(3))) for i in range(3)]
hess = mp.matrix(3, 3)
for i in range(3):
    for j in range(3):
        order = [0, 0, 0]
        order[i] += 1
        order[j] += 1
        hess[i, j] = mp.diff(n_num, p0, tuple(order))
lap_num = hess[0, 0] + hess[1, 1] + hess[2, 2]
nv = n_num(*p0)
T = mp.matrix(3, 3)
for i in range(3):
    for j in range(3):
        T[i, j] = vals['lam']**2 / 4 * (grad_num[i] * grad_num[j] / nv - (lap_num if i == j else 0))
eig = sorted(float(e) for e in mp.eig(T)[0])
expect = float(-mp.mpf(3) / 4 * vals['lam']**2 * vals['eps'] * vals['k']**2 * vals['n0'])
C_.check(REAL, 'cosine_numeric', 'the same density at n₀ = 2, ε = 0.2, k = 1.3, λ = 0.7, differentiated numerically at '
         'its minimum: τ_c’s three eigenvalues each −(3/4)λ²εk²n₀ within 10⁻¹⁵, negative',
         all(abs(e - expect) < 1e-15 for e in eig) and max(eig) < 0, route='second',
         detail=f'eigenvalues {eig[0]:.12f} (three), −(3/4)λ²εk²n₀ = {expect:.12f}')

# ---- the osmotic split --------------------------------------------------------------------------------------------
nf = sp.Function('n', positive=True)(*X)
u = sp.Matrix([(lam / 2) * sp.diff(sp.log(nf), q) for q in X])
lapn = sum(sp.diff(nf, q, 2) for q in X)
tc = tau_c(nf, X)
C_.check(SPLIT, 'first_term', 'τ_c = n u u − (λ²/4)I∇²n with u = (λ/2)∇ln n, for every positive n(x, y, z)',
         sp.simplify(tc - (nf * u * u.T - (lam**2 / 4) * lapn * sp.eye(3))) == sp.zeros(3, 3))
v = sp.Matrix(sp.symbols('v1:4', real=True))
mean = (v + u) / 2 + (v - u) / 2
cov = ((v + u - mean) * (v + u - mean).T + (v - u - mean) * (v - u - mean).T) / 2
C_.check(SPLIT, 'drifts', 'the two ends’ drifts v + u and v − u at equal weights have mean v and covariance u u, so '
         'n u u is τ_c’s first term', sp.simplify(cov - u * u.T) == sp.zeros(3, 3) and sp.simplify(mean - v) == sp.zeros(3, 1))
force_iso = -sp.Matrix([sp.diff(-(lam**2 / 4) * lapn, q) for q in X])          # −∇·(p I), p = −(λ²/4)∇²n
nu = nf * u
diffusion = (lam / 2) * sp.Matrix([sum(sp.diff(nu[i], q, 2) for q in X) for i in range(3)])
C_.check(SPLIT, 'isotropic', 'the isotropic part’s force, −∇·(−(λ²/4)I∇²n), is (λ/2)∇²(n u), the diffusion at λ/2 of '
         'the osmotic current n u = (λ/2)∇n', sp.simplify(force_iso - diffusion) == sp.zeros(3, 1))
C_.check(SPLIT, 'divergence', '∇·τ_c = n∇Q with Q = −(λ²/2)∇²√n/√n, for every positive n',
         sp.simplify(sp.Matrix([sum(sp.diff(tc[i, j], X[j]) for j in range(3)) for i in range(3)])
                     - nf * sp.Matrix([sp.diff(-(lam**2 / 2) * sum(sp.diff(sp.sqrt(nf), q, 2) for q in X) / sp.sqrt(nf), q)
                                       for q in X])) == sp.zeros(3, 1))
# second route: one explicit density, the identities at rational points, exactly
n_ex = sp.exp(-(X[0]**2 + 2 * X[1]**2 + 3 * X[2]**2) / 4) * (2 + sp.sin(X[0] + X[1] * X[2]))
lam_ex = sp.Rational(3, 5)
ok = True
for pt in ((sp.Rational(1, 3), sp.Rational(-1, 2), sp.Rational(1, 4)), (sp.Rational(-2, 3), sp.Rational(1, 5), sp.Rational(3, 7))):
    at = dict(zip(X, pt))
    g = [sp.diff(n_ex, q) for q in X]
    ln_ = sum(sp.diff(n_ex, q, 2) for q in X)
    uu = [lam_ex / 2 * gi / n_ex for gi in g]
    for i in range(3):
        for j in range(3):
            lhs = lam_ex**2 / 4 * (g[i] * g[j] / n_ex - (ln_ if i == j else 0))
            rhs = n_ex * uu[i] * uu[j] - (lam_ex**2 / 4 * ln_ if i == j else 0)
            ok &= abs(sp.N((lhs - rhs).subs(at), 40)) < 1e-35
        f_iso = sp.diff(lam_ex**2 / 4 * ln_, X[i])
        dif = lam_ex / 2 * sum(sp.diff(n_ex * uu[i], q, 2) for q in X)
        ok &= abs(sp.N((f_iso - dif).subs(at), 40)) < 1e-35
C_.check(SPLIT, 'explicit', 'on n = e^(−(x² + 2y² + 3z²)/4)(2 + sin(x + yz)) at λ = 3/5, at two rational points: the split '
         'of τ_c and the isotropic part’s force agree within 10⁻³⁵', ok, route='second')

# ---- one dimension ------------------------------------------------------------------------------------------------
x = X[0]
sigma = sp.Function('sigma')
sol = sp.dsolve(sp.Eq(sp.diff(sigma(x), x), 0), sigma(x))
C_.check(ONE, 'constant', 'in one dimension a divergence-free stress, dσ/dx = 0, is a constant',
         sp.simplify(sp.diff(sol.rhs, x)) == 0 and sol.rhs.free_symbols - {x} != set())
pw = sp.symbols('p1:4', nonnegative=True)
ws = sp.symbols('w1:4', real=True)
vbar = sum(pi * wi for pi, wi in zip(pw, ws))
var = sum(pi * (wi - vbar)**2 for pi, wi in zip(pw, ws))
unit = {pw[2]: 1 - pw[0] - pw[1]}
C_.check(ONE, 'below_c', 'a flow beneath whose speeds wᵢ lie within ±c, at weights pᵢ ≥ 0 summing to 1, has stress per '
         'unit density Σpᵢ(wᵢ − v)², at least 0, and c² minus it is Σpᵢ(c − wᵢ)(c + wᵢ) + v², at least 0: its stress '
         'lies between 0 and c²n, so it vanishes where n does',
         sp.expand((c**2 - var - (sum(pi * (c - wi) * (c + wi) for pi, wi in zip(pw, ws)) + vbar**2)).subs(unit)) == 0)
a = sp.Symbol('a', positive=True)
psi = sp.exp(-(x - a)**2) + sp.exp(-(x + a)**2)
n1 = psi**2
tau1 = (lam**2 / 4) * (sp.diff(n1, x)**2 / n1 - sp.diff(n1, x, 2))
Q1 = -(lam**2 / 2) * sp.diff(psi, x, 2) / psi
C_.check(ONE, 'closure', 'in one dimension dτ_c/dx = n dQ/dx, Q = −(λ²/2)ψ’’/ψ with √n = ψ',
         sp.simplify(sp.diff(tau1, x) - n1 * sp.diff(Q1, x)) == 0)
t0 = sp.simplify(tau1.subs(x, 0))
d1 = sp.simplify(sp.diff(n1, x).subs(x, 0))
d2 = sp.simplify(sp.diff(n1, x, 2).subs(x, 0))
C_.check(ONE, 'midpoint', 'two packets in phase, ψ = e^(−(x−a)²) + e^(−(x+a)²): at x = 0, n’ = 0, '
         'n’’ = 16(2a² − 1)e^(−2a²) and τ_c = −4λ²(2a² − 1)e^(−2a²), negative wherever 2a² > 1, where n(0) is a '
         'positive minimum',
         d1 == 0 and sp.simplify(d2 - 16 * (2 * a**2 - 1) * sp.exp(-2 * a**2)) == 0
         and sp.simplify(t0 + 4 * lam**2 * (2 * a**2 - 1) * sp.exp(-2 * a**2)) == 0)
tail = sp.limit(sp.simplify(tau1 / n1), x, sp.oo)
C_.check(ONE, 'tails', 'τ_c/n → λ² as |x| → ∞, so τ_c vanishes with n far out and the constant is zero',
         sp.simplify(tail - lam**2) == 0 and sp.limit(n1, x, sp.oo) == 0)
n_node = x**2 * sp.exp(-x**2)
tau_node = sp.limit((lam**2 / 4) * (sp.diff(n_node, x)**2 / n_node - sp.diff(n_node, x, 2)), x, 0)
C_.check(ONE, 'node', 'at a node τ_c need not vanish: n = x²e^(−x²) gives τ_c → λ²/2 at x = 0, where n = 0',
         sp.simplify(tau_node - lam**2 / 2) == 0)
# second route: numerical differentiation at a = 1, λ = 1
mp.mp.dps = 30


def n_pk(xx, aa=mp.mpf(1)):
    return (mp.e**(-(xx - aa)**2) + mp.e**(-(xx + aa)**2))**2


def tau_pk(xx):
    return (mp.diff(n_pk, xx)**2 / n_pk(xx) - mp.diff(n_pk, xx, 2)) / 4


t_mid = tau_pk(mp.mpf(0))
ratios = [tau_pk(mp.mpf(v)) / n_pk(mp.mpf(v)) for v in (4, 6, 8)]
node = (lambda xx: (mp.diff(lambda s: s**2 * mp.e**(-s**2), xx)**2 / (xx**2 * mp.e**(-xx**2))
                    - mp.diff(lambda s: s**2 * mp.e**(-s**2), xx, 2)) / 4)(mp.mpf('1e-8'))
C_.check(ONE, 'numeric', 'at a = 1 and λ = 1, numerically: τ_c(0) = −4e⁻² = −0.5413411329…, n’’(0) > 0, τ_c/n at '
         'x = 4, 6 and 8 within 10⁻⁵ of 1, and the node’s τ_c near x = 0 within 10⁻⁶ of 1/2',
         abs(t_mid + 4 * mp.e**-2) < 1e-20 and mp.diff(n_pk, 0, 2) > 0
         and all(abs(r - 1) < 1e-5 for r in ratios) and abs(node - mp.mpf(1) / 2) < 1e-6, route='second',
         detail=f'τ_c(0) = {mp.nstr(t_mid, 10)}; τ_c/n at 4, 6, 8: {", ".join(mp.nstr(r, 8) for r in ratios)}')

# ---- the convex test ----------------------------------------------------------------------------------------------
f = sp.Function('f')
test_1d = sp.integrate(sp.diff(sp.Abs(x), x, 2).rewrite(sp.DiracDelta) * sp.exp(-x**2), (x, -sp.oo, sp.oo))
C_.check(CONVEX, 'one_dimension', 'in one dimension d²|x − x₀|/dx² = 2δ(x − x₀), so the test of τ is 2τ(x₀), '
         'negative at the two packets’ midpoint',
         sp.simplify(test_1d - 2) == 0)
r = sp.sqrt(sum(q**2 for q in X))
hess3 = sp.Matrix(3, 3, lambda i, j: sp.diff(r, X[i], X[j]))
rhat = sp.Matrix(X) / r
C_.check(CONVEX, 'hessian', 'in three dimensions ∇∇|x| = (I − r̂r̂)/r, whose eigenvalues are 0, 1/r and 1/r, and '
         'I:(I − r̂r̂) = 2',
         sp.simplify(hess3 - (sp.eye(3) - rhat * rhat.T) / r) == sp.zeros(3, 3)
         and sp.simplify((sp.eye(3) - rhat * rhat.T).trace() - 2) == 0)
al, be, ga, de = sp.symbols('alpha beta gamma delta', real=True)
e_u = sp.Matrix([sp.sin(al) * sp.cos(be), sp.sin(al) * sp.sin(be), sp.cos(al)])
r_u = sp.Matrix([sp.sin(ga) * sp.cos(de), sp.sin(ga) * sp.sin(de), sp.cos(ga)])
proj = sp.eye(3) - r_u * r_u.T
C_.check(CONVEX, 'positive', 'for unit e and r̂, (I − r̂r̂):(ee) = 1 − (e·r̂)², between 0 and 1: so a positive semidefinite '
         'τ = Σ wᵢeᵢeᵢ, wᵢ ≥ 0, has τ:(I − r̂r̂)/r ≥ 0 at every point, and its test is at least zero',
         sp.simplify(sum(proj[i, j] * e_u[i] * e_u[j] for i in range(3) for j in range(3)) - (1 - e_u.dot(r_u)**2)) == 0
         and sp.simplify(e_u.dot(e_u) - 1) == 0 and sp.simplify(r_u.dot(r_u) - 1) == 0)
rr = sp.Symbol('r', positive=True)
gauss = sp.exp(-rr**2)
lap_gauss = sp.diff(rr**2 * sp.diff(gauss, rr), rr) / rr**2
green = sp.integrate(4 * sp.pi * rr**2 * lap_gauss / rr, (rr, 0, sp.oo))
C_.check(CONVEX, 'green', '∫∇²n/|x − x₀| d³x = −4πn(x₀): on n = e^(−|x − x₀|²) the integral is −4π, so τ_c’s '
         'isotropic part tests to −(λ²/2)(−4πn(x₀)) = 2πλ²n(x₀)',
         sp.simplify(green + 4 * sp.pi) == 0)
C_.check(CONVEX, 'value', 'τ_c:(I − r̂r̂)/r = (λ²/4)[(|∇n|² − (r̂·∇n)²)/n − 2∇²n]/r, the first term at least 0, so '
         'τ_c’s test is at least 2πλ²n(x₀) > 0',
         sp.simplify(sum((tc[i, j] * ((sp.eye(3) - rhat * rhat.T) / r)[i, j]) for i in range(3) for j in range(3))
                     - (lam**2 / 4) * ((sum(sp.diff(nf, q)**2 for q in X)
                                        - (sum(X[i] * sp.diff(nf, X[i]) for i in range(3)) / r)**2) / nf
                                       - 2 * lapn) / r) == 0)
ff = sp.Function('f')(*X)
sig = sp.Matrix(3, 3, lambda i, j: (sum(sp.diff(ff, q, 2) for q in X) if i == j else 0) - sp.diff(ff, X[i], X[j]))
phi = sp.Function('phi')(*X)
gen = sp.Matrix(3, 3, lambda i, j: sp.Function(f's{min(i, j)}{max(i, j)}')(*X))
by_parts = (sum(gen[i, j] * sp.diff(phi, X[i], X[j]) for i in range(3) for j in range(3))
            - sum(sp.diff(gen[i, j] * sp.diff(phi, X[j]), X[i]) for i in range(3) for j in range(3))
            + sum(sp.diff(gen[i, j], X[i]) * sp.diff(phi, X[j]) for i in range(3) for j in range(3)))
C_.check(CONVEX, 'through_divergence', 'σ:∇∇φ = ∇·(σ∇φ) − (∇·σ)·∇φ for every symmetric σ and every φ, so a divergence-free '
         'σ that decays fast tests to zero, the small sphere round x₀ adding nothing as its area r² → 0 while σ∇φ stays '
         'bounded: the test sees τ only through ∇·τ. σ = I∇²f − ∇∇f is one such stress for every f',
         sp.simplify(by_parts) == 0 and sig == sig.T
         and sp.simplify(sp.Matrix([sum(sp.diff(sig[i, j], X[j]) for j in range(3)) for i in range(3)])) == sp.zeros(3, 1))

# second route: quadrature on two anisotropic packets in three dimensions, λ = 1


def packets(P):
    """n = A², A two anisotropic Gaussians; returns n, ∇n, ∇²n at points P (3, ...)."""
    out_A, out_gA, out_lA = 0, [0, 0, 0], 0
    for amp, cen, s in ((1.0, (0.9, 0.1, 0.0), (0.6, 0.8, 0.7)), (0.7, (-0.9, -0.1, 0.05), (0.7, 0.6, 0.9))):
        d = [P[i] - cen[i] for i in range(3)]
        g = amp * np.exp(-sum(d[i]**2 / (2 * s[i]**2) for i in range(3)))
        out_A = out_A + g
        for i in range(3):
            out_gA[i] = out_gA[i] - d[i] / s[i]**2 * g
        out_lA = out_lA + sum(d[i]**2 / s[i]**4 - 1 / s[i]**2 for i in range(3)) * g
    n = out_A**2
    gn = [2 * out_A * out_gA[i] for i in range(3)]
    ln = 2 * sum(out_gA[i]**2 for i in range(3)) + 2 * out_A * out_lA
    return n, gn, ln


def spherical(x0, R=9.0, nr=200, nmu=64, nph=96):
    tr, wr = np.polynomial.legendre.leggauss(nr)
    r_ = R * (tr + 1) / 2
    wr = wr * R / 2
    mu, wmu = np.polynomial.legendre.leggauss(nmu)
    ph = 2 * np.pi * np.arange(nph) / nph
    R_, MU, PH = np.meshgrid(r_, mu, ph, indexing='ij')
    W = (wr[:, None, None] * wmu[None, :, None] * (2 * np.pi / nph)) * R_**2
    s_ = np.sqrt(1 - MU**2)
    U = [s_ * np.cos(PH), s_ * np.sin(PH), MU]
    P = [x0[i] + R_ * U[i] for i in range(3)]
    return R_, U, P, W


ok_lap, ok_pos, ok_sig, details = True, True, True, []
for x0 in ((0.0, 0.0, 0.0), (0.4, -0.3, 0.2)):
    R_, U, P, W = spherical(x0)
    n, gn, ln = packets(P)
    radial = sum(U[i] * gn[i] for i in range(3))
    perp = np.sum(W * (sum(g**2 for g in gn) - radial**2) / n / R_) / 4
    lap = -np.sum(W * ln / R_) / 2
    n_x0 = packets([np.array(v) for v in x0])[0]
    ok_lap &= abs(lap - 2 * np.pi * n_x0) < 1e-8
    ok_pos &= perp >= 0
    # σ = I∇²f − ∇∇f for f a Gaussian off x₀: its test, by the same quadrature
    cen, s2 = np.array((0.3, -0.2, 0.5)), 0.5
    d = [P[i] - cen[i] for i in range(3)]
    fv = np.exp(-sum(q**2 for q in d) / (2 * s2))
    H_f = [[(d[i] * d[j] / s2**2 - (1 / s2 if i == j else 0)) * fv for j in range(3)] for i in range(3)]
    lap_f = sum(H_f[i][i] for i in range(3))
    test_sig = np.sum(W * sum(((lap_f if i == j else 0) - H_f[i][j]) * ((1 if i == j else 0) - U[i] * U[j])
                              for i in range(3) for j in range(3)) / R_)
    scale = np.sum(W * np.abs(lap_f) / R_)
    ok_sig &= abs(test_sig) < 1e-8 * scale
    details.append(f'x₀ = {x0}: test {perp + lap:.6f}, first term {perp:.6f}, isotropic {lap:.6f}, '
                   f'2πn(x₀) {2 * np.pi * n_x0:.6f}, σ’s test {test_sig:.1e}')
C_.check(CONVEX, 'quadrature', 'on n = A², A two anisotropic packets, λ = 1, at x₀ = 0 and (0.4, −0.3, 0.2), by '
         'Gauss–Legendre quadrature in r and cos θ: the isotropic part’s test equals 2πn(x₀) within 10⁻⁸, the first '
         'term’s is positive, and a divergence-free σ = I∇²f − ∇∇f tests to zero against its scale',
         ok_lap and ok_pos and ok_sig, route='second', detail='; '.join(details))

sys.exit(C_.finish())
