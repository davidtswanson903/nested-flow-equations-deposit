#!/usr/bin/env python3
"""The weight (lemma.weight): a weight on histories that sees only the held form's metric (definition.held_form)
and ignores how a history's time is labeled is μ times the history's proper length.

Histories are curves X(σ) in the held form (definition.held_form) at t = −iτ,
ds² = e^{−2U}c²dτ² + e^{2U}g̃_ij dx^i dx^j, a positive-definite metric on four dimensions, and the whole weights each
by e^{−A} with A = ∫L(X, Ẋ)dσ.

Its steps, each check filed under one:
  step.weight.frame       a function of the metric's value g and one tangent vector v that no change of coordinates
                          alters is f(√(g(v, v))): with g = MMᵀ (Cholesky) the coordinates J = M^{−T} make the metric
                          the identity, and any two vectors of one length are carried into each other by a reflection
                          I − 2uuᵀ/uᵀu of O(4), so the orbits are the spheres; second route the infinitesimal rotations,
                          whose six generators span at every v ≠ 0 the three directions orthogonal to v, so an invariant
                          function's gradient lies along v
  step.weight.relabeling  A unchanged by every increasing relabeling σ → φ(σ) forces f(kr) = k f(r) for all k > 0 (a
                          straight history at speed r relabeled by σ = ks), so f(r) = r f(1) = μr, with Euler's
                          r f′ = f solved and f(0) = 0 forced; μ times the proper length is unchanged by every increasing
                          φ, and even under reversal unasked; second route quadrature: on explicit curves in the metric
                          with a concrete U, A for L = (g(Ẋ, Ẋ))^{p/2} under three relabelings, unchanged only at p = 1,
                          and changed for f(r) = r + r²
  step.weight.position    relabeling leaves a factor μ(X) free; the metric's values at two points are carried into
                          each other by a change of coordinates, so a function of the value forbids μ(X); its derivatives
                          do not: the scalar curvature R⁽⁴⁾ = −2e^{−2U}(∇²U + |∇U|²) varies with position; second route
                          quadrature: A for μ(X)|Ẋ| unchanged under the three relabelings

Writes paper/displays/display.weight.*.tex and workings/out/weight_form.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

FRAME = 'step.weight.frame'
RELABEL = 'step.weight.relabeling'
POSITION = 'step.weight.position'

C = Checks('weight_form', HERE.parent)
DIM = 4                                                     # (τ, x, y, z): the held form at t = −iτ
                                                            # (definition.held_form)


# ==== first route: the frame, finite changes ==========================================================================
def held_metric_value(depth, light_speed):
    """The held form (definition.held_form) at t = −iτ with g̃ flat, its value at a point of depth U:
    diag(c²e^{−2U}, e^{2U}, e^{2U}, e^{2U})."""
    return sp.diag(light_speed ** 2 * sp.exp(-2 * depth), *([sp.exp(2 * depth)] * 3))


c = sp.Symbol('c', positive=True)
t_real, tau = sp.symbols('t tau', real=True)
Udepth = sp.Symbol('U', real=True)
# −e^{−2U}c²dt² + e^{2U}dx² at t = −iτ: dt² = −dτ², every coefficient positive
continued = -sp.exp(-2 * Udepth) * c ** 2 * sp.diff(-sp.I * tau, tau) ** 2
C.check(FRAME, 'riemannian', 'at t = −iτ the held form’s −e^{−2U}c²dt² becomes +e^{−2U}c²dτ², so the metric on histories is '
        'positive definite in four dimensions', sp.simplify(continued - c ** 2 * sp.exp(-2 * Udepth)) == 0
        and all(e.is_positive for e in held_metric_value(Udepth, c).diagonal()))

# Any positive-definite metric is MMᵀ with M lower triangular and a positive diagonal; J = M^{−T} makes it I, and
# carries the vector v to Mᵀv, whose length in I is v's in g.
diag_entries = sp.symbols('m1:5', positive=True)
lower = {(i, j): sp.Symbol(f'm{i + 1}{j + 1}', real=True) for i in range(DIM) for j in range(i)}
M = sp.Matrix(DIM, DIM, lambda i, j: diag_entries[i] if i == j else lower.get((i, j), 0))
g = M * M.T
J = M.T.inv()
v = sp.Matrix(sp.symbols('v1:5', real=True))
C.check(FRAME, 'cholesky', 'with g = MMᵀ the coordinates J = M^{−T} give JᵀgJ = I, and carry v to J^{−1}v = Mᵀv, with '
        '|Mᵀv|² = vᵀgv: in that frame L depends on the vector alone', (J.T * g * J - sp.eye(DIM)).applyfunc(sp.simplify)
        == sp.zeros(DIM) and sp.expand(((M.T * v).T * (M.T * v))[0] - (v.T * g * v)[0]) == 0)

# Two vectors of one length: the reflection H = I − 2uuᵀ/uᵀu with u = w₁ − w₂ is orthogonal and carries w₁ to w₂.
w1 = sp.Matrix(sp.symbols('a1:5', real=True))
w2 = sp.Matrix(sp.symbols('b1:5', real=True))
u = w1 - w2
uu = (u.T * u)[0]
H = sp.eye(DIM) - 2 * u * u.T / uu
carried = (uu * (H * w1 - w2)).applyfunc(lambda e: sp.expand(sp.cancel(e)))
lengths = (w2.T * w2)[0] - (w1.T * w1)[0]
C.check(FRAME, 'reflection', 'for any w₁ ≠ w₂ the reflection H = I − 2uuᵀ/uᵀu, u = w₁ − w₂, is orthogonal, HᵀH = I, and '
        'uᵀu (Hw₁ − w₂) = (|w₂|² − |w₁|²) u: it carries w₁ to w₂ exactly when their lengths are equal, so the orbits of '
        'O(4) on vectors are the spheres and an invariant L is f(|v|)',
        (H.T * H - sp.eye(DIM)).applyfunc(sp.simplify) == sp.zeros(DIM)
        and (carried - (lengths * u).applyfunc(sp.expand)).applyfunc(sp.expand) == sp.zeros(DIM, 1))
f = sp.Function('f')
C.check(FRAME, 'invariant', 'conversely f(|v|) is unchanged by every reflection, since |Hv| = |v|',
        sp.simplify(((H * w1).T * (H * w1))[0] - (w1.T * w1)[0]) == 0)


# ==== second route: the frame, infinitesimal rotations, written apart ==================================================
def rotation_generators(vector):
    """The six generators of so(4) applied to a vector: e_i w_j − e_j w_i for i < j."""
    out = []
    for i in range(DIM):
        for j in range(i + 1, DIM):
            gen = sp.zeros(DIM, 1)
            gen[i], gen[j] = vector[j], -vector[i]
            out.append(gen)
    return out


point = sp.Matrix([sp.Rational(3, 7), -sp.Rational(5, 11), sp.Rational(2, 3), sp.Rational(1, 13)])
spanned = sp.Matrix.hstack(*rotation_generators(point))
orthogonal = all((point.T * col)[0] == 0 for col in rotation_generators(point))
ws = sp.Matrix(sp.symbols('w1:5', real=True))
radial = sp.Function('F')(sp.sqrt((ws.T * ws)[0]))
grad_radial = sp.Matrix([sp.diff(radial, e) for e in ws])
anisotropic = ws[0] ** 2 + 2 * ws[1] ** 2
grad_aniso = sp.Matrix([sp.diff(anisotropic, e) for e in ws])
kills_radial = all(sp.simplify((gen.T * grad_radial)[0]) == 0 for gen in rotation_generators(ws))
moves_aniso = any(sp.simplify((gen.T * grad_aniso)[0]) != 0 for gen in rotation_generators(ws))
C.check(FRAME, 'generators', 'at a generic v the six generators of so(4) span the three directions orthogonal to v (rank '
        '3, each orthogonal to v), so a function they annihilate has its gradient along v and is constant on spheres; '
        'they annihilate every F(|v|) and move an anisotropic w₁² + 2w₂²',
        spanned.rank() == DIM - 1 and orthogonal and kills_radial and moves_aniso, route='second',
        detail=f'rank {spanned.rank()}')


# ==== first route: relabeling ==========================================================================================
k, r, s, mu = sp.symbols('k r s mu', positive=True)
# A straight history at speed r for σ in [0, 1], relabeled by σ = ks: A = ∫₀^{1/k} f(kr) ds against ∫₀¹ f(r) dσ.
relabeled = sp.integrate(f(k * r), (s, 0, 1 / k))
original = sp.integrate(f(r), (s, 0, 1))
homogeneity = sp.simplify(k * (relabeled - original) - (f(k * r) - k * f(r)))
from_one = (f(k * r) - k * f(r)).subs(r, 1)                    # r = 1: f(k) = k f(1) for every k > 0
euler = sp.dsolve(sp.Eq(r * sp.diff(f(r), r), f(r)), f(r))     # ∂_k at k = 1: r f′(r) = f(r)
zero = sp.solve(sp.Eq(f(0), 2 * f(0)), f(0))                   # f(k·0) = k f(0) at k = 2
C.check(RELABEL, 'homogeneity', 'a straight history at speed r relabeled by σ = ks changes A by f(kr)/k − f(r), so A is '
        'unchanged by every increasing relabeling only if f(kr) = k f(r) for all k > 0; at r = 1, f(k) = k f(1); '
        'Euler’s r f′ = f, its derivative at k = 1, has the solutions C₁r; and f(0) = 2f(0) forces f(0) = 0',
        homogeneity == 0 and sp.simplify(from_one - (f(k) - k * f(1))) == 0
        and sp.simplify(euler.rhs - sp.Symbol('C1') * r) == 0 and zero == [0])

# Sufficiency for a general history: under X(σ) → X(φ(s)) with φ′ > 0, g(Ẋ, Ẋ) gains φ′², so √(g(Ẋ, Ẋ)) gains φ′ and
# ∫ μ√(g(Ẋ, Ẋ)) dσ is unchanged by the substitution σ = φ(s).
phi = sp.Function('phi')(s)
curve = [sp.Function(f'X{a}')(s) for a in range(DIM)]
metric_fn = sp.Matrix(DIM, DIM, lambda a, b: sp.Function(f'g{min(a, b)}{max(a, b)}')(*curve))
composed = [e.subs(s, phi) for e in curve]
velocity = sp.Matrix([sp.diff(e, s) for e in composed])
at_phi = sp.Matrix([sp.diff(e, s).subs(s, phi) for e in curve])
gained = sp.expand((velocity.T * metric_fn.subs(dict(zip(curve, composed))) * velocity)[0]
                   - sp.diff(phi, s) ** 2 * (at_phi.T * metric_fn.subs(dict(zip(curve, composed))) * at_phi)[0])
C.check(RELABEL, 'proper_length', 'for every history and every increasing relabeling φ, g(Ẋ, Ẋ) along X∘φ is φ′² times '
        'its value along X at φ(s), so μ√(g(Ẋ, Ẋ)) gains the factor φ′ and A = μ ∫ ds_g is unchanged: μ times the '
        'history’s proper length', gained == 0)
C.check(RELABEL, 'not_homogeneous', 'f(r) = r + r², not homogeneous, changes A on the straight history by r²(k − 1)',
        sp.simplify((relabeled - original).subs(f(k * r), k * r + (k * r) ** 2).subs(f(r), r + r ** 2).doit()
                    - r ** 2 * (k - 1)) == 0)
C.check(RELABEL, 'reversal', 'μ√(g(v, v)) is even under v → −v, so the weight is even under time reversal without being '
        'asked to be', sp.expand((-v).T * g * (-v))[0] - sp.expand((v.T * g * v)[0]) == 0)


# ==== second route: relabeling by quadrature on explicit curves, written apart =========================================
mp.mp.dps = 30
SPEED = 2                                                   # c in the curve's units
s_, t_ = sp.symbols('s t', real=True)


def depth_at(xx, yy, zz):
    """A concrete depth for the quadrature, U = −1/(2 + x² + y² + z²)."""
    return -1 / (2 + xx ** 2 + yy ** 2 + zz ** 2)


def history(par):
    """An explicit history (τ, x, y, z) as a function of its label."""
    return [par, sp.sin(par) / 2, par ** 2 / 3, par / 4]


def squared_speed(path, par):
    """g(Ẋ, Ẋ) along a path in the held form (definition.held_form) at t = −iτ with g̃ flat, the depth above."""
    vel = [sp.diff(e, par) for e in path]
    dep = depth_at(*path[1:])
    return SPEED ** 2 * sp.exp(-2 * dep) * vel[0] ** 2 + sp.exp(2 * dep) * sum(e ** 2 for e in vel[1:])


def action(path, par, weight):
    """∫₀¹ weight(√(g(Ẋ, Ẋ)), X) d(par) by quadrature."""
    integrand = sp.lambdify(par, weight(sp.sqrt(squared_speed(path, par)), path), 'mpmath')
    return mp.quad(integrand, [0, 1])


relabelings = {'square': s_ ** 2, 'sine': sp.sin(sp.pi * s_ / 2), 'exponential': (sp.exp(2 * s_) - 1) / (sp.exp(2) - 1)}
powers = [sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2), sp.Integer(2)]
changes = {}
for p in powers:
    base = action(history(t_), t_, lambda speed, path, p=p: speed ** p)
    changes[p] = max(abs(action(history(phi_), s_, lambda speed, path, p=p: speed ** p) - base) / base
                     for phi_ in relabelings.values())
base = action(history(t_), t_, lambda speed, path: speed + speed ** 2)
mixed = max(abs(action(history(phi_), s_, lambda speed, path: speed + speed ** 2) - base) / base
            for phi_ in relabelings.values())
C.check(RELABEL, 'quadrature', 'on an explicit history in the held form at t = −iτ with U = −1/(2 + |x|²), A for '
        'L = g(Ẋ, Ẋ)^{p/2} under the relabelings s², sin(πs/2) and (e^{2s} − 1)/(e² − 1): unchanged within 10⁻²⁵ at p = 1, '
        'changed by more than 10⁻³ at p = 1/2, 3/2 and 2, and changed for f(r) = r + r²',
        changes[1] < mp.mpf('1e-25') and all(changes[p] > mp.mpf('1e-3') for p in powers if p != 1)
        and mixed > mp.mpf('1e-3'), route='second',
        detail='; '.join(f'p {p} change {mp.nstr(changes[p], 3)}' for p in powers))


# ==== first route: position ============================================================================================
rate = sp.Symbol('phi_prime', positive=True)                  # φ′(s) > 0 for an increasing relabeling
metric_at = metric_fn.subs(dict(zip(curve, composed)))
mu_fn = sp.Function('mu')(*composed)
along = velocity.subs(sp.Derivative(phi, s), rate)
weighted = (mu_fn * sp.sqrt((along.T * metric_at * along)[0])
            - rate * mu_fn * sp.sqrt((at_phi.T * metric_at * at_phi)[0]))
C.check(POSITION, 'free', 'relabeling leaves a factor μ(X) free: μ(X)√(g(Ẋ, Ẋ)) along X∘φ is φ′ times its value along X '
        'at φ(s) for every increasing φ, so A = ∫μ(X) ds_g is unchanged', sp.simplify(weighted) == 0)
U1, U2 = sp.symbols('U_1 U_2', real=True)
change_pts = sp.diag(sp.exp(U1 - U2), *([sp.exp(U2 - U1)] * 3))
C.check(POSITION, 'values', 'the metric’s values at two points of depths U₁ and U₂ are carried into each other by the '
        'change of coordinates J = diag(e^{U₁−U₂}, e^{U₂−U₁}, e^{U₂−U₁}, e^{U₂−U₁}), JᵀgJ: a function of the value and '
        'the vector is one function at every point, and μ is one constant',
        (change_pts.T * held_metric_value(U1, c) * change_pts - held_metric_value(U2, c)).applyfunc(sp.simplify)
        == sp.zeros(DIM))

xs = sp.symbols('x y z', real=True)
Ufield = sp.Function('U', real=True)(*xs)
coords = (tau,) + xs
g4 = sp.diag(c ** 2 * sp.exp(-2 * Ufield), *([sp.exp(2 * Ufield)] * 3))
g4i = g4.inv()
Gam4 = [[[sum(g4i[kk, ll] * (sp.diff(g4[j, ll], coords[i]) + sp.diff(g4[i, ll], coords[j])
                             - sp.diff(g4[i, j], coords[ll])) for ll in range(DIM)) / 2
          for j in range(DIM)] for i in range(DIM)] for kk in range(DIM)]
Ric4 = sp.Matrix(DIM, DIM, lambda i, j: sum(sp.diff(Gam4[kk][i][j], coords[kk]) - sp.diff(Gam4[kk][i][kk], coords[j])
                                            for kk in range(DIM))
                 + sum(Gam4[kk][kk][ll] * Gam4[ll][i][j] - Gam4[kk][j][ll] * Gam4[ll][i][kk]
                       for kk in range(DIM) for ll in range(DIM)))
R4 = sp.simplify(sum(g4i[i, j] * Ric4[i, j] for i in range(DIM) for j in range(DIM)))
lapU = sum(sp.diff(Ufield, e, 2) for e in xs)
gradU2 = sum(sp.diff(Ufield, e) ** 2 for e in xs)


def curvature_form(laplacian, gradient_squared, depth):
    """The scalar curvature as stated, −2e^{−2U}(∇²U + |∇U|²), from its three parts."""
    return -2 * sp.exp(-2 * depth) * (laplacian + gradient_squared)


stated_R4 = curvature_form(lapU, gradU2, Ufield)
point_depth = -1 / sp.sqrt(1 + xs[0] ** 2 + xs[1] ** 2 + xs[2] ** 2)
R4_point = sp.simplify(stated_R4.subs(Ufield, point_depth).doit())
R4_at = [sp.nsimplify(R4_point.subs({xs[0]: a, xs[1]: 0, xs[2]: 0})) for a in (0, 1)]
C.check(POSITION, 'curvature', 'the metric’s derivatives do vary: its scalar curvature is R⁽⁴⁾ = −2e^{−2U}(∇²U + |∇U|²), '
        'and for U = −1/√(1 + |x|²) it differs at x = 0 and x = (1, 0, 0), so μ(R⁽⁴⁾), coordinate free, local and of '
        'first order in the motion, varies with position', sp.simplify(R4 - stated_R4) == 0 and R4_at[0] != R4_at[1],
        detail=f'at the origin {R4_at[0]}')

# second route: quadrature with μ(X) = 1 + x², written apart from the first route's chain rule
base = action(history(t_), t_, lambda speed, path: (1 + path[1] ** 2) * speed)
moved = max(abs(action(history(phi_), s_, lambda speed, path: (1 + path[1] ** 2) * speed) - base) / base
            for phi_ in relabelings.values())
C.check(POSITION, 'quadrature', 'on the explicit history, A for L = (1 + x²)√(g(Ẋ, Ẋ)) is unchanged within 10⁻²⁵ by the '
        'three relabelings', moved < mp.mpf('1e-25'), route='second', detail=f'change {mp.nstr(moved, 3)}')

# ---- displays ---------------------------------------------------------------------------------------------------------
C.display('display.weight.homogeneous', RELABEL, r'f(kr) = k\,f(r)\ \ (k > 0) \quad\Longrightarrow\quad f(r) = '
          + sp.latex(euler.rhs.subs(sp.Symbol('C1'), mu)))
C.display('display.weight.curvature', POSITION,
          sp.latex(curvature_form(sp.Symbol(r'\nabla^{2} U'), sp.Symbol(r'|\nabla U|^{2}'), sp.Symbol('U'))),
          lhs=r'R^{(4)}')

sys.exit(C.finish())
