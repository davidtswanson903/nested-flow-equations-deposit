#!/usr/bin/env python3
"""theorem.static_pair's part 5 and theorem.schrodinger's part 3: the drifts' half sum is Euler's equation with
∇(V + Q), and the closure τ_c carries it, isotropic part included.

Symbolic in three dimensions for general functions: n(x, τ) > 0, S(x, τ), V(x), the ends η, η* and vector fields.
With u = (λ/2)∇ln n, v = ½(b₊ + b₋), Q = −(λ²/2)∇²√n/√n and τ_c = (λ²/4)(∇n∇n/n − I∇²n).

Its steps, each check filed under one; the explicit components of the second routes are
workings/half_sum_components.py:
  step.static_pair.half_sum    ½(D₊b₊ + D₋b₋) = ∂_τv + v·∇v + u·∇u + (λ/2)∇²u for any v and u, and
                               u·∇u + (λ/2)∇²u = −∇Q, so where the Euclidean law holds ∂_τv + v·∇v = ∇(V + Q); for the
                               ends, ∂_τv + v·∇v − ∇(V + Q) = −½∇(E₁/η + E₂/η*) and ∂_τn + ∇·(nv) = (ηE₂ − η*E₁)/λ
  step.static_pair.flux        ∂_τ(nv) + ∇·(nvv − τ_c) − n∇V is v times continuity's residual plus n times Euler's,
                               since ∇·τ_c = n∇Q, so the momentum flux is nvv − τ_c = n(vv − uu) + (λ²/4)I∇²n
  step.static_pair.isotropic   n(λ/2)∇²u = (λ²/4)∇∇²n − 2∇·(nuu) + (λ/2)u∇²n: every third derivative of n in the
                               closure's force is its isotropic part's, (λ²/4)∇∇²n, and comes from this term alone,
                               n u·∇u = ∇·(nuu) − (λ/2)u∇²n holding none; the term carries more than the isotropic part
                               (for n = e^{−|x|²} it vanishes while (λ²/4)∇∇²n does not), and without it the convective
                               force is, in one dimension, the derivative of no function of n and n′
  step.schrodinger.closure     ported: ∇·τ_c = n∇Q component by component, and for its Hessian form
                               −(λ²/4)n∇∇ln n; the closed force exerts no torque, a general anisotropic stress does; the
                               osmotic velocity is curl-free; its stress with isotropic part −(λ²/4)∇²n is τ_c. Then
                               whole: in real time, continuity and ∂_tv + v·∇v = −∇(V + Q) take definition.flow's form,
                               ∂_t(nv) + ∇·(nvv + τ) = −n∇V, with τ_c in τ's place

Writes paper/displays/display.schrodinger.closure.tex, its coefficients from the closure's own τ_c and Q, and
workings/out/half_sum.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

HALF = 'step.static_pair.half_sum'
FLUX = 'step.static_pair.flux'
ISOTROPIC = 'step.static_pair.isotropic'
CLOSURE = 'step.schrodinger.closure'

C = Checks('half_sum', HERE.parent)

XS = sp.symbols('x1:4', real=True)
tau, t = sp.symbols('tau t', real=True)
lam = sp.Symbol('lambda', positive=True)


def laplacian(f):
    return sum(sp.diff(f, x, 2) for x in XS)


def grad(f):
    return [sp.diff(f, x) for x in XS]


def terms_left(expressions):
    """How many of the expressions stay nonzero once simplified."""
    return sum(sp.simplify(e) != 0 for e in expressions)


def advect(a, b):
    """(a·∇)b, component by component."""
    return [sum(a[j] * sp.diff(b[i], XS[j]) for j in range(3)) for i in range(3)]


def mean_derivative(f, drift, sign, time=tau):
    """D±f = ∂f + b±·∇f ± (λ/2)∇²f, component by component."""
    return [sp.diff(f[i], time) + advect(drift, f)[i] + sign * lam / 2 * laplacian(f[i]) for i in range(3)]


def osmotic(density):
    return [lam / 2 * sp.diff(sp.log(density), x) for x in XS]


def q_potential(density):
    """Q = −(λ²/2)∇²√n/√n."""
    root = sp.sqrt(density)
    return -lam ** 2 / 2 * laplacian(root) / root


def closed_stress(density):
    """τ_c = (λ²/4)(∇n∇n/n − I∇²n)."""
    g = grad(density)
    return sp.Matrix(3, 3, lambda i, j: lam ** 2 / 4 * (g[i] * g[j] / density - (laplacian(density) if i == j else 0)))


def divergence(stress):
    return [sum(sp.diff(stress[i, j], XS[j]) for j in range(3)) for i in range(3)]


n = sp.Function('n', positive=True)(*XS, tau)
V = sp.Function('V', real=True)(*XS)
Q = q_potential(n)
u = osmotic(n)

# ==== the half sum =====================================================================================================
vv = [sp.Function(f'v{i}', real=True)(*XS, tau) for i in (1, 2, 3)]
uu = [sp.Function(f'u{i}', real=True)(*XS, tau) for i in (1, 2, 3)]
plus = [a + c for a, c in zip(vv, uu)]
minus = [a - c for a, c in zip(vv, uu)]
half = [(p + m) / 2 for p, m in zip(mean_derivative(plus, plus, 1), mean_derivative(minus, minus, -1))]
stated = [sp.diff(vv[i], tau) + advect(vv, vv)[i] + advect(uu, uu)[i] + lam / 2 * laplacian(uu[i]) for i in range(3)]
C.check(HALF, 'identity', '½(D₊b₊ + D₋b₋) = ∂_τv + v·∇v + u·∇u + (λ/2)∇²u for any v = ½(b₊ + b₋) and u = ½(b₊ − b₋), '
        'the cross terms cancelling', terms_left([sp.expand(a - b) for a, b in zip(half, stated)]) == 0)

bohm = [advect(u, u)[i] + lam / 2 * laplacian(u[i]) + sp.diff(Q, XS[i]) for i in range(3)]
C.check(HALF, 'bohm', 'with u = (λ/2)∇ln n, u·∇u + (λ/2)∇²u = −∇Q, Q = −(λ²/2)∇²√n/√n', terms_left(bohm) == 0)

eta, eta_star = (sp.Function(name, positive=True)(*XS, tau) for name in ('eta', 'eta_star'))
E1 = -lam * sp.diff(eta, tau) - lam ** 2 / 2 * laplacian(eta) + V * eta
E2 = lam * sp.diff(eta_star, tau) - lam ** 2 / 2 * laplacian(eta_star) + V * eta_star
ends_density = eta * eta_star
current = [lam / 2 * sp.diff(sp.log(eta / eta_star), x) for x in XS]
ends_Q = q_potential(ends_density)
euler_ends = [sp.diff(current[i], tau) + advect(current, current)[i] - sp.diff(V + ends_Q, XS[i])
              + sp.diff(E1 / eta + E2 / eta_star, XS[i]) / 2 for i in range(3)]
C.check(HALF, 'euler', 'for the ends, ∂_τv + v·∇v − ∇(V + Q) = −½∇(E₁/η + E₂/η*): where they obey the pair, '
        '∂_τv + v·∇v = ∇(V + Q)', terms_left(euler_ends) == 0)
continuity_ends = sp.diff(ends_density, tau) + sum(sp.diff(ends_density * c_, x) for c_, x in zip(current, XS)) \
    - (eta * E2 - eta_star * E1) / lam
C.check(HALF, 'continuity', 'and ∂_τn + ∇·(nv) = (ηE₂ − η*E₁)/λ, continuity where they obey it',
        terms_left([continuity_ends]) == 0)

# ==== the momentum flux ================================================================================================
S = sp.Function('S', real=True)(*XS, tau)
v = grad(S)
tau_c = closed_stress(n)
cont = sp.diff(n, tau) + sum(sp.diff(n * v[j], XS[j]) for j in range(3))
euler = [sp.diff(v[i], tau) + advect(v, v)[i] - sp.diff(V + Q, XS[i]) for i in range(3)]
momentum = [sp.diff(n * v[i], tau) + sum(sp.diff(n * v[i] * v[j] - tau_c[i, j], XS[j]) for j in range(3))
            - n * sp.diff(V, XS[i]) for i in range(3)]
C.check(FLUX, 'momentum', '∂_τ(nv) + ∇·(nvv − τ_c) − n∇V = v·(continuity) + n·(Euler with ∇(V + Q)) for any n, S and V, '
        'so the momentum flux is nvv − τ_c', terms_left([momentum[i] - v[i] * cont - n * euler[i] for i in range(3)]) == 0)
tab_form = [n * v[i] * v[j] - tau_c[i, j] - (n * (v[i] * v[j] - u[i] * u[j]) + (lam ** 2 / 4 * laplacian(n) if i == j else 0))
            for i in range(3) for j in range(3)]
C.check(FLUX, 'tab_form', 'nvv − τ_c = n(vv − uu) + (λ²/4)I∇²n', terms_left(tab_form) == 0)

# ==== the isotropic part ===============================================================================================
spread_n = [sum(sp.diff(n * u[i] * u[j], XS[j]) for j in range(3)) for i in range(3)]
second_order = [n * lam / 2 * laplacian(u[i]) for i in range(3)]
convective = [n * advect(u, u)[i] for i in range(3)]
C.check(ISOTROPIC, 'share', 'n(λ/2)∇²u = (λ²/4)∇∇²n − 2∇·(nuu) + (λ/2)u∇²n, and n u·∇u = ∇·(nuu) − (λ/2)u∇²n',
        terms_left([second_order[i] - (lam ** 2 / 4 * sp.diff(laplacian(n), XS[i]) - 2 * spread_n[i] + lam / 2 * u[i] * laplacian(n))
                    for i in range(3)]) == 0
        and terms_left([convective[i] - (spread_n[i] - lam / 2 * u[i] * laplacian(n)) for i in range(3)]) == 0)


def third_order_part(expr):
    """The terms of an expression that hold a derivative of total order three."""
    return sp.Add(*[term for term in sp.Add.make_args(sp.expand(expr))
                    if any(sum(k for _, k in d.variable_count) == 3 for d in term.atoms(sp.Derivative))])


closure_force = [-f for f in divergence(tau_c)]
C.check(ISOTROPIC, 'third_derivatives', 'the third derivatives of n in the closure’s force −∇·τ_c are exactly the '
        'isotropic part’s force (λ²/4)∇∇²n; n(λ/2)∇²u holds all of them and n u·∇u none',
        terms_left([third_order_part(closure_force[i]) - lam ** 2 / 4 * sp.diff(laplacian(n), XS[i]) for i in range(3)]) == 0
        and terms_left([third_order_part(second_order[i]) - lam ** 2 / 4 * sp.diff(laplacian(n), XS[i]) for i in range(3)]) == 0
        and all(third_order_part(c_) == 0 for c_ in convective))

gaussian = sp.exp(-sum(x ** 2 for x in XS))
gaussian_u = [sp.simplify(lam / 2 * sp.diff(sp.log(gaussian), x)) for x in XS]
gaussian_term = [sp.simplify(laplacian(c_)) for c_ in gaussian_u]
gaussian_iso = sp.simplify(lam ** 2 / 4 * sp.diff(laplacian(gaussian), XS[0]))
C.check(ISOTROPIC, 'gaussian', 'the term carries more than the isotropic part: for n = e^{−|x|²}, u = −λx and (λ/2)∇²u '
        'vanishes while the isotropic part’s force (λ²/4)∇∇²n does not', gaussian_term == [0, 0, 0] and gaussian_iso != 0,
        detail=f'isotropic force along x1: {gaussian_iso}')

N, P, Sd = sp.symbols('N P S', positive=True)                      # n, n′, n″ as independent variables
line_convective = lam ** 2 / 4 * (P * Sd / N - P ** 3 / N ** 2)    # n u u′ with u = (λ/2)n′/n
F = sp.integrate(sp.diff(line_convective, Sd), P)                  # ∂F/∂n′ must be the n″ coefficient
leftover = sp.simplify(line_convective - (sp.diff(F, N) * P + sp.diff(F, P) * Sd))
x_ = sp.Symbol('x', real=True)
n1 = sp.Function('n', positive=True)(x_)
u1 = lam / 2 * sp.diff(n1, x_) / n1
C.check(ISOTROPIC, 'no_local_flux', 'without the term, the one-dimensional force n u u′ = (λ²/4)(n′n″/n − n′³/n²) is the '
        'derivative of no function F(n, n′): ∂F/∂n′ is fixed by the n″ term, and what is left, −(λ²/8)n′³/n², would need '
        'a G(n) with G′(n) depending on n′; it holds no n‴, so no F of higher derivatives either',
        sp.simplify(n1 * u1 * sp.diff(u1, x_) - line_convective.subs({N: n1, P: sp.diff(n1, x_), Sd: sp.diff(n1, x_, 2)}))
        == 0 and sp.diff(sp.simplify(leftover / P), P) != 0, detail=f'left after F: {leftover}')

# ==== theorem.schrodinger's part 3: the closure =======================================================================
# The port: the closure's divergence, its Hessian form, its torque, and a general stress's torque.
m = sp.Function('n', positive=True)(*XS)
target = [m * sp.diff(q_potential(m), x) for x in XS]
closed = closed_stress(m)
hessian_form = sp.Matrix(3, 3, lambda i, j: -lam ** 2 / 4 * m * sp.diff(sp.log(m), XS[i], XS[j]))
left = terms_left([a - b for a, b in zip(divergence(closed), target)])
hessian_left = terms_left([a - b for a, b in zip(divergence(hessian_form), target)])
C.check(CLOSURE, 'divergence', '∇·τ_c = n∇Q component by component, and for τ_c’s Hessian form −(λ²/4)n∇∇ln n',
        left == 0 and hessian_left == 0, detail=f'divergence terms left {left}; hessian terms left {hessian_left}')


def torque(stress, density):
    """curl f, f = −(1/n)∇·τ, the force per unit mass: what changes a resolved loop's circulation."""
    f = [-c_ / density for c_ in divergence(stress)]
    return [sp.diff(f[2], XS[1]) - sp.diff(f[1], XS[2]), sp.diff(f[0], XS[2]) - sp.diff(f[2], XS[0]),
            sp.diff(f[1], XS[0]) - sp.diff(f[0], XS[1])]


closed_torque = terms_left(torque(closed, m))
general_torque = terms_left(torque(sp.diag(0, m * sp.Function('g')(XS[0]), 0), m))
C.check(CLOSURE, 'torque', 'the closed force −(1/n)∇·τ_c = −∇Q exerts no torque, while a general anisotropic stress, '
        'n g(x1) along x2x2, does', closed_torque == 0 and general_torque > 0,
        detail=f'closed torque terms left {closed_torque}; general torque terms {general_torque}')

osm = osmotic(m)
curl = [sp.diff(osm[2], XS[1]) - sp.diff(osm[1], XS[2]), sp.diff(osm[0], XS[2]) - sp.diff(osm[2], XS[0]),
        sp.diff(osm[1], XS[0]) - sp.diff(osm[0], XS[1])]
left = terms_left(curl)
C.check(CLOSURE, 'curl', 'the osmotic velocity (λ/2)∇ln n is curl-free', left == 0, detail=f'curl terms left {left}')

stress_left = terms_left([m * osm[i] * osm[j] - (lam ** 2 / 4 * laplacian(m) if i == j else 0) - closed[i, j]
                          for i in range(3) for j in range(3)])
C.check(CLOSURE, 'stress', 'the stress of a flow at the osmotic velocity, n u u, with isotropic part −(λ²/4)∇²n, is τ_c: '
        'n u u is its first term', stress_left == 0, detail=f'closure stress terms left {stress_left}')

# then whole: Madelung's equations in real time take definition.flow's form with τ_c in τ's place
nt = sp.Function('n', positive=True)(*XS, t)
St = sp.Function('S', real=True)(*XS, t)
vt = [sp.diff(St, x) for x in XS]
Qt = q_potential(nt)
madelung_cont = sp.diff(nt, t) + sum(sp.diff(nt * vt[j], XS[j]) for j in range(3))
madelung_euler = [sp.diff(vt[i], t) + sum(vt[j] * sp.diff(vt[i], XS[j]) for j in range(3)) + sp.diff(V + Qt, XS[i])
                  for i in range(3)]
stress_t = closed_stress(nt)
flow_equation = [sp.diff(nt * vt[i], t) + sum(sp.diff(nt * vt[i] * vt[j] + stress_t[i, j], XS[j]) for j in range(3))
                 + nt * sp.diff(V, XS[i]) for i in range(3)]
C.check(CLOSURE, 'flow', 'in real time, ∂_t(nv) + ∇·(nvv + τ_c) + n∇V = v·(continuity) + n·(∂_tv + v·∇v + '
        '∇(V + Q)) for any n, S and V: Madelung’s equations take the flow’s equation’s form with τ_c in τ’s place',
        terms_left([flow_equation[i] - vt[i] * madelung_cont - nt * madelung_euler[i] for i in range(3)]) == 0)

# ---- the display: the closure as theorem.schrodinger states it, each coefficient taken from the τ_c and Q checked above
stress_coefficient = sp.simplify(closed[0, 1] * m / (sp.diff(m, XS[0]) * sp.diff(m, XS[1])))
potential_coefficient = sp.simplify(q_potential(m) * sp.sqrt(m) / laplacian(sp.sqrt(m)))
if terms_left([closed[i, j] - stress_coefficient * (sp.diff(m, XS[i]) * sp.diff(m, XS[j]) / m
                                                    - (laplacian(m) if i == j else 0))
               for i in range(3) for j in range(3)]) or potential_coefficient.has(m):
    raise SystemExit('the closure display: tau_c or Q is not of the form the display sets')
C.display('display.schrodinger.closure', CLOSURE,
          r'n\,\nabla Q,\qquad \tau_c = ' + sp.latex(stress_coefficient)
          + r'\left(\frac{\nabla n\,\nabla n}{n} - I\,\nabla^2 n\right),\qquad Q = '
          + sp.latex(potential_coefficient) + r'\,\frac{\nabla^2\sqrt n}{\sqrt n}',
          lhs=r'\nabla\cdot\tau_c')

sys.exit(C.finish())
