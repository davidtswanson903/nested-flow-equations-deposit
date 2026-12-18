#!/usr/bin/env python3
"""A texture's phase curvature, and why one phase or two single-valued components carry no flux through a sphere.

Mermin and Ho (cited.texture_curvature): for two components ψ never both zero, the overall phase's connection
A = Im ψ†dψ/|ψ|² has curvature dA = ½ n·(∂_un × ∂_vn) du∧dv, n = ψ†σψ/|ψ|² the direction on the sphere. Hatcher
(cited.sphere_maps) gives π₂(S¹) = π₂(S³) = 0; the use (proposition.twist_flux) is two vanishings, which Stokes'
theorem on the closed sphere gives (Spivak, Calculus on Manifolds, Thm 5-5, for a surface without boundary):
  - one phase θ of a nodeless field, lifted or not: α = dθ = Im dψ/ψ is a smooth closed one-form, and the flux of the
    planar form turned about e, α × e, is the integral of the two-form ½ε_ijk(α × e)_i dx^j∧dx^k = −d(hα), h = e·x,
    so it is zero;
  - two components single-valued and never both zero: A is a smooth one-form on the sphere, its component along ∂_φ
    vanishes at both poles, so ∫F = ∫dA = 0, and since F is half n's area form, n's degree is zero.

Its steps, each check filed under one:
  step.texture_curvature.general   first route: dA = ½ n·(∂_un × ∂_vn) at a point for general second-order jets of
                                   four real functions, an identity of rational functions in their 24 coefficients.
                                   Second route: random cubic fields at random points by central differences
  step.sphere_maps.one_phase_flux  first route: for a general one-form α, ½ε_ijk(α × e)_i dx^j∧dx^k + d(hα) = h dα,
                                   and Im dψ/ψ is closed for a general nodeless ψ, so the flux is −∫d(hα) = 0.
                                   Second route: the flux by quadrature on the unit sphere, zero for two nodeless
                                   fields and 4π for ψ = x + iy, which has nodes at the poles
  step.sphere_maps.degree_zero     first route: for general quadratic components, single-valued, A's component along
                                   ∂_φ vanishes at both poles, so ∫F = 0 and the degree is zero, while the hedgehog's,
                                   whose components are not single-valued at the south pole, tends to 1 there, which
                                   gives degree 1. Second route: the degree by quadrature, zero for two
                                   single-valued nodeless pairs and one for the hedgehog

Writes workings/out/texture.json; exits 1 on any failure.
"""
import itertools
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

CURVATURE = 'step.texture_curvature.general'
ONE_PHASE = 'step.sphere_maps.one_phase_flux'
DEGREE = 'step.sphere_maps.degree_zero'

C = Checks('texture', HERE.parent)


def direction(p1, p2):
    """n = ψ†σψ/|ψ|² for ψ = (p1, p2) given by real and imaginary parts."""
    (a, b), (c, d) = p1, p2
    rho = a ** 2 + b ** 2 + c ** 2 + d ** 2
    return [2 * (a * c + b * d) / rho, 2 * (a * d - b * c) / rho, (a ** 2 + b ** 2 - c ** 2 - d ** 2) / rho]


def triple(n, nu, nv):
    return (n[0] * (nu[1] * nv[2] - nu[2] * nv[1]) + n[1] * (nu[2] * nv[0] - nu[0] * nv[2])
            + n[2] * (nu[0] * nv[1] - nu[1] * nv[0]))


# ==== step.texture_curvature.general ==================================================================================
u, v = sp.symbols('u v', real=True)
monomials = [sp.Integer(1), u, v, u ** 2, u * v, v ** 2]
jets = [sp.Add(*[sp.Symbol(f'{name}{j}') * mono for j, mono in enumerate(monomials)]) for name in 'abcd']
a, b, c, d = jets
rho = a ** 2 + b ** 2 + c ** 2 + d ** 2
A = [(a * sp.diff(b, w) - b * sp.diff(a, w) + c * sp.diff(d, w) - d * sp.diff(c, w)) / rho for w in (u, v)]
F = sp.diff(A[1], u) - sp.diff(A[0], v)
n = direction((a, b), (c, d))
area = triple(n, [sp.diff(e, u) for e in n], [sp.diff(e, v) for e in n])
origin = {u: 0, v: 0}
C.check(CURVATURE, 'identity', 'for ψ₁ = a + ib, ψ₂ = c + id with general second-order jets, '
        'd(Im ψ†dψ/|ψ|²) = ½ n·(∂_un × ∂_vn) du∧dv at the point, n = ψ†σψ/|ψ|², a rational identity in 24 coefficients',
        vanishes((F - area / 2).subs(origin), 'rational'))

rng = np.random.default_rng(20261217)
H = 1e-4


def cubic(coefficients, pu, pv):
    terms = [1, pu, pv, pu * pu, pu * pv, pv * pv, pu ** 3, pu * pu * pv, pu * pv * pv, pv ** 3]
    return [sum(co * t for co, t in zip(row, terms)) for row in coefficients]


def connection(coefficients, pu, pv):
    def at(qu, qv):
        return cubic(coefficients, qu, qv)
    fa, fb, fc, fd = at(pu, pv)
    du = [(p - q) / (2 * H) for p, q in zip(at(pu + H, pv), at(pu - H, pv))]
    dv = [(p - q) / (2 * H) for p, q in zip(at(pu, pv + H), at(pu, pv - H))]
    r2 = fa * fa + fb * fb + fc * fc + fd * fd
    return [(fa * g[1] - fb * g[0] + fc * g[3] - fd * g[2]) / r2 for g in (du, dv)]


worst = 0.0
for _ in range(10):
    co = rng.normal(size=(4, 10))
    pu, pv = rng.uniform(-0.5, 0.5, size=2)
    curl = ((connection(co, pu + H, pv)[1] - connection(co, pu - H, pv)[1])
            - (connection(co, pu, pv + H)[0] - connection(co, pu, pv - H)[0])) / (2 * H)
    nn = direction(*np.reshape(cubic(co, pu, pv), (2, 2)))
    nu = [(p - q) / (2 * H) for p, q in zip(direction(*np.reshape(cubic(co, pu + H, pv), (2, 2))),
                                            direction(*np.reshape(cubic(co, pu - H, pv), (2, 2))))]
    nv = [(p - q) / (2 * H) for p, q in zip(direction(*np.reshape(cubic(co, pu, pv + H), (2, 2))),
                                            direction(*np.reshape(cubic(co, pu, pv - H), (2, 2))))]
    worst = max(worst, abs(curl - triple(nn, nu, nv) / 2) / max(1.0, abs(curl)))
C.check(CURVATURE, 'differences', 'at random points of ten random cubic fields, the curl of the connection and half '
        'n’s area form by central differences agree to 10⁻⁵', worst < 1e-5, route='second', detail=f'largest {worst:.1e}')

# ==== step.sphere_maps.one_phase_flux ================================================================================
X = sp.symbols('x1:4', real=True)
e = sp.symbols('e1:4', real=True)
alpha = [sp.Function(f'alpha{i}')(*X) for i in range(3)]
h = sp.Add(*[e[i] * X[i] for i in range(3)])
cross = [alpha[1] * e[2] - alpha[2] * e[1], alpha[2] * e[0] - alpha[0] * e[2], alpha[0] * e[1] - alpha[1] * e[0]]
pairs = [(1, 2, 0), (2, 0, 1), (0, 1, 2)]                            # (j, k, i) with ε_ijk = 1
two_form = [cross[i] + sp.diff(h * alpha[kk], X[j]) - sp.diff(h * alpha[j], X[kk])
            - h * (sp.diff(alpha[kk], X[j]) - sp.diff(alpha[j], X[kk])) for j, kk, i in pairs]
C.check(ONE_PHASE, 'stokes_form', 'for a general one-form α and direction e, the flux two-form of α × e, '
        '½ε_ijk(α × e)_i dx^j∧dx^k, equals −d(hα) + h dα with h = e·x', vanishes([sp.expand(t) for t in two_form]))
pa, pb = (sp.Function(name)(*X) for name in ('a', 'b'))
phase_form = [(pa * sp.diff(pb, x) - pb * sp.diff(pa, x)) / (pa ** 2 + pb ** 2) for x in X]
closed = [sp.diff(phase_form[kk], X[j]) - sp.diff(phase_form[j], X[kk]) for j, kk, _ in pairs]
C.check(ONE_PHASE, 'closed', 'for a general nodeless ψ = a + ib, α = Im dψ/ψ is closed, dα = 0, whether or not a '
        'phase θ with dθ = α is single-valued; so the flux is −∫d(hα) = 0 on the closed sphere',
        vanishes(closed, 'rational'))


def sphere_grid(count):
    th = (np.arange(count) + 0.5) * np.pi / count
    ph = (np.arange(2 * count) + 0.5) * np.pi / count
    T, P = np.meshgrid(th, ph, indexing='ij')
    return T, P, (np.pi / count) ** 2


def flux_one_phase(psi, direction_e, count=300):
    T, P, cell = sphere_grid(count)
    pts = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)])
    grad = np.stack([(psi(*(pts + H * np.eye(3)[i][:, None, None])) - psi(*(pts - H * np.eye(3)[i][:, None, None])))
                     / (2 * H) for i in range(3)])
    al = np.imag(grad / psi(*pts))                                   # ∇θ = Im ∇ψ/ψ, no branch of θ taken
    w = np.cross(al, np.array(direction_e)[:, None, None], axis=0)
    return float(np.sum(np.sum(w * pts, axis=0) * np.sin(T)) * cell)


nodeless = [flux_one_phase(lambda x, y, z: 2 + x + 1j * y * z, (0, 0, 1)),
            flux_one_phase(lambda x, y, z: (x + 3) * np.exp(1j * (y + z * z)), (0.6, 0, 0.8))]
with_nodes = flux_one_phase(lambda x, y, z: x + 1j * y, (0, 0, 1))
C.check(ONE_PHASE, 'quadrature', 'by quadrature on the unit sphere the flux of ∇θ × e is zero to 10⁻⁶ for two '
        'nodeless fields, and 4π for ψ = x + iy, whose nodes at the poles make θ singular there',
        all(abs(f) < 1e-6 for f in nodeless) and abs(with_nodes - 4 * np.pi) < 1e-3, route='second',
        detail=f'nodeless {nodeless[0]:.1e}, {nodeless[1]:.1e}; with nodes {with_nodes:.6f}')

# ==== step.sphere_maps.degree_zero ===================================================================================
quadratic = [sp.Integer(1), *X, *[X[i] * X[j] for i, j in itertools.combinations_with_replacement(range(3), 2)]]
parts = [sp.Add(*[sp.Symbol(f'{name}{j}', real=True) * mono for j, mono in enumerate(quadratic)]) for name in 'pqrs']
pp, pq, pr, ps = parts
norm = pp ** 2 + pq ** 2 + pr ** 2 + ps ** 2
connection_form = [(pp * sp.diff(pq, x) - pq * sp.diff(pp, x) + pr * sp.diff(ps, x) - ps * sp.diff(pr, x)) / norm
                   for x in X]
along_phi = -X[1] * connection_form[0] + X[0] * connection_form[1]   # A(∂_φ), ∂_φ = −y∂_x + x∂_y
poles = [along_phi.subs({X[0]: 0, X[1]: 0, X[2]: zz}) for zz in (1, -1)]
th_, ph_ = sp.symbols('vartheta phi', real=True)
hedgehog_phi = sp.sin(th_ / 2) ** 2                                  # Im ψ†∂_φψ for ψ = (cos ϑ/2, e^{iφ} sin ϑ/2)
C.check(DEGREE, 'poles', 'for components with general quadratic real and imaginary parts, single-valued, A(∂_φ) is '
        'zero at both poles, so by Stokes ∫F = ∫dA = 0 and, F being half n’s area form, n’s degree is zero; the '
        'hedgehog’s A(∂_φ) = sin²(ϑ/2) tends to 1 at the south pole, where its components are not single-valued, and '
        'gives ∫F = 2π, degree 1', all(p == 0 for p in poles) and sp.limit(hedgehog_phi, th_, sp.pi) == 1)


def degree(pair, count=300):
    T, P, cell = sphere_grid(count)

    def n_at(tt, pp_):
        p1, p2 = pair(tt, pp_)
        return np.array(direction((p1.real, p1.imag), (p2.real, p2.imag)))
    nt = (n_at(T + H, P) - n_at(T - H, P)) / (2 * H)
    nph = (n_at(T, P + H) - n_at(T, P - H)) / (2 * H)
    return float(np.sum(np.einsum('i...,i...->...', n_at(T, P), np.cross(nt, nph, axis=0))) * cell / (4 * np.pi))


def cartesian(f):
    return lambda tt, pp_: f(np.sin(tt) * np.cos(pp_), np.sin(tt) * np.sin(pp_), np.cos(tt))


degrees = [degree(cartesian(lambda x, y, z: (z + 0j, x + 1j * y))),
           degree(cartesian(lambda x, y, z: (2 + x + 0j, y + 1j * z))),
           degree(lambda tt, pp_: (np.cos(tt / 2) + 0j, np.exp(1j * pp_) * np.sin(tt / 2)))]
C.check(DEGREE, 'quadrature', 'by quadrature, to 10⁻⁵, the degree is zero for ψ = (z, x + iy) and ψ = (2 + x, y + iz), '
        'single-valued and nodeless on the unit sphere, and one for the hedgehog',
        abs(degrees[0]) < 1e-5 and abs(degrees[1]) < 1e-5 and abs(degrees[2] - 1) < 1e-5, route='second',
        detail=', '.join(f'{x:.2e}' for x in degrees))

sys.exit(C.finish())
