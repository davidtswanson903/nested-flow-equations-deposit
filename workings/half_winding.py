#!/usr/bin/env python3
"""Madelung's equations without single-valuedness: a solution no single-valued wave function has.

Wallstrom (cited.single_valuedness) shows that Madelung's equations, continuity ∂_tn + ∇·(nv) = 0 and Euler's
∂_tv + v·∇v + ∇(V + Q) = 0 with v = ∇S and Q = −(λ²/2)∇²√n/√n (step.schrodinger.madelung), are Schrödinger's
equation only with a condition they do not hold themselves: that the circulation of v about every loop lie in
2πλℤ. One solution shows the inequivalence whole. In the plane, with polar coordinates (r, φ), n = r and
v = (λ/2r)φ̂, smooth and single-valued off the origin, the field of ψ = z^{1/2}: nv = (λ/2)φ̂ is divergence-free,
v·∇v = −(λ²/4r³)r̂ is the centripetal term, and √n = r^{1/2} gives ∇²√n = ¼r^{−3/2}, Q = −λ²/(8r²),
∇Q = (λ²/4r³)r̂, so Euler's equation holds at V = 0. Its circulation about the origin is πλ, outside 2πλℤ, so no
single-valued ψ = √n e^{iS/λ} has these n and v, while every single-valued one has its circulations in 2πλℤ.

Its step, its checks filed under it:
  step.single_valuedness.half_winding  first route, in Cartesian coordinates: n = r and v = (λ/2r)φ̂ solve
                                       continuity and Euler's equation with Q at V = 0, static; v = ∇S with
                                       S = λφ/2 off the cut; and the circulation about the origin is πλ, the
                                       winding ½. Second route: the residuals by central differences at sample
                                       points, and the circulation by quadrature about circles of three radii

Writes workings/out/half_winding.json; exits 1 on any failure.
"""
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

HALF = 'step.single_valuedness.half_winding'

C = Checks('half_winding', HERE.parent)

x, y = sp.symbols('x y', real=True)
lam = sp.Symbol('lambda', positive=True)
r = sp.sqrt(x ** 2 + y ** 2)
n = r
v = [-lam / 2 * y / r ** 2, lam / 2 * x / r ** 2]                     # (λ/2r)φ̂, φ̂ = (−y, x)/r
Q = -lam ** 2 / 2 * (sp.diff(sp.sqrt(n), x, 2) + sp.diff(sp.sqrt(n), y, 2)) / sp.sqrt(n)
continuity = sp.diff(n * v[0], x) + sp.diff(n * v[1], y)
euler = [v[0] * sp.diff(v[i], x) + v[1] * sp.diff(v[i], y) + sp.diff(Q, (x, y)[i]) for i in range(2)]
C.check(HALF, 'continuity', 'n = r and v = (λ/2r)φ̂, static, solve continuity: ∇·(nv) = 0',
        vanishes(continuity, 'rational'))
C.check(HALF, 'quantum_potential', 'Q = −(λ²/2)∇²√n/√n = −λ²/(8r²)', vanishes(Q + lam ** 2 / (8 * r ** 2), 'rational'))
C.check(HALF, 'euler', 'and Euler’s equation at V = 0: v·∇v = −(λ²/4r³)r̂ is balanced by ∇Q = (λ²/4r³)r̂',
        vanishes(euler, 'rational'))
S = lam * sp.atan2(y, x) / 2
C.check(HALF, 'potential', 'v = ∇S with S = λφ/2 wherever φ is continuous, so v is a potential flow off the cut',
        vanishes([sp.diff(S, x) - v[0], sp.diff(S, y) - v[1]], 'rational'))
th = sp.Symbol('theta', real=True)
R = sp.Symbol('R', positive=True)
on_circle = {x: R * sp.cos(th), y: R * sp.sin(th)}
tangent = [-R * sp.sin(th), R * sp.cos(th)]
circulation = sp.integrate(sp.simplify(sum(v[i].subs(on_circle) * tangent[i] for i in range(2))), (th, 0, 2 * sp.pi))
C.check(HALF, 'circulation', 'the circulation about every circle centred at the origin is πλ, winding ½, outside '
        '2πλℤ, so no single-valued ψ = √n e^{iS/λ} has these n and v', sp.simplify(circulation - sp.pi * lam) == 0
        and sp.simplify(circulation / (2 * sp.pi * lam)) == sp.Rational(1, 2), detail=f'{circulation}')

# ==== second route: central differences and quadrature ================================================================
LAM, H = 1.0, 1e-3


def fields(px, py):
    rr = math.hypot(px, py)
    return rr, (-LAM / 2 * py / rr ** 2, LAM / 2 * px / rr ** 2)


def q_at(px, py):
    """Q by central differences of √n, independent of the closed form."""
    root = lambda a, b: math.hypot(a, b) ** 0.5  # noqa: E731
    lap = (root(px + H, py) + root(px - H, py) + root(px, py + H) + root(px, py - H) - 4 * root(px, py)) / H ** 2
    return -LAM ** 2 / 2 * lap / root(px, py)


worst = 0.0
for px, py in ((0.7, 0.2), (-1.3, 0.9), (0.4, -2.1), (2.5, 1.5)):
    n0, (vx, vy) = fields(px, py)
    flux = [(fields(px + H, py)[0] * fields(px + H, py)[1][0] - fields(px - H, py)[0] * fields(px - H, py)[1][0]) / (2 * H),
            (fields(px, py + H)[0] * fields(px, py + H)[1][1] - fields(px, py - H)[0] * fields(px, py - H)[1][1]) / (2 * H)]
    worst = max(worst, abs(sum(flux)))
    for i in range(2):
        dvdx = (fields(px + H, py)[1][i] - fields(px - H, py)[1][i]) / (2 * H)
        dvdy = (fields(px, py + H)[1][i] - fields(px, py - H)[1][i]) / (2 * H)
        step = (H, 0) if i == 0 else (0, H)
        dq = (q_at(px + step[0], py + step[1]) - q_at(px - step[0], py - step[1])) / (2 * H)
        worst = max(worst, abs(vx * dvdx + vy * dvdy + dq))
C.check(HALF, 'differences', 'at four sample points the continuity and Euler residuals by central differences, Q '
        'itself by differences of √n, are below 10⁻⁵', worst < 1e-5, route='second', detail=f'largest {worst:.1e}')
SAMPLES = 2000
circulations = []
for radius in (0.3, 1.0, 4.0):
    total = 0.0
    for j in range(SAMPLES):
        angle = 2 * math.pi * (j + 0.5) / SAMPLES
        _, (vx, vy) = fields(radius * math.cos(angle), radius * math.sin(angle))
        total += (vx * -math.sin(angle) + vy * math.cos(angle)) * radius * 2 * math.pi / SAMPLES
    circulations.append(total)
C.check(HALF, 'quadrature', 'the circulation by the midpoint rule about circles of radii 0.3, 1 and 4 is π at λ = 1, '
        'to 10⁻¹⁰', all(abs(c - math.pi) < 1e-10 for c in circulations), route='second',
        detail=', '.join(f'{c:.12f}' for c in circulations))

sys.exit(C.finish())
