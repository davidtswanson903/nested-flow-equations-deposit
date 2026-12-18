#!/usr/bin/env python3
"""The twist's flux in three dimensions (proposition.twist_flux; the twist, definition.twist): what the planar
form gives there, what one phase cannot carry, what two components carry, and the route of Maxwell's equations
(theorem.maxwell).

The twist (definition.twist) gives the flux in a plane as the relative phase's gradient turned a quarter turn,
Π = κ_φ(∂_yφ, −∂_xφ), with φ = θ₁ − θ₂ the relative phase of two components, so that a winding of φ at a point of the
plane is a point charge of the plane. In three dimensions a phase winds about a line. Each candidate below is
computed, with its flux through spheres about a point.

Its steps, each check filed under one:
  step.twist_flux.planar          (a) the planar form about a winding core, φ = (N₁ − N₂) arg(x + iy): its divergence
                                  away from the core and its flux through a circle about it, 2πκ_φ(N₁ − N₂); second
                                  route Stokes's theorem, Π·n dl = κ_φ dφ along every closed curve, on squares with a
                                  core inside and a core outside
  step.twist_flux.line            (b) the planar form in three dimensions about a line where the phase winds: a line's
                                  flux, 2πκ_φN per unit length, and through a sphere of radius R about a point of the
                                  line 4πκ_φNR, which grows with R: no point charge; second route the line's charge per
                                  unit length times the chord the sphere holds
  step.twist_flux.one_phase       (c) one single-valued phase θ: the planar form turned about any direction e,
                                  κ_φ∇θ × e = κ_φ∇ × (θe), has zero flux through every sphere on which θ is
                                  single-valued, so no flux built from one phase as a winding carries a point charge;
                                  the gradient κ_φ∇θ can carry a point flux, 4πκ_φQ for θ = −Q/r, but for every real Q,
                                  set by θ's size and not by a winding; second route the divergence of κ_φ∇θ × e, zero
                                  for every θ
  step.twist_flux.two_components  (d) two components, n = ψ†σψ/ψ†ψ, Π_i = (κ_φ/4)ε_ijk n·(∂_jn × ∂_kn): its flux through
                                  a sphere is 2πκ_φ times n's degree there; across a layer where n turns from pole to
                                  pole it gives the planar form exactly; the hedgehog n = x/|x| gives
                                  Coulomb's field (κ_φ/2)x/|x|³ and flux 2πκ_φ, but its components (cos θ/2, e^{iϕ} sin θ/2)
                                  are not single-valued on the axis below; components single-valued and never both zero
                                  on the sphere give degree zero, on two examples by quadrature; second route each
                                  degree as the signed count of the points carried to a regular value
  step.twist_flux.gauss           (e) the route of Maxwell's equations (theorem.maxwell): their time component
                                  carries a point charge's flux, Π = ε₀E = q x/(4π|x|³), through every sphere about
                                  it, for every q, and Π is unchanged by a change of the phase with its connection, so
                                  it is no function of the phase
                                  alone; second route the flux through a cube about the charge

Writes paper/displays/display.twist_flux.*.tex and workings/out/twist_flux.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

PLANAR = 'step.twist_flux.planar'
LINE = 'step.twist_flux.line'
ONE = 'step.twist_flux.one_phase'
TWO = 'step.twist_flux.two_components'
GAUSS = 'step.twist_flux.gauss'

C = Checks('twist_flux', HERE.parent)
x, y, z = sp.symbols('x y z', real=True)
X = (x, y, z)
kappa, rho, R, h, s = sp.symbols('kappa_varphi rho R h s', positive=True)
th, ph = sp.symbols('theta phi', real=True)
N1, N2, N = sp.symbols('N_1 N_2 N', integer=True)
SPHERE = {x: R * sp.sin(th) * sp.cos(ph), y: R * sp.sin(th) * sp.sin(ph), z: R * sp.cos(th)}


def terms_left(expressions):
    """How many of the expressions stay nonzero once simplified."""
    return sum(sp.simplify(e) != 0 for e in expressions)


def sphere_flux(P, radius=R):
    """∮ P·dA over the sphere |x| = radius about the origin, exactly."""
    on = {k: v.subs(R, radius) for k, v in SPHERE.items()}
    normal = [on[x] / radius, on[y] / radius, on[z] / radius]
    integrand = sp.simplify(sum(P[i].subs(on, simultaneous=True) * normal[i] for i in range(3)) * radius ** 2 * sp.sin(th))
    return sp.simplify(sp.integrate(sp.integrate(integrand, (th, 0, sp.pi)), (ph, 0, 2 * sp.pi)))


def divergence(P):
    return sp.simplify(sum(sp.diff(P[i], X[i]) for i in range(len(P))))


# ==== (a) the planar form ============================================================================================
def planar_flux(phase, coordinates, stiffness):
    """The twist's planar flux (definition.twist) of the relative phase: κ_φ(∂_yφ, −∂_xφ), its gradient turned
    a quarter turn."""
    u, v = coordinates
    return [stiffness * sp.diff(phase, v), -stiffness * sp.diff(phase, u)]


t = sp.Symbol('t', positive=True)
pi_x, pi_y = planar_flux((N1 - N2) * sp.atan2(y, x), (x, y), kappa)
div_left = terms_left([sp.diff(pi_x, x) + sp.diff(pi_y, y)])
on_circle = {x: rho * sp.cos(t), y: rho * sp.sin(t)}
outward = sp.simplify((pi_x * sp.cos(t) + pi_y * sp.sin(t)).subs(on_circle) * rho)
core_flux = sp.integrate(outward, (t, 0, 2 * sp.pi))
flux_left = terms_left([core_flux - 2 * sp.pi * kappa * (N1 - N2)])
C.check(PLANAR, 'core', 'about a core where the components wind N₁ and N₂ times, Π = κ_φ(∂_yφ, −∂_xφ) has no '
        'divergence away from the core, and its flux through a circle about it is 2πκ_φ(N₁ − N₂), for every radius',
        div_left == 0 and flux_left == 0, detail=f'divergence terms left {div_left}; flux terms left {flux_left}')

# second route: Stokes. Along a closed curve (X(s), Y(s)) run counterclockwise the outward normal times dl is
# (Y′, −X′) ds, so Π·n dl = κ_φ(∂_yφ Y′ + ∂_xφ X′) ds = κ_φ dφ: the flux is κ_φ times φ's change around the curve.
Xs, Ys = sp.Function('X')(s), sp.Function('Y')(s)
phi_f = sp.Function('varphi')(x, y)
P_f = planar_flux(phi_f, (x, y), kappa)
stokes = sp.simplify((P_f[0] * sp.diff(Ys, s) - P_f[1] * sp.diff(Xs, s)).subs({x: Xs, y: Ys}, simultaneous=True)
                     - kappa * sp.diff(phi_f.subs({x: Xs, y: Ys}, simultaneous=True), s))
Na, Nb = sp.symbols('N_a N_b', integer=True)
core_in, core_out = (sp.Rational(1, 3), -sp.Rational(1, 4)), (2, sp.Rational(1, 2))
phase2 = Na * sp.atan2(y - core_in[1], x - core_in[0]) + Nb * sp.atan2(y - core_out[1], x - core_out[0])
grad2 = [sp.diff(phase2, x), sp.diff(phase2, y)]
u = sp.Symbol('u', real=True)
sides = [({x: 1, y: u}, (0, 1)), ({x: -u, y: 1}, (-1, 0)), ({x: -1, y: -u}, (0, -1)), ({x: u, y: -1}, (1, 0))]
change = 0
for at, (dx, dy) in sides:                                       # the square |x|, |y| ≤ 1, counterclockwise
    change += sp.integrate(sp.simplify((grad2[0] * dx + grad2[1] * dy).subs(at, simultaneous=True)), (u, -1, 1))
winding_in = sp.N(sp.diff(change, Na) / (2 * sp.pi), 50)
winding_out = sp.N(sp.diff(change, Nb) / (2 * sp.pi), 50)
C.check(PLANAR, 'stokes', 'Π·n dl = κ_φ dφ along every closed curve, for every φ, so the flux is κ_φ times φ’s change '
        'around it: on a square about one core and beside another, 2πκ_φ times the enclosed core’s winding alone',
        stokes == 0 and abs(winding_in - 1) < 1e-40 and abs(winding_out) < 1e-40, route='second',
        detail=f'enclosed core {int(round(winding_in))}; outside core {int(round(winding_out))}')

# ==== (b) the planar form in three dimensions =========================================================================
P_line = planar_flux(N * sp.atan2(y, x), (x, y), kappa) + [sp.Integer(0)]
radial = [sp.simplify(P_line[i] - kappa * N * [x, y, 0][i] / (x ** 2 + y ** 2)) for i in range(3)]
cylinder = sp.integrate(sp.integrate(sp.simplify((P_line[0] * sp.cos(t) + P_line[1] * sp.sin(t))
                                                 .subs(on_circle, simultaneous=True) * rho), (t, 0, 2 * sp.pi)), (z, 0, h))
line_sphere = sphere_flux(P_line)
C.check(LINE, 'line', 'in three dimensions, about the line where φ = N arg(x + iy) winds, the planar form is '
        'κ_φN(x, y, 0)/(x² + y²), with no divergence off the line: its flux through a cylinder of length h about the line '
        'is 2πκ_φNh, a line’s, and through a sphere of radius R about a point of the line 4πκ_φNR, growing with R: no '
        'point charge', all(e == 0 for e in radial) and divergence(P_line) == 0
        and sp.simplify(cylinder - 2 * sp.pi * kappa * N * h) == 0 and sp.simplify(line_sphere - 4 * sp.pi * kappa * N * R) == 0)
# second route: the plane's charge, 2πκ_φN at the winding (by the plane's Stokes route), on every plane z = const, times
# the length of line the ball holds, 2R
per_length = kappa * sp.integrate(sp.diff((N * sp.atan2(y, x)).subs(on_circle, simultaneous=True), t), (t, 0, 2 * sp.pi))
C.check(LINE, 'chord', 'the line’s charge per unit length, κ_φ times φ’s change around it, 2πκ_φN, times the chord '
        '2R the sphere holds gives the same 4πκ_φNR', sp.simplify(per_length * 2 * R - line_sphere) == 0,
        route='second')

# ==== (c) one phase ==================================================================================================
r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
E_DIRS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (sp.Rational(2, 7), -sp.Rational(3, 7), sp.Rational(6, 7))]


def turned(theta, e):
    """The planar form turned about the direction e: κ_φ∇θ × e."""
    g = [sp.diff(theta, v) for v in X]
    return [kappa * (g[1] * e[2] - g[2] * e[1]), kappa * (g[2] * e[0] - g[0] * e[2]), kappa * (g[0] * e[1] - g[1] * e[0])]


PHASES = [x ** 2 * y - z + 2 * x * z, x / r, (x * y + z ** 2) / r ** 2]   # single-valued on every sphere about 0
turned_fluxes = [sphere_flux(turned(theta, e)) for theta in PHASES for e in E_DIRS]
Q = sp.Symbol('Q', real=True)
grad_flux = sphere_flux([kappa * sp.diff(-Q / r, v) for v in X])
C.check(ONE, 'turned', 'for one phase θ single-valued on the sphere, the planar form turned about any direction e, '
        'κ_φ∇θ × e, has zero flux through it, on three phases, one singular at the centre, and four directions',
        all(f == 0 for f in turned_fluxes), detail=f'fluxes {len(turned_fluxes)}')
C.check(ONE, 'gradient', 'the gradient κ_φ∇θ of θ = −Q/r has flux 4πκ_φQ through every sphere about 0, for every '
        'real Q: a point flux whose size is θ’s, not a winding, since θ’s change around every loop is zero',
        sp.simplify(grad_flux - 4 * sp.pi * kappa * Q) == 0)
th_f = sp.Function('theta')(*X)
e_s = sp.symbols('e1:4', real=True)
C.check(ONE, 'divergence', 'for every θ and e the divergence of κ_φ∇θ × e = κ_φ∇ × (θe) is zero, so wherever θ is '
        'single-valued and smooth on a closed surface the flux through it is zero', divergence(turned(th_f, e_s)) == 0,
        route='second')


# ==== (d) two components =============================================================================================
def ratio_point(psi):
    """n = ψ†σψ/ψ†ψ for ψ = (ψ₁, ψ₂): the point of the sphere the components' ratio is."""
    a, b = psi
    norm = a * sp.conjugate(a) + b * sp.conjugate(b)
    w = sp.conjugate(a) * b
    return [2 * sp.re(w) / norm, 2 * sp.im(w) / norm, (a * sp.conjugate(a) - b * sp.conjugate(b)) / norm]


def cross(p, q):
    return [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]


def dot(p, q):
    return sum(a * b for a, b in zip(p, q))


def two_flux(n):
    """Π_i = (κ_φ/4)ε_ijk n·(∂_jn × ∂_kn) = (κ_φ/2) n·(∂_{i+1}n × ∂_{i+2}n), cyclically."""
    d = [[sp.diff(c, v) for c in n] for v in X]
    return [kappa / 2 * dot(n, cross(d[(i + 1) % 3], d[(i + 2) % 3])) for i in range(3)]


# the hedgehog: ψ = (cos θ/2, e^{iϕ} sin θ/2) gives n = x/|x|; its components are not single-valued where θ = π
psi_h = (sp.cos(th / 2), sp.exp(sp.I * ph) * sp.sin(th / 2))
n_h = [sp.simplify(e) for e in ratio_point(psi_h)]
radial_h = [sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)]
hedgehog_n = all(sp.simplify(n_h[i] - radial_h[i]) == 0 for i in range(3))
P_h = [sp.simplify(e) for e in two_flux([x / r, y / r, z / r])]
coulomb_shape = all(sp.simplify(P_h[i] - kappa / 2 * X[i] / r ** 3) == 0 for i in range(3))
below = [sp.simplify(c.subs(th, sp.pi)) for c in psi_h]
string = sp.simplify(below[1].subs(ph, 0) - below[1].subs(ph, sp.pi)) != 0
C.check(TWO, 'hedgehog', 'ψ = (cos θ/2, e^{iϕ} sin θ/2) gives n = x/|x|, whose flux is (κ_φ/2)x/|x|³, Coulomb’s field, '
        'with flux 2πκ_φ through every sphere about 0; but on the axis below, θ = π, ψ = (0, e^{iϕ}) depends on ϕ: its '
        'components are not single-valued there', hedgehog_n and coulomb_shape and string
        and sp.simplify(sphere_flux(P_h) - 2 * sp.pi * kappa) == 0)

# the layer: n turns from pole to pole across z with azimuth the relative phase φ(x, y)
f_z = sp.Function('f')(z)
phi_xy = sp.Function('varphi')(x, y)
n_layer = [sp.sin(f_z) * sp.cos(phi_xy), sp.sin(f_z) * sp.sin(phi_xy), sp.cos(f_z)]
P_layer = [sp.simplify(e) for e in two_flux(n_layer)]
planar_xy = planar_flux(phi_xy, (x, y), kappa)
weight = -sp.sin(f_z) * sp.diff(f_z, z) / 2
layer_ok = all(sp.simplify(P_layer[i] - weight * planar_xy[i]) == 0 for i in range(2)) and sp.simplify(P_layer[2]) == 0
f_kink = 2 * sp.atan(sp.exp(-z))                                # π at z → −∞, 0 at z → +∞: south pole to north
across = sp.integrate(sp.simplify(-sp.sin(f_kink) * sp.diff(f_kink, z) / 2), (z, -sp.oo, sp.oo))
C.check(TWO, 'layer', 'across a layer where n turns from the south pole below to the north above, at polar angle f(z), '
        'with azimuth φ(x, y), Π = −(1/2) sin f f′(z) κ_φ(∂_yφ, −∂_xφ, 0), so the flux the layer carries is the planar '
        'form exactly', layer_ok and across == 1, detail=f'across {across}')

# components single-valued and never both zero on the unit sphere: the flux by quadrature, as 2πκ_φ times a degree.
# That every such degree is zero is the known fact the graph cites (cited.sphere_maps): ψ/|ψ| maps S² into S³, every
# map of S² into S³ is null-homotopic (π₂(S³) = 0), so n, its image under the Hopf map, has degree zero. Likewise for one
# phase (step (c)): a map of S² into S¹ lifts to ℝ, S² being simply connected (π₂(S¹) = 0). The examples check it.
EXAMPLES = {'(z + ix, y + 1/2)': (z + sp.I * x, y + sp.Rational(1, 2)), '(x + iy, z)': (x + sp.I * y, z)}
UNIT = {x: sp.sin(th) * sp.cos(ph), y: sp.sin(th) * sp.sin(ph), z: sp.cos(th)}


def degree_by_quadrature(psi, nodes=160):
    """(1/4π)∫ n·(∂_θn × ∂_ϕn) dθ dϕ over the unit sphere: Gauss–Legendre in θ, the trapezoid rule in ϕ."""
    n = [sp.simplify(e) for e in ratio_point(tuple(c.subs(UNIT, simultaneous=True) for c in psi))]
    integrand = dot(n, cross([sp.diff(e, th) for e in n], [sp.diff(e, ph) for e in n]))
    fn = sp.lambdify((th, ph), integrand, 'numpy')
    g, w = np.polynomial.legendre.leggauss(nodes)
    T = (g + 1) * np.pi / 2
    P = np.arange(2 * nodes) * np.pi / nodes
    TT, PP = np.meshgrid(T, P, indexing='ij')
    vals = np.real(fn(TT, PP)) * np.ones_like(TT)
    total = (np.pi / 2) * (np.pi / nodes) * np.sum(w[:, None] * vals)
    return total / (4 * np.pi)


never_zero = []
for psi in EXAMPLES.values():                                    # where ψ₁ = 0 on the sphere, ψ₂ ≠ 0 there
    sols = sp.solve([sp.re(psi[0]), sp.im(psi[0]), x ** 2 + y ** 2 + z ** 2 - 1], X, dict=True)
    never_zero.append(bool(sols) and all(sp.simplify(psi[1].subs(sol)) != 0 for sol in sols))
quad = {k: degree_by_quadrature(v) for k, v in EXAMPLES.items()}
C.check(TWO, 'single-valued', 'for components single-valued and never both zero on the sphere, n’s degree is zero: '
        'on (z + ix, y + 1/2) and (x + iy, z), the flux through the unit sphere by quadrature is 2πκ_φ times a degree '
        'within 10⁻⁹ of zero', all(never_zero) and all(abs(v) < 1e-9 for v in quad.values()),
        detail='; '.join(f'degree {round(v)}' for v in quad.values()))


# second route: n's degree as the signed count of the points of the unit sphere carried to a regular value, each
# point's sign that of n·(D_{e₁}n × D_{e₂}n) for tangent vectors with e₁ × e₂ outward
def signed_count(psi, value):
    a, b = psi
    norm = a * sp.conjugate(a) + b * sp.conjugate(b)
    w = sp.conjugate(a) * b
    top = [2 * sp.re(w), 2 * sp.im(w), a * sp.conjugate(a) - b * sp.conjugate(b)]   # n |ψ|², polynomial
    equations = [sp.expand(top[i] - value[i] * norm) for i in range(3)] + [x ** 2 + y ** 2 + z ** 2 - 1]
    pts = sp.solve(equations, X, dict=True)
    n = [sp.simplify(e / norm) for e in top]
    signs = []
    for p in pts:
        pv = [p[v] for v in X]
        trial = (1, 0, 0) if sp.simplify(pv[1] ** 2 + pv[2] ** 2) != 0 else (0, 1, 0)
        e1 = [trial[i] - dot(trial, pv) * pv[i] for i in range(3)]
        e2 = cross(pv, e1)
        along = [[sum(sp.diff(c, X[k]) * e[k] for k in range(3)).subs(p) for c in n] for e in (e1, e2)]
        signs.append(int(sp.sign(sp.simplify(dot(value, cross(along[0], along[1]))))))
    return len(pts), sum(signs), all(sg != 0 for sg in signs)


counts = {'(z + ix, y + 1/2)': signed_count(EXAMPLES['(z + ix, y + 1/2)'], (0, 0, -1)),
          '(x + iy, z)': signed_count(EXAMPLES['(x + iy, z)'], (1, 0, 0))}
jac_h = sp.simplify(dot(radial_h, cross([sp.diff(e, th) for e in radial_h], [sp.diff(e, ph) for e in radial_h])))
C.check(TWO, 'preimages', 'each degree as the signed count of the points carried to a regular value: two points of '
        'opposite sign for each single-valued example, so zero; for the hedgehog one point of sign one at every regular value, its '
        'Jacobian n·(∂_θn × ∂_ϕn) being sin θ > 0 away from the poles',
        all(c[0] == 2 and c[1] == 0 and c[2] for c in counts.values()) and sp.simplify(jac_h - sp.sin(th)) == 0,
        route='second', detail='; '.join(f'points {c[0]}' for c in counts.values()))

# ==== (e) the route of Maxwell's equations (theorem.maxwell) =========================================================
q, eps0, lam, g_c = sp.symbols('q varepsilon_0 lambda g', positive=True)
tt = sp.Symbol('t', real=True)
Phi = q / (4 * sp.pi * eps0 * r)
Pi_c = [-eps0 * sp.diff(Phi, v) for v in X]                     # Π = ε₀E, E = −∇Φ
C.check(GAUSS, 'point', 'Maxwell’s time component carries a point charge: Π = ε₀E = q x/(4π|x|³) has no divergence '
        'away from it and flux q through every sphere about it, for every q',
        divergence(Pi_c) == 0 and sp.simplify(sphere_flux(Pi_c) - q) == 0
        and all(sp.simplify(Pi_c[i] - q * X[i] / (4 * sp.pi * r ** 3)) == 0 for i in range(3)))
V4 = (tt,) + X
A_f = [sp.Function(f'A{m}')(*V4) for m in range(4)]
zeta = sp.Function('zeta')(*V4)
A_z = [A_f[m] + sp.diff(zeta, V4[m]) / g_c for m in range(4)]
F_change = [sp.simplify((sp.diff(A_z[b], V4[a]) - sp.diff(A_z[a], V4[b])) - (sp.diff(A_f[b], V4[a]) - sp.diff(A_f[a], V4[b])))
            for a in range(4) for b in range(4)]
C.check(GAUSS, 'phase alone', 'a change of the phase S → S + λζ with its connection, A_μ → A_μ + (mλ/q)∂_μζ, leaves '
        'F = dA, and so Π, unchanged for every ζ: Π is no function of the phase alone', all(e == 0 for e in F_change))
faces = []
for k in range(3):                                               # the cube |x_i| ≤ 1, its six faces
    others = [v for v in X if v != X[k]]
    for sgn in (1, -1):
        face = sp.simplify(sgn * Pi_c[k].subs(X[k], sgn) / q)
        inner = sp.integrate(face, (others[0], -1, 1))           # closed form; the outer integral by quadrature
        faces.append(sp.N(sp.Integral(inner, (others[1], -1, 1)), 40))
C.check(GAUSS, 'cube', 'the same flux q through a cube about the charge, each face carrying a sixth, the inner integral '
        'in closed form and the outer by quadrature to 10⁻³⁰', abs(sum(faces) - 1) < 1e-30
        and all(abs(f_ - sp.Rational(1, 6)) < 1e-30 for f_ in faces), route='second', detail=f'faces {len(faces)}')

# ---- displays ------------------------------------------------------------------------------------------------------
C.display('display.twist_flux.planar', PLANAR, sp.latex(sp.factor(core_flux)),
          lhs=r'\oint \Pi\cdot n\,dl')
C.display('display.twist_flux.line', LINE, sp.latex(line_sphere), lhs=r'\oint_{|x| = R} \Pi\cdot dA')
C.display('display.twist_flux.two_components', TWO,
          r'\tfrac{\kappa_\varphi}{4}\,\varepsilon_{ijk}\,n\cdot(\partial_jn\times\partial_kn),\qquad '
          r'n = \frac{\psi^\dagger\sigma\psi}{\psi^\dagger\psi}', lhs=r'\Pi_i')
C.display('display.twist_flux.layer', TWO,
          ('' if across == 1 else sp.latex(across) + r'\,') + r'\kappa_\varphi(\partial_y\varphi, -\partial_x\varphi)',
          lhs=r'\int \Pi\,dz')
C.display('display.twist_flux.hedgehog', TWO, r'\tfrac{\kappa_\varphi}{2}\,\frac{x}{|x|^3}', lhs=r'\Pi')

sys.exit(C.finish())
