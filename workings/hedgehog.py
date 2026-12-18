#!/usr/bin/env python3
"""The twist's own flux in three dimensions, left open (open.twist_flux): the hedgehog of two components, the flux it
needs, and the line it leaves without it.

Two components ψ = (ψ₁, ψ₂) define a direction n = ψ†σψ/ψ†ψ on the sphere. The hedgehog ψ = (cos θ/2, sin θ/2 e^{iϕ})
has n = r̂, of degree one on every sphere about the origin. Its overall phase's connection, A = Im(ψ†dψ)/ψ†ψ, has
curvature half the direction's area form (Mermin and Ho 1976, cited).

Its three steps, each check filed under it:
  step.twist_flux.hedgehog   n = r̂, n·(∂_θn × ∂_ϕn) = sin θ, degree 1; A = sin²(θ/2)dϕ, F = ½ sin θ dθ∧dϕ, half the area
                             form; flux 2π through every sphere about the origin, a radial field 1/2r²; ψ = (0, e^{iϕ}) at
                             θ = π, the south patch e^{−iϕ}ψ with A = −cos²(θ/2)dϕ, the two differing by dϕ; ψ₂ = 0 on the
                             positive z-axis and ψ₁ = 0 on the negative; in Cartesian form B_i = ¼ε_ijk n·(∂_jn × ∂_kn) =
                             x_i/2r³, divergence-free off the origin. Second route: the degree and the flux by quadrature
  step.twist_flux.dirac_unit for a content with no node on a sphere, coupled with strength g to a field A_g, the velocity
                             λ(Im ψ†dψ/ψ†ψ − (g/ħ)A_g) has a curl whose integral over the closed sphere is zero, so
                             2π deg = (g/ħ)Φ; the hedgehog needs Φ = 2πħ/g, one Dirac unit, and on A_g =
                             (ħ/g)sin²(θ/2)dϕ its velocity vanishes. Second route: the sphere's integral of
                             d(Im ψ†dψ) by quadrature, and the locked velocity at points
  step.twist_flux.string     with no flux the velocity is λ sin²(θ/2)dϕ: its circulation round the negative z-axis is
                             2πλ and round the positive 0, its speed unbounded at the negative axis, so the content
                             vanishes along a line of circulation 2πλ. Second route: the circulations by quadrature on
                             small loops

Writes workings/out/hedgehog.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

HEDGE = 'step.twist_flux.hedgehog'
UNIT = 'step.twist_flux.dirac_unit'
STRING = 'step.twist_flux.string'
C_ = Checks('hedgehog', HERE.parent)
th, ph = sp.symbols('theta phi', real=True)
r = sp.Symbol('r', positive=True)
g, hbar, lam = sp.symbols('g hbar lambda', positive=True)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]

psi = sp.Matrix([sp.cos(th / 2), sp.sin(th / 2) * sp.exp(sp.I * ph)])
dag = psi.H
norm = sp.simplify((dag * psi)[0])
n = sp.Matrix([sp.simplify(sp.expand_complex((dag * s * psi)[0] / norm)) for s in sig])
rhat = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
jac = sp.simplify(n.dot(n.diff(th).cross(n.diff(ph))))
deg = sp.integrate(sp.integrate(jac, (th, 0, sp.pi)), (ph, 0, 2 * sp.pi)) / (4 * sp.pi)
C_.check(HEDGE, 'direction', 'ψ = (cos θ/2, sin θ/2 e^{iϕ}) has n = ψ†σψ/ψ†ψ = r̂, n·(∂_θn × ∂_ϕn) = sin θ, and degree 1',
         sp.simplify(n - rhat) == sp.zeros(3, 1) and sp.simplify(jac - sp.sin(th)) == 0 and deg == 1)


def conn(v):
    """Im(ψ†dψ)/ψ†ψ: its θ and ϕ components."""
    nv = sp.simplify((v.H * v)[0])
    return [sp.simplify(sp.im(sp.expand_complex((v.H * v.diff(w))[0])) / nv) for w in (th, ph)]


A = conn(psi)
F = sp.simplify(sp.diff(A[1], th) - sp.diff(A[0], ph))
C_.check(HEDGE, 'curvature', 'A = Im(ψ†dψ) = sin²(θ/2)dϕ, F = dA = ½ sin θ dθ∧dϕ, half the area form n·(∂_θn × ∂_ϕn)',
         A[0] == 0 and sp.simplify(A[1] - sp.sin(th / 2)**2) == 0 and sp.simplify(F - jac / 2) == 0)
flux = sp.integrate(sp.integrate(F, (th, 0, sp.pi)), (ph, 0, 2 * sp.pi))
C_.check(HEDGE, 'flux', 'its flux through every sphere about the origin is 2π, the radial field F_θϕ/(r² sin θ) = 1/2r²',
         sp.simplify(flux - 2 * sp.pi) == 0 and sp.simplify(F / (r**2 * sp.sin(th)) - 1 / (2 * r**2)) == 0)
south = sp.simplify(sp.exp(-sp.I * ph) * psi)
A_s = conn(south)
C_.check(HEDGE, 'patches', 'ψ = (0, e^{iϕ}) at θ = π, not single-valued there; the south patch e^{−iϕ}ψ is (e^{−iϕ}, 0) '
         'at θ = 0 and has A = −cos²(θ/2)dϕ; the two differ by dϕ, a transition function e^{iϕ}',
         sp.simplify(psi.subs(th, sp.pi) - sp.Matrix([0, sp.exp(sp.I * ph)])) == sp.zeros(2, 1)
         and sp.simplify(south.subs(th, 0) - sp.Matrix([sp.exp(-sp.I * ph), 0])) == sp.zeros(2, 1)
         and sp.simplify(A_s[1] + sp.cos(th / 2)**2) == 0 and sp.simplify(A[1] - A_s[1] - 1) == 0)
C_.check(HEDGE, 'zeros', 'ψ₂/ψ₁ = e^{iϕ}tan(θ/2): ψ₂ = 0 on the positive z-axis and ψ₁ = 0 on the negative, where a '
         'vortex line of the relative phase runs',
         sp.simplify(psi[1] / psi[0] - sp.exp(sp.I * ph) * sp.tan(th / 2)) == 0
         and psi[1].subs(th, 0) == 0 and sp.simplify(psi[0].subs(th, sp.pi)) == 0)
X = sp.symbols('x y z', real=True)
rr = sp.sqrt(sum(v**2 for v in X))
nc = sp.Matrix(X) / rr
B = sp.Matrix([sp.Rational(1, 4) * sum(sp.LeviCivita(i, j, k) * nc.dot(nc.diff(X[j]).cross(nc.diff(X[k])))
                                        for j in range(3) for k in range(3)) for i in range(3)])
C_.check(HEDGE, 'cartesian', 'for n = x/r, B_i = ¼ε_ijk n·(∂_jn × ∂_kn) = x_i/2r³, and ∇·B = 0 off the origin',
         sp.simplify(B - sp.Matrix(X) / (2 * rr**3)) == sp.zeros(3, 1)
         and sp.simplify(sum(sp.diff(B[i], X[i]) for i in range(3))) == 0)
# second route: quadrature
tq, wq = np.polynomial.legendre.leggauss(80)
T = np.pi * (tq + 1) / 2
WT = wq * np.pi / 2
P = 2 * np.pi * np.arange(120) / 120
TT, PP = np.meshgrid(T, P, indexing='ij')
W = WT[:, None] * (2 * np.pi / 120)


def nvec(t_, p_):
    return np.array([np.sin(t_) * np.cos(p_), np.sin(t_) * np.sin(p_), np.cos(t_)])


hh = 1e-5
dn_t = (nvec(TT + hh, PP) - nvec(TT - hh, PP)) / (2 * hh)
dn_p = (nvec(TT, PP + hh) - nvec(TT, PP - hh)) / (2 * hh)
jac_n = np.einsum('i...,i...->...', nvec(TT, PP), np.cross(dn_t, dn_p, axis=0))
deg_n = np.sum(W * jac_n) / (4 * np.pi)
F_n = np.sin(TT) / 2
cube = 0.0
gq, gw = np.polynomial.legendre.leggauss(60)
for axis in range(3):
    for sgn in (1, -1):
        U, V = np.meshgrid(gq, gq, indexing='ij')
        pts = [None, None, None]
        pts[axis] = sgn * np.ones_like(U)
        others = [i for i in range(3) if i != axis]
        pts[others[0]], pts[others[1]] = U, V
        r3 = (pts[0]**2 + pts[1]**2 + pts[2]**2)**1.5
        cube += np.sum(gw[:, None] * gw[None, :] * sgn * pts[axis] / (2 * r3))
C_.check(HEDGE, 'quadrature', 'by quadrature: the degree (1/4π)∫n·(∂_θn × ∂_ϕn) is 1 and the flux ∫F is 2π within 10⁻⁸, '
         'and the Cartesian B’s flux out of the cube [−1, 1]³ is 2π within 10⁻⁸',
         abs(deg_n - 1) < 1e-8 and abs(np.sum(W * F_n) - 2 * np.pi) < 1e-8 and abs(cube - 2 * np.pi) < 1e-8,
         route='second', detail=f'degree {deg_n:.10f}; cube flux {cube:.10f}')

# ---- the Dirac unit -----------------------------------------------------------------------------------------------
Phi = sp.Symbol('Phi', positive=True)
curl_twist = sp.integrate(sp.integrate(F, (th, 0, sp.pi)), (ph, 0, 2 * sp.pi))
cond = sp.solve(sp.Eq(curl_twist - (g / hbar) * Phi, 0), Phi)
C_.check(UNIT, 'condition', 'with no node on the sphere the velocity λ(Im ψ†dψ − (g/ħ)A_g) is a smooth one-form on it, '
         'so its curl integrates to zero over the closed sphere: 2π deg = (g/ħ)Φ, and the hedgehog needs Φ = 2πħ/g',
         cond == [2 * sp.pi * hbar / g] and sp.simplify(curl_twist - 2 * sp.pi * deg) == 0)
Ag = [0, (hbar / g) * sp.sin(th / 2)**2]
vel = [sp.simplify(lam * (A[i] - (g / hbar) * Ag[i])) for i in range(2)]
Phi_g = sp.integrate(sp.integrate(sp.diff(Ag[1], th), (th, 0, sp.pi)), (ph, 0, 2 * sp.pi))
C_.check(UNIT, 'locked', 'on A_g = (ħ/g)sin²(θ/2)dϕ, whose flux is 2πħ/g, the content’s velocity '
         'λ(Im ψ†dψ − (g/ħ)A_g) vanishes: locked to the field',
         vel == [0, 0] and sp.simplify(Phi_g - 2 * sp.pi * hbar / g) == 0)
ok_l, hd = True, 1e-6
for t_, p_ in [(0.3, 1.0), (1.2, 4.0), (2.9, 2.5)]:
    psi_n = lambda pp: np.array([np.cos(t_ / 2), np.sin(t_ / 2) * np.exp(1j * pp)])     # noqa: E731
    dpsi = (psi_n(p_ + hd) - psi_n(p_ - hd)) / (2 * hd)
    A_num = np.imag(np.vdot(psi_n(p_), dpsi)) / np.vdot(psi_n(p_), psi_n(p_)).real
    g_over_hbar = 1.7
    A_field = (1 / g_over_hbar) * np.sin(t_ / 2)**2
    ok_l &= abs(A_num - g_over_hbar * A_field) < 1e-8
d_imag = np.sum(W * np.sin(TT) / 2)
C_.check(UNIT, 'numeric', 'the integral of d(Im ψ†dψ) over the sphere by quadrature is 2π = 2π deg within 10⁻⁸; and at '
         'g/ħ = 1.7, at three points, Im ψ†∂_ϕψ by central differences equals (g/ħ) times A_g’s ϕ component within 10⁻⁸, '
         'so the locked velocity vanishes',
         abs(d_imag - 2 * np.pi) < 1e-8 and ok_l, route='second')

# ---- the string ---------------------------------------------------------------------------------------------------
v_phi = lam * A[1]
circ = sp.Lambda(th, 2 * sp.pi * v_phi)
speed = v_phi / (r * sp.sin(th))
C_.check(STRING, 'circulation', 'with no flux the velocity is λ sin²(θ/2)dϕ: its circulation round a loop at θ tends to '
         '2πλ round the negative z-axis and 0 round the positive, and its speed λ sin²(θ/2)/(r sin θ) grows without '
         'bound at the negative axis: the content vanishes there, a vortex line of circulation 2πλ',
         sp.limit(circ(th), th, sp.pi) == 2 * sp.pi * lam and sp.limit(circ(th), th, 0) == 0
         and sp.limit(speed, th, sp.pi, '-') == sp.oo)
ok_s, det = True, []
for t_ in (np.pi - 1e-3, 1e-3):
    pp = 2 * np.pi * np.arange(400) / 400
    c_ = np.sum(np.sin(t_ / 2)**2 * np.ones_like(pp)) * (2 * np.pi / 400)
    det.append(f'θ = {t_:.4f}: {c_:.8f}')
    ok_s &= abs(c_ - (2 * np.pi if t_ > 1 else 0.0)) < 1e-5
C_.check(STRING, 'numeric', 'λ = 1: the circulation on loops at θ = π − 10⁻³ and θ = 10⁻³ by quadrature is within 10⁻⁵ of '
         '2π and 0', ok_s, route='second', detail='; '.join(det))

sys.exit(C_.finish())
