#!/usr/bin/env python3
"""Reflection positivity for the free kernel: it continues to Klein–Gordon's in real time, vanishing outside the cone.

Osterwalder and Schrader (cited.reflection_positivity) continue Euclidean Green's functions that are reflection
positive to a relativistic theory in real time. The use (lemma.kernel) is the free scalar's: the kernel
1/(k₀² + k² + m²) of the static weight (hypothesis.static_weight). At each spatial wave number k its time dependence
is ∫e^{ik₀t}/(k₀² + ω²) dk₀/2π = e^{−ω|t|}/(2ω), ω = √(k² + m²). For a test function supported at positive times
and its reflection θ: t → −t, the reflected form Σ_ab c_a c_b K(t_a + t_b) factorizes, (Σ_a c_a e^{−ωt_a})²/(2ω),
a square at every k, so a sum of squares once integrated over k with the positive measure. Continued to real time,
t = is, each mode e^{i(k·x ∓ ωs)} solves Klein–Gordon's equation; the commutator function
Δ(x, s) = ∫d^dk/((2π)^d 2ω)(e^{i(k·x − ωs)} − c.c.) vanishes at equal times, its integrand odd under k → −k, and the
measure d^dk/ω is unchanged by a boost, so Δ vanishes wherever a boost carries (x, s) to equal times, which is every
spacelike separation: the standard free-field computation, from the Fourier transform of e^{−ω|t|} and the
Lorentz invariance of d^dk/ω.

Its step, its checks filed under it:
  step.reflection_positivity.free_field  first route: the mode's integral, the reflected form as a square for four
                                         general positive times, each continued mode a solution of Klein–Gordon's
                                         equation in three dimensions, the equal-time integrand odd, the boost's
                                         Jacobian ω′/ω in one and in three dimensions, and the boost with
                                         v = s/|x| carrying a spacelike (x, s) to equal times. Second route: the Gram
                                         matrices of reflected points under the free kernel of 1 + 1 dimensions,
                                         K₀(m√(t² + x²))/2π, have no negative eigenvalue, a Gaussian kernel's have
                                         one; and the boost's Jacobian by central differences at random momenta

Writes workings/out/reflection.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

FREE = 'step.reflection_positivity.free_field'

C = Checks('reflection', HERE.parent)

t, s, k0 = sp.symbols('t s k0', real=True)
omega, m = sp.symbols('omega m', positive=True)
k = sp.symbols('k1:4', real=True)
X = sp.symbols('x1:4', real=True)

# ==== first route =====================================================================================================
half = sp.integrate(sp.exp(-omega * t) * sp.cos(k0 * t), (t, 0, sp.oo), conds='none')
C.check(FREE, 'mode', 'e^{−ω|t|}/(2ω) has Fourier transform 2∫₀^∞ e^{−ωt}cos(k₀t)dt/(2ω) = 1/(k₀² + ω²), so at '
        'each spatial wave number the kernel’s time dependence is e^{−ω|t|}/(2ω)',
        vanishes(2 * half / (2 * omega) - 1 / (k0 ** 2 + omega ** 2), 'rational'))

times = sp.symbols('t1:5', positive=True)
coeffs = sp.symbols('c1:5', real=True)
reflected = sp.Add(*[coeffs[a] * coeffs[b] * sp.exp(-omega * (times[a] + times[b])) / (2 * omega)
                     for a in range(4) for b in range(4)])
square = sp.Add(*[coeffs[a] * sp.exp(-omega * times[a]) for a in range(4)]) ** 2 / (2 * omega)
C.check(FREE, 'reflection', 'for four general positive times and coefficients the reflected form '
        'Σ_ab c_ac_b e^{−ω(t_a + t_b)}/(2ω) is (Σ_a c_a e^{−ωt_a})²/(2ω), a square',
        vanishes(sp.expand(reflected - square)))

w3 = sp.sqrt(sum(q ** 2 for q in k) + m ** 2)
phase = sp.Add(*[k[i] * X[i] for i in range(3)])
modes = [sp.exp(sp.I * (phase - sign * w3 * s)) for sign in (1, -1)]
C.check(FREE, 'continued', 'continued to t = is, each mode e^{i(k·x ∓ ωs)} solves ∂_s²φ − ∇²φ + m²φ = 0 in three '
        'dimensions', all(vanishes(sp.simplify((sp.diff(f, s, 2) - sum(sp.diff(f, x, 2) for x in X) + m ** 2 * f) / f))
                          for f in modes))
integrand = sp.exp(sp.I * (phase - w3 * s)) - sp.exp(-sp.I * (phase - w3 * s))
odd = (integrand + integrand.subs({q: -q for q in k}, simultaneous=True)).subs(s, 0)
C.check(FREE, 'equal_times', 'at s = 0 the commutator’s integrand e^{ik·x} − e^{−ik·x} is odd under k → −k, and ω '
        'even, so Δ(x, 0) = 0', vanishes(sp.expand(odd)))

v = sp.Symbol('v', real=True)
gamma = 1 / sp.sqrt(1 - v ** 2)
jacobians = []
for d in (1, 3):
    kk = k[:d]
    wd = sp.sqrt(sum(q ** 2 for q in kk) + m ** 2)
    boosted = [gamma * (kk[0] - v * wd)] + list(kk[1:])
    w_boosted = gamma * (wd - v * kk[0])
    J = sp.Matrix(d, d, lambda i, j: sp.diff(boosted[i], kk[j])).det()
    jacobians.append(vanishes(sp.simplify(J - w_boosted / wd)))
xs = sp.Symbol('r', positive=True)                                  # |x|
spacelike = gamma * (s - v * xs)
C.check(FREE, 'boost', 'a boost along k₁ has Jacobian ω′/ω in one and in three dimensions, so d^dk/ω is unchanged; '
        'and for |s| < |x| the boost with v = s/|x|, |v| < 1, carries (x, s) to s′ = γ(s − v|x|) = 0, so Δ, a scalar '
        'under the boost, vanishes at every spacelike separation',
        all(jacobians) and vanishes(spacelike.subs(v, s / xs)))

# ==== second route ====================================================================================================
rng = np.random.default_rng(20261217)
mass = 1.0


def free(tt, xx):
    """The free kernel of 1 + 1 dimensions, K₀(m√(t² + x²))/2π."""
    return float(mpmath.besselk(0, mass * mpmath.sqrt(tt * tt + xx * xx))) / (2 * np.pi)


def gaussian(tt, xx):
    return float(np.exp(-(tt * tt + xx * xx)))


def least(kernel, points):
    gram = np.array([[kernel(ta + tb, xa - xb) for tb, xb in points] for ta, xa in points])
    return np.linalg.eigvalsh(gram).min()


free_least, gauss_least = [], []
for _ in range(10):
    points = list(zip(rng.uniform(0.1, 2.0, size=8), rng.uniform(-1.5, 1.5, size=8)))
    free_least.append(least(free, points))
    gauss_least.append(least(gaussian, points))
C.check(FREE, 'gram', 'over ten random sets of eight points at positive times, the Gram matrix K(t_a + t_b, x_a − x_b) '
        'of the free kernel K₀(m√(t² + x²))/2π has no eigenvalue below −10⁻¹², and the Gaussian kernel’s has a '
        'negative one in every set', min(free_least) > -1e-12 and max(gauss_least) < 0, route='second',
        detail=f'free least {min(free_least):.1e}; Gaussian largest least {max(gauss_least):.1e}')


def boost(momentum, velocity):
    g = 1 / np.sqrt(1 - velocity ** 2)
    w = np.sqrt(momentum @ momentum + mass ** 2)
    return np.concatenate([[g * (momentum[0] - velocity * w)], momentum[1:]]), g * (w - velocity * momentum[0])


worst = 0.0
for _ in range(10):
    q, vel, h = rng.normal(size=3), rng.uniform(-0.9, 0.9), 1e-6
    J = np.array([(boost(q + h * e, vel)[0] - boost(q - h * e, vel)[0]) / (2 * h) for e in np.eye(3)]).T
    worst = max(worst, abs(np.linalg.det(J) - boost(q, vel)[1] / np.sqrt(q @ q + mass ** 2)))
C.check(FREE, 'jacobian', 'at ten random momenta and velocities the boost’s Jacobian by central differences is ω′/ω '
        'to 10⁻⁸', worst < 1e-8, route='second', detail=f'largest difference {worst:.1e}')

sys.exit(C.finish())
