#!/usr/bin/env python3
"""Mehler's formula, relabeled: the bilinear sum of Hermite's polynomials is the oscillator's kernel.

Mehler (cited.mehler_kernel) states, for |w| < 1, the bilinear generating function of Hermite's polynomials,
    M(ξ, η; w) = Σ_n (w/2)^n H_n(ξ)H_n(η)/n! = (1 − w²)^{−1/2} exp[(2ξηw − (ξ² + η²)w²)/(1 − w²)],
with H_n the physicists' Hermite polynomials, H_{n+1} = 2ξH_n − 2nH_{n−1}. The static pair's working
(workings/two_ends.py) uses the kernel of λ∂_τ = (λ²/2)∂² − V at V = ω²x²/2 in p = e^{ωτ},
    K_τ(x₀, x) = (ωp/(πλ(p² − 1)))^{1/2} exp(−ω((x² + x₀²)(p² + 1) − 4x x₀ p)/(2λ(p² − 1))).
The two are one result under the map w = e^{−ωτ} = 1/p, ξ = x√(ω/λ), η = x₀√(ω/λ):
K_τ = √(ω/(πλ)) w^{1/2} e^{−(ξ² + η²)/2} M(ξ, η; w).

Its step, its checks filed under it:
  step.mehler_kernel.hermite_series  first route: Mehler's sum against its closed form, order by order in w through
                                     w^8, as polynomials in ξ and η; and under the map the closed form times
                                     √(ω/(πλ)) w^{1/2} e^{−(ξ² + η²)/2} is the kernel, prefactor and exponent.
                                     Second route: the spectral sum Σ_n e^{−ω(n+½)τ} φ_n(x)φ_n(x₀) of the
                                     oscillator's normalized eigenfunctions, by Hermite's recurrence in floating
                                     point, against the kernel at sample points and times

Writes workings/out/mehler.json; exits 1 on any failure.
"""
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

SERIES = 'step.mehler_kernel.hermite_series'
ORDER = 8

C = Checks('mehler', HERE.parent)

w, xi, eta = sp.symbols('w xi eta')
x, x0 = sp.symbols('x x0', real=True)
lam, omega, p = sp.symbols('lambda omega p', positive=True)

closed = (1 - w ** 2) ** sp.Rational(-1, 2) * sp.exp((2 * xi * eta * w - (xi ** 2 + eta ** 2) * w ** 2) / (1 - w ** 2))
partial = sp.Add(*[(w / 2) ** n * sp.hermite(n, xi) * sp.hermite(n, eta) / sp.factorial(n) for n in range(ORDER + 1)])
expanded = sp.series(closed, w, 0, ORDER + 1).removeO()
C.check(SERIES, 'orders', f'Mehler’s sum equals its closed form order by order in w through w^{ORDER}, each order a '
        'polynomial identity in ξ and η', vanishes(sp.expand(expanded - partial)))

# The map, w = e^{−ωτ} = 1/p, ξ = x√(ω/λ), η = x₀√(ω/λ), from Mehler's variables to the kernel's.
MAP = {w: 1 / p, xi: x * sp.sqrt(omega / lam), eta: x0 * sp.sqrt(omega / lam)}
square_prefactor = omega * p / (sp.pi * lam * (p ** 2 - 1))                     # two_ends.py's kernel, its square's
exponent = -omega * ((x ** 2 + x0 ** 2) * (p ** 2 + 1) - 4 * x * x0 * p) / (2 * lam * (p ** 2 - 1))  # and its exponent
mapped_square = (omega / (sp.pi * lam) * w / (1 - w ** 2)).subs(MAP)          # (√(ω/πλ) w^{1/2} (1 − w²)^{−1/2})²
mapped_exponent = (-(xi ** 2 + eta ** 2) / 2 + (2 * xi * eta * w - (xi ** 2 + eta ** 2) * w ** 2) / (1 - w ** 2)).subs(MAP)
C.check(SERIES, 'map', 'under w = 1/p, ξ = x√(ω/λ), η = x₀√(ω/λ), √(ω/(πλ)) w^{1/2} e^{−(ξ² + η²)/2} M(ξ, η; w) has '
        'the kernel’s prefactor ωp/(πλ(p² − 1)), squared, and its exponent', vanishes(mapped_square - square_prefactor,
                                                                                         'rational')
        and vanishes(mapped_exponent - exponent, 'rational'))


# ==== second route: the spectral sum in floating point ================================================================
def eigenfunctions(position, count, om, la):
    """φ_n(x) = (ω/(πλ))^{1/4} (2^n n!)^{−1/2} H_n(ξ) e^{−ξ²/2}, ξ = x√(ω/λ), by the normalized recurrence
    φ_{n+1} = √(2/(n+1)) ξ φ_n − √(n/(n+1)) φ_{n−1}."""
    s = position * math.sqrt(om / la)
    phi = [(om / (math.pi * la)) ** 0.25 * math.exp(-s * s / 2)]
    phi.append(math.sqrt(2) * s * phi[0])
    for n in range(1, count - 1):
        phi.append(math.sqrt(2 / (n + 1)) * s * phi[n] - math.sqrt(n / (n + 1)) * phi[n - 1])
    return phi


def kernel(start, end, tau, om, la):
    q = math.exp(om * tau)
    return math.sqrt(om * q / (math.pi * la * (q * q - 1))) * math.exp(
        -om * ((start ** 2 + end ** 2) * (q * q + 1) - 4 * start * end * q) / (2 * la * (q * q - 1)))


worst = 0.0
for om, la in ((1.0, 1.0), (2.0, 0.5), (0.7, 1.3)):
    for tau in (0.3, 0.8, 2.0):
        for a, b in ((0.0, 0.0), (0.4, -1.1), (1.5, 0.9), (-2.0, -0.3)):
            fa, fb = eigenfunctions(a, 200, om, la), eigenfunctions(b, 200, om, la)
            spectral = sum(math.exp(-om * (n + 0.5) * tau) * fa[n] * fb[n] for n in range(200))
            closed_form = kernel(a, b, tau, om, la)
            worst = max(worst, abs(spectral - closed_form) / closed_form)
C.check(SERIES, 'spectral', 'the spectral sum Σ_n e^{−ω(n+½)τ}φ_n(x)φ_n(x₀) of the oscillator’s eigenfunctions, 200 '
        'terms, is the kernel to a relative 10⁻¹⁰ at 36 points, times and frequencies', worst < 1e-10,
        route='second', detail=f'largest relative difference {worst:.1e}')

sys.exit(C.finish())
