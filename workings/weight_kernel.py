#!/usr/bin/env python3
"""The Newtonian limit (lemma.weight_limit) by quadrature: the step's weight e^{−μd} integrated over the step's
displacement, apart from the series of workings/weight_limit.py, whose code it does not use.

Units c = λ = 1, so μ = 1, the Compton time λ/c² is 1, a step's ε counts Compton times, and V = −U. A step of length ε
in τ at constant depth U has d = (ε²e^{−2U} + e^{2U}r²)^{1/2}, r = |Δ|, and its weight is integrated over Δ in three
dimensions along r with mpmath's quadrature, the factor e^{−εe^{−U}} taken out first: d − εe^{−U} = e^{2U}r²/(d + εe^{−U}).

A third route, used as one: the integrals in closed form. With r = εe^{−2U} sinh t, the integral representation
K_ν(z) = π^{1/2}(z/2)^ν/Γ(ν + 1/2) ∫₀^∞ e^{−z cosh t} sinh^{2ν}t dt (DLMF 10.32.8) and the recurrence
d/dz(z^{−ν}K_ν) = −z^{−ν}K_{ν+1} (DLMF 10.29.4) give Z = 4πε²e^{−5U}K₂(εe^{−U}) and the variance per dimension
εe^{−3U}K₃(εe^{−U})/K₂(εe^{−U}); the large-argument expansion K_ν(z) ~ (π/2z)^{1/2}e^{−z}Σ a_k(ν)z^{−k},
a_k(ν) = Π_{j ≤ k}(4ν² − (2j − 1)²)/(k!8^k) (DLMF 10.40.2), gives the coefficients the quadrature tends to.

Its checks, each filed as a second route under one of weight_limit.py's steps:
  step.weight_limit.expansion    μd evaluated exactly at growing c: c² times its difference from the first three terms
                                 converges at rate c^{−2} to (1/λ)(εV²/2 − 3V|Δ|²/(2ε) − |Δ|⁴/(8ε³)); at fixed c and V
                                 the step's normalization departs from the lemma's by e^{−εV²/(2λc²)} for long steps
  step.weight_limit.wiener       the variance per dimension at steps from one to ten thousand Compton times: its relative
                                 difference from λε falls as λ/(c²ε), with the Bessel coefficients' limit
  step.weight_limit.feynman_kac  the step's normalization at fixed εV/λ, of either sign and zero, departing from
                                 e^{−c²ε/λ}(2πλε)^{3/2}e^{−εV/λ} by a relative amount falling as λ/(c²ε)
  step.weight_limit.diffusivity  the variance at two constant depths of opposite sign, tending to e^{−3U}λε and not to
                                 e^{U}λε, and in proper units equal to the variance at U = 0 at the proper step

Writes workings/out/weight_kernel.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

EXPANSION = 'step.weight_limit.expansion'
WIENER = 'step.weight_limit.wiener'
FEYNMAN_KAC = 'step.weight_limit.feynman_kac'
DIFFUSIVITY = 'step.weight_limit.diffusivity'

C = Checks('weight_kernel', HERE.parent)
mp.mp.dps = 40
STEPS = [1, 10, 100, 1000, 10000]                                  # ε in Compton times


def integrated(step, depth):
    """(Z e^{εe^{−U}}, variance per dimension) of e^{−d} over Δ in three dimensions, by radial quadrature."""
    step, depth = mp.mpf(step), mp.mpf(depth)
    rest = step * mp.e ** (-depth)
    width = mp.sqrt(step * mp.e ** (-3 * depth))

    def kernel(radius):
        d = mp.sqrt(step ** 2 * mp.e ** (-2 * depth) + mp.e ** (2 * depth) * radius ** 2)
        return mp.e ** (-(mp.e ** (2 * depth) * radius ** 2) / (d + rest))
    cuts = [0] + [k * width for k in (1, 3, 6, 10, 20, 40)] + [mp.inf]
    zeroth = mp.quad(lambda x: kernel(x) * 4 * mp.pi * x ** 2, cuts)
    second = mp.quad(lambda x: kernel(x) * 4 * mp.pi * x ** 4, cuts)
    return zeroth, second / (3 * zeroth)


def closed_form(step, depth):
    """(Z e^{εe^{−U}}, variance per dimension) from DLMF 10.32.8 and 10.29.4: Z = 4πε²e^{−5U}K₂(εe^{−U}), the
    variance εe^{−3U}K₃/K₂ at εe^{−U}."""
    step, depth = mp.mpf(step), mp.mpf(depth)
    z = step * mp.e ** (-depth)
    total = 4 * mp.pi * step ** 2 * mp.e ** (-5 * depth) * mp.besselk(2, z) * mp.e ** z
    return total, step * mp.e ** (-3 * depth) * mp.besselk(3, z) / mp.besselk(2, z)


def large_argument(order, nu, x):
    """K_ν(z)(2z/π)^{1/2}e^{z} to the given order in x = 1/z (DLMF 10.40.2)."""
    total, term = sp.Integer(1), sp.Integer(1)
    for k in range(1, order + 1):
        term = term * (4 * nu ** 2 - (2 * k - 1) ** 2) / (8 * k)
        total += term * x ** k
    return total


x = sp.Symbol('x', positive=True)                                  # 1/ε, in Compton times
varphi = sp.Symbol('varphi', real=True)

# ==== expansion: μd at growing c, and the step's normalization for long steps =========================================
mp.mp.dps = 60
step_, shift_, potential_ = mp.mpf(2), mp.mpf(1), mp.mpf(1) / 3     # ε, |Δ|, V with λ = 1


def scaled_remainder(light):
    """c²(μd − c²ε − |Δ|²/(2ε) − εV), μ = c, d² = c²ε²e^{2V/c²} + e^{−2V/c²}|Δ|²."""
    d = mp.sqrt(light ** 2 * step_ ** 2 * mp.e ** (2 * potential_ / light ** 2)
                + mp.e ** (-2 * potential_ / light ** 2) * shift_ ** 2)
    return light ** 2 * (light * d - light ** 2 * step_ - shift_ ** 2 / (2 * step_) - step_ * potential_)


values = [scaled_remainder(mp.mpf(10) * 2 ** k) for k in range(7)]
ratios = [(values[k] - values[k + 1]) / (values[k + 1] - values[k + 2]) for k in range(len(values) - 2)]
limit = (4 * values[-1] - values[-2]) / 3
expected = step_ * potential_ ** 2 / 2 - 3 * potential_ * shift_ ** 2 / (2 * step_) - shift_ ** 4 / (8 * step_ ** 3)
C.check(EXPANSION, 'converges', 'evaluated exactly at c = 10·2^k, c² times μd’s difference from its first three terms '
        'converges at rate c⁻² (successive differences shrinking fourfold) to εV²/2 − 3V|Δ|²/(2ε) − |Δ|⁴/(8ε³) at '
        'ε = 2, |Δ| = 1, V = 1/3, λ = 1', all(mp.mpf('3.9') < q_ < mp.mpf('4.1') for q_ in ratios[-3:])
        and abs(limit - expected) < mp.mpf('1e-9'), route='second',
        detail=f'limit {mp.nstr(limit, 12)}; stated {mp.nstr(expected, 12)}; last ratio {mp.nstr(ratios[-1], 6)}')
mp.mp.dps = 40

depth_weak = -mp.mpf(1) / 100                                      # V = 1/100 in units of c²
logs = {}
for step in (100, 10 ** 6):
    total, _ = integrated(step, depth_weak)
    logs[step] = (mp.log(total) - step * mp.e ** (-depth_weak) + step + step * (-depth_weak)
                  - mp.mpf(3) / 2 * mp.log(2 * mp.pi * step))
long_ratio = logs[10 ** 6] / (-(10 ** 6) * depth_weak ** 2 / 2)
C.check(EXPANSION, 'upper_end', 'at fixed c and V = c²/100 the step’s normalization agrees with '
        'e^{−c²ε/λ}(2πλε)^{3/2}e^{−εV/λ} within a tenth in its logarithm at ε = 100λ/c², and departs from it by '
        'e^{−εV²/(2λc²)} at ε = 10⁶λ/c², beyond λc²/V²', abs(logs[100]) < mp.mpf('0.1') and abs(logs[10 ** 6]) > 1
        and mp.mpf('0.9') < long_ratio < mp.mpf('1.1'), route='second',
        detail=f'log departure {mp.nstr(logs[100], 6)} at 100; {mp.nstr(logs[10 ** 6], 8)} at 10^6')

# ==== wiener: the variance at V = 0 =====================================================================================
spread = {m: integrated(m, 0) for m in STEPS}
closed = {m: closed_form(m, 0) for m in STEPS}
agreement = max(max(abs(spread[m][i] / closed[m][i] - 1) for i in (0, 1)) for m in STEPS)
C.check(WIENER, 'closed_form', 'a third route: the quadrature’s normalization and variance agree with the Bessel closed '
        'forms (DLMF 10.32.8, 10.29.4) within 10⁻²⁵ at every step', agreement < mp.mpf('1e-25'), route='second',
        detail=f'largest relative difference {mp.nstr(agreement, 3)}')

relative = {m: spread[m][1] / m - 1 for m in STEPS}
ratio_coefficients = sp.series(large_argument(4, 3, x) / large_argument(4, 2, x), x, 0, 3).removeO()
one, two = ratio_coefficients.coeff(x, 1), ratio_coefficients.coeff(x, 2)
scaled = {m: m * relative[m] for m in STEPS}
C.check(WIENER, 'falls', 'the relative difference of the variance from λε falls as λ/(c²ε): tenfold per decade, ε times it '
        'tending to the Bessel coefficient a₁(3) − a₁(2) and the next order to its own',
        mp.mpf('9.9') < relative[1000] / relative[10000] < mp.mpf('10.1')
        and abs(scaled[10000] - mp.mpf(one.p) / one.q) < mp.mpf('1e-3')
        and abs((scaled[10000] - mp.mpf(one.p) / one.q) * 10000 - mp.mpf(two.p) / two.q) < mp.mpf('1e-2'),
        route='second', detail='; '.join(f'ε·difference {mp.nstr(scaled[m], 8)} at {m}' for m in STEPS)
        + f'; coefficients {one}, {two}')

C.check(WIENER, 'compton', 'at the Compton time ε = λ/c² the variance is several times λε: the limit holds only above it',
        relative[1] > 1, route='second', detail=f'variance over λε {mp.nstr(spread[1][1], 6)} at 1')

# ==== feynman_kac: the normalization at fixed εV/λ ======================================================================
normalization_series = sp.series(sp.exp(9 * varphi * x / 2) * sp.exp(-(sp.exp(varphi * x) - 1 - varphi * x) / x)
                                 * large_argument(2, 2, x * sp.exp(-varphi * x)), x, 0, 2).removeO()
fixed = {}
worst = mp.mpf(0)
for strength in (0, sp.Rational(1, 2), sp.Rational(-1, 2)):
    coefficient = sp.nsimplify(sp.expand(normalization_series.coeff(x, 1)).subs(varphi, strength))
    departures = {}
    for m in (100, 1000, 10000):
        depth = -mp.mpf(strength.p) / strength.q / m if strength else mp.mpf(0)
        total, _ = integrated(m, depth)
        total_closed, _ = closed_form(m, depth)
        worst = max(worst, abs(total / total_closed - 1))
        departures[m] = (total * mp.exp(-m * mp.e ** (-depth) + m + m * (-depth))
                         / (2 * mp.pi * m) ** mp.mpf(1.5) - 1)
    extrapolated = (10 * 10000 * departures[10000] - 1000 * departures[1000]) / 9
    fixed[strength] = (coefficient, departures, extrapolated)
C.check(FEYNMAN_KAC, 'closed_form', 'a third route: the normalization by quadrature agrees with 4πε²e^{−5U}K₂(εe^{−U}) '
        'within 10⁻²⁵ at every step and depth', worst < mp.mpf('1e-25'), route='second',
        detail=f'largest relative difference {mp.nstr(worst, 3)}')
C.check(FEYNMAN_KAC, 'falls', 'at fixed φ = εV/λ of either sign and zero the normalization’s relative departure from '
        'e^{−c²ε/λ}(2πλε)^{3/2}e^{−εV/λ} falls as λ/(c²ε), tenfold per decade, ε times it tending to the coefficient '
        'of the Bessel functions’ large-argument expansion',
        all(mp.mpf('9.5') < f[1][1000] / f[1][10000] < mp.mpf('10.5')
            and abs(f[2] - mp.mpf(f[0].p) / f[0].q) < mp.mpf('1e-3') for f in fixed.values()), route='second',
        detail='; '.join(f'φ = {k}: ε·departure {mp.nstr(10000 * f[1][10000], 8)} at 10000, coefficient {f[0]}'
                         for k, f in fixed.items()))

# ==== diffusivity: constant depths of opposite sign ====================================================================
coordinate, proper, other = {}, mp.mpf(0), {}
for depth in (-mp.mpf(3) / 10, mp.mpf(1) / 5):
    held = {m: integrated(m, depth)[1] for m in (100, 10000)}
    coordinate[depth] = {m: held[m] / (mp.e ** (-3 * depth) * m) - 1 for m in held}
    other[depth] = held[10000] / (mp.e ** depth * 10000) - 1
    for m in held:
        proper_step = mp.e ** (-depth) * m
        proper = max(proper, abs(mp.e ** (2 * depth) * held[m] / proper_step
                                 - integrated(proper_step, 0)[1] / proper_step))
C.check(DIFFUSIVITY, 'coordinates', 'at constant U = −3/10 and 1/5 the variance over e^{−3U}λε tends to one as λ/(c²ε), '
        'hundredfold over two decades', all(mp.mpf(98) < v[100] / v[10000] < mp.mpf(103) and abs(v[10000]) < mp.mpf('1e-3')
                                            for v in coordinate.values()), route='second',
        detail='; '.join(f'U = {mp.nstr(k, 2)}: {mp.nstr(v[100], 6)} at 100, {mp.nstr(v[10000], 6)} at 10000'
                         for k, v in coordinate.items()))
C.check(DIFFUSIVITY, 'proper', 'in proper length and proper time the variance per unit proper time is the one at U = 0 '
        'at the proper step e^{−U}ε, by two separate quadratures, within 10⁻²⁵', proper < mp.mpf('1e-25'),
        route='second', detail=f'largest difference {mp.nstr(proper, 3)}')
C.check(DIFFUSIVITY, 'not_e_U', 'the variance over e^{U}λε stays away from one at both depths',
        all(abs(v) > mp.mpf('0.5') for v in other.values()), route='second',
        detail='; '.join(f'U = {mp.nstr(k, 2)}: {mp.nstr(v, 6)}' for k, v in other.items()))

sys.exit(C.finish())
