#!/usr/bin/env python3
"""The Newtonian limit (lemma.weight_limit): the step's weight e^{−μd}, μ = c/λ, as a series in 1/c, and what it is
normalized.

A step of length ε in τ from x to y = x + Δ, at depth U with g̃ flat, has the length d² = c²ε²e^{−2U} + e^{2U}|Δ|² in
the held form (definition.held_form) at t = −iτ. With V = −c²U held fixed, μd is a series in c^{−2} whose first
three terms are the lemma's.

Its steps, each check filed under one; the quadrature second routes are workings/weight_kernel.py:
  step.weight_limit.expansion    μd = c²ε/λ + |Δ|²/(2λε) + εV/λ + T/c² + O(c^{−4}), with T given explicitly; in
                                 a = λ/(c²ε), b = V/c² and κ = |Δ|²/(λε) the term is b²/(2a) − 3κb/2 − κ²a/8, whose
                                 Gaussian mean is small against one only for λ/c² ≪ ε ≪ λc²/V²; at Δ = 0 the step's
                                 weight is e^{−c²ε/λ}e^{−(ε/λ)c²(e^{V/c²} − 1)} exactly
  step.weight_limit.wiener       at V = 0 the normalized weight is the heat kernel at diffusivity λ/2 to relative order
                                 a at every κ, and its variance per dimension is λε(1 + 5a/2 + 15a²/8 + O(a³)), by the
                                 Gaussian moments of the series in a
  step.weight_limit.feynman_kac  with V constant over the step the series' third term is εV/λ, the Feynman–Kac factor,
                                 and the step's weight integrates to e^{−c²ε/λ}(2πλε)^{3/2}e^{−εV/λ} times
                                 1 + a(15/8 + 9φ/2 − φ²/2) + O(a²) at fixed φ = εV/λ; the steps' factors multiply to
                                 e^{−(1/λ)∫V dτ}
  step.weight_limit.diffusivity  at constant U, d(ε, Δ; U) = d(e^{−U}ε, e^{U}Δ; 0), so the variance per dimension is
                                 e^{−2U} times its value at U = 0 and step e^{−U}ε: the diffusivity is (λ/2)e^{−3U} in
                                 the held form's coordinates (definition.held_form) and λ/2 in proper length and
                                 proper time, not (λ/2)e^{U}; a flow beneath at the local light speed ce^{−2U}
                                 reversing at ae^{−U} per unit t agrees

Writes paper/displays/display.weight_limit.*.tex and workings/out/weight_limit.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

EXPANSION = 'step.weight_limit.expansion'
WIENER = 'step.weight_limit.wiener'
FEYNMAN_KAC = 'step.weight_limit.feynman_kac'
DIFFUSIVITY = 'step.weight_limit.diffusivity'

C = Checks('weight_limit', HERE.parent)

c, lam, eps = sp.symbols('c lambda varepsilon', positive=True)
h = sp.Symbol('h', positive=True)                                  # 1/c
V, U = sp.symbols('V U', real=True)
r = sp.Symbol('r', nonnegative=True)                               # |Δ|
a, kappa = sp.symbols('a kappa', positive=True)                    # a = λ/(c²ε), κ = |Δ|²/(λε)
b, phi = sp.symbols('b phi', real=True)                            # b = V/c², φ = εV/λ
deltas = sp.symbols('Delta_x Delta_y Delta_z', real=True)


def held_metric_value(depth):
    """The held form (definition.held_form) at t = −iτ with g̃ flat, at depth U:
    diag(c²e^{−2U}, e^{2U}, e^{2U}, e^{2U})."""
    return sp.diag(c ** 2 * sp.exp(-2 * depth), *([sp.exp(2 * depth)] * 3))


def step_exponent(step_tau, length, depth):
    """μd for a step of length ε in τ and displacement |Δ| at depth U, μ = c/λ, written as
    (c²ε/λ)e^{−U}(1 + e^{4U}|Δ|²/(c²ε²))^{1/2}, which is (c/λ)(c²ε²e^{−2U} + e^{2U}|Δ|²)^{1/2} for ε, c > 0."""
    return c ** 2 * step_tau / lam * sp.exp(-depth) * sp.sqrt(1 + sp.exp(4 * depth) * length ** 2 / (c ** 2 * step_tau ** 2))


# ==== step.weight_limit.expansion ======================================================================================
step_vector = sp.Matrix([eps, *deltas])
d_squared = sp.expand((step_vector.T * held_metric_value(U) * step_vector)[0])
C.check(EXPANSION, 'length', 'the step (ε, Δ) at depth U has d² = c²ε²e^{−2U} + e^{2U}|Δ|² in the held form at t = −iτ with '
        'g̃ flat', sp.simplify(d_squared - (c ** 2 * eps ** 2 * sp.exp(-2 * U)
                                           + sp.exp(2 * U) * sum(x ** 2 for x in deltas))) == 0)

exponent = step_exponent(eps, r, U)
direct = c / lam * sp.sqrt(c ** 2 * eps ** 2 * sp.exp(-2 * U) + sp.exp(2 * U) * r ** 2)
C.check(EXPANSION, 'factored', 'μd = (c/λ)d is (c²ε/λ)e^{−U}(1 + e^{4U}|Δ|²/c²ε²)^{1/2}, both positive with equal squares',
        sp.simplify(sp.expand(exponent ** 2 - direct ** 2)) == 0)

# c = 1/h and U = −V/c² = −Vh²: μd is a series in h² at fixed ε, Δ, V
in_h = exponent.subs(U, -V / c ** 2).subs(c, 1 / h)
series_h = sp.expand(sp.series(in_h, h, 0, 4).removeO())
leading = [sp.simplify(series_h.coeff(h, k)) for k in (-2, 0)]
correction = sp.simplify(series_h.coeff(h, 2))                     # the coefficient of c^{−2}
C.check(EXPANSION, 'leading', 'μd = c²ε/λ + |Δ|²/(2λε) + εV/λ + O(c⁻²) at fixed ε, Δ and V = −c²U, the lemma’s three '
        'factors', sp.simplify(leading[0] - eps / lam) == 0
        and sp.simplify(leading[1] - (r ** 2 / (2 * lam * eps) + eps * V / lam)) == 0
        and sp.expand(series_h - leading[0] / h ** 2 - leading[1] - correction * h ** 2) == 0)

stated_correction = (eps * V ** 2 / 2 - 3 * V * r ** 2 / (2 * eps) - r ** 4 / (8 * eps ** 3)) / lam
C.check(EXPANSION, 'correction', 'the c⁻² term of μd is (1/λ)(εV²/2 − 3V|Δ|²/(2ε) − |Δ|⁴/(8ε³))',
        sp.simplify(correction - stated_correction) == 0, detail=str(sp.factor(correction)))

length_h = (exponent * lam / c).subs(U, -V / c ** 2).subs(c, 1 / h)
length_series = sp.expand(sp.series(length_h, h, 0, 3).removeO())
C.check(EXPANSION, 'tab_line', 'd = cε + |Δ|²/(2cε) − cUε + O(c⁻³), the length’s own series, with −cUε = εV/c',
        sp.simplify(length_series - (eps / h + h * (r ** 2 / (2 * eps) + eps * V))) == 0)

# the dimensionless form: V = bc², |Δ|² = κλε, ε = λ/(c²a)
dimensionless = sp.simplify((correction / c ** 2).subs(V, b * c ** 2).subs(r, sp.sqrt(kappa * lam * eps))
                            .subs(eps, lam / (c ** 2 * a)))
term = b ** 2 / (2 * a) - 3 * kappa * b / 2 - kappa ** 2 * a / 8
C.check(EXPANSION, 'dimensionless', 'in a = λ/(c²ε), b = V/c² and κ = |Δ|²/(λε) the c⁻² term is b²/(2a) − 3κb/2 − κ²a/8',
        sp.simplify(dimensionless - term) == 0)

s = sp.Symbol('s', positive=True)
_norm = sp.integrate(s ** 2 * sp.exp(-s ** 2 / 2), (s, 0, sp.oo))


def kappa_moment(k):
    """⟨κ^k⟩ in three dimensions under e^{−κ/2}, κ = s²: the radial measure s²ds."""
    return sp.simplify(sp.integrate(s ** (2 * k + 2) * sp.exp(-s ** 2 / 2), (s, 0, sp.oo)) / _norm)


def gaussian_mean(expr):
    """The mean of a polynomial in κ under the heat kernel e^{−|Δ|²/(2λε)} over Δ in three dimensions."""
    poly = sp.Poly(sp.expand(expr), kappa)
    return sp.expand(sum(coef * kappa_moment(m[0]) for m, coef in poly.terms()))


moments = [kappa_moment(k) for k in (1, 2, 3)]
mean_term = gaussian_mean(term)
C.check(EXPANSION, 'mean', 'at diffusive steps the term’s mean is b²/(2a) − 9b/2 − 15a/8, from ⟨κ⟩, ⟨κ²⟩, ⟨κ³⟩ = 3, 15, 105',
        moments == [3, 15, 105] and sp.simplify(mean_term - (b ** 2 / (2 * a) - 9 * b / 2 - 15 * a / 8)) == 0,
        detail=f'mean {mean_term}')

q = sp.Symbol('q', positive=True)                                  # q = a/b² = λc²/(εV²)
at_zero = mean_term.subs(b, 0)
weak = sp.limit(mean_term.subs(a, q * b ** 2), b, 0)
C.check(EXPANSION, 'range', 'the mean is small against one only for λ/c² ≪ ε ≪ λc²/V²: at V = 0 it is −15a/8, vanishing as '
        'a → 0 and of order one at the Compton time a = 1; at a = qb² in the weak field it tends to 1/(2q), '
        'q = λc²/(εV²), so it is small only for ε ≪ λc²/V², and at fixed b it grows without bound as a → 0',
        sp.limit(at_zero, a, 0) == 0 and abs(at_zero.subs(a, 1)) > 1 and sp.simplify(weak - 1 / (2 * q)) == 0
        and sp.limit(mean_term.subs(b, sp.Rational(1, 10)), a, 0, '+') == sp.oo, detail=f'weak field {weak}')

fixed_step = sp.limit(correction * h ** 2, h, 0)
fixed_phi = sp.simplify(mean_term.subs(b, phi * a))
C.check(EXPANSION, 'limits', 'the term vanishes as c → ∞ at every fixed step, and at fixed φ = εV/λ its mean is '
        'a(φ²/2 − 9φ/2 − 15/8), vanishing as λ/(c²ε)', fixed_step == 0
        and sp.simplify(fixed_phi - a * (phi ** 2 / 2 - 9 * phi / 2 - sp.Rational(15, 8))) == 0)

rest = sp.simplify(exponent.subs(r, 0).subs(U, -V / c ** 2))
C.check(EXPANSION, 'rest_factor', 'at Δ = 0 the step’s weight is e^{−c²ε/λ}e^{−(ε/λ)c²(e^{V/c²} − 1)} exactly: the V² term '
        'is the Feynman–Kac factor’s own next order, V becoming c²(e^{V/c²} − 1) = V + V²/(2c²) + …',
        sp.simplify(rest - (c ** 2 * eps / lam + eps / lam * c ** 2 * (sp.exp(V / c ** 2) - 1))) == 0
        and sp.expand(sp.series((sp.exp(V * h ** 2) - 1) / h ** 2, h, 0, 4).removeO().subs(h, 1 / c))
        == sp.expand(V + V ** 2 / (2 * c ** 2)))

# ==== step.weight_limit.wiener =========================================================================================
free_exponent = (step_exponent(eps, r, 0) - c ** 2 * eps / lam).subs(r, sp.sqrt(kappa * lam * eps)) \
    .subs(eps, lam / (c ** 2 * a))
free_stated = (sp.sqrt(1 + a * kappa) - 1) / a
C.check(WIENER, 'exponent', 'at V = 0, μd − c²ε/λ = ((1 + aκ)^{1/2} − 1)/a, the series in a at fixed κ',
        sp.simplify(free_exponent - free_stated) == 0)

ORDER = 3
free_weight = sp.expand(sp.series(sp.exp(-(free_stated - kappa / 2)), a, 0, ORDER).removeO())
C.check(WIENER, 'weight', 'e^{−μd} = e^{−c²ε/λ}e^{−κ/2}(1 + aκ²/8 + a²(κ⁴/128 − κ³/16) + O(a³))',
        sp.expand(free_weight - (1 + a * kappa ** 2 / 8 + a ** 2 * (kappa ** 4 / 128 - kappa ** 3 / 16))) == 0)

normalized = sp.expand(sp.series(free_weight / gaussian_mean(free_weight), a, 0, 2).removeO())
C.check(WIENER, 'normalized', 'normalized over Δ the weight is the heat kernel at λ/2 times 1 + a(κ²/8 − 15/8) + O(a²), '
        'within relative order λ/(c²ε) at every κ', sp.expand(normalized - 1 - a * (kappa ** 2 / 8 - sp.Rational(15, 8))) == 0)

xs = sp.symbols('x y z', real=True)
heat = (2 * sp.pi * lam * eps) ** sp.Rational(-3, 2) * sp.exp(-sum(x ** 2 for x in xs) / (2 * lam * eps))
heat_variance = sp.integrate(sp.integrate(sp.integrate(xs[0] ** 2 * heat, (xs[0], -sp.oo, sp.oo)), (xs[1], -sp.oo, sp.oo)),
                             (xs[2], -sp.oo, sp.oo))
C.check(WIENER, 'heat_kernel', '(2πλε)^{−3/2}e^{−|Δ|²/(2λε)} solves ∂_εG = (λ/2)∇²G and has variance λε = 2(λ/2)ε per '
        'dimension: the heat kernel at diffusivity λ/2',
        sp.simplify(sp.diff(heat, eps) - lam / 2 * sum(sp.diff(heat, x, 2) for x in xs)) == 0
        and sp.simplify(heat_variance - lam * eps) == 0)

variance_ratio = sp.expand(sp.series(gaussian_mean(kappa * free_weight) / (3 * gaussian_mean(free_weight)), a, 0, ORDER)
                           .removeO())
first, second = variance_ratio.coeff(a, 1), variance_ratio.coeff(a, 2)
C.check(WIENER, 'variance', 'the normalized weight’s variance per dimension is λε(1 + 5a/2 + 15a²/8 + O(a³)), a = λ/(c²ε): '
        'its relative difference from λε falls as λ/(c²ε)', variance_ratio.coeff(a, 0) == 1
        and first == sp.Rational(5, 2) and second == sp.Rational(15, 8), detail=f'coefficients {first}; {second}')

# ==== step.weight_limit.feynman_kac ====================================================================================
held_exponent = (step_exponent(eps, r, U) - c ** 2 * eps / lam).subs(U, -phi * a) \
    .subs(r, sp.sqrt(kappa * lam * eps)).subs(eps, lam / (c ** 2 * a))
held_stated = (sp.exp(phi * a) * sp.sqrt(1 + sp.exp(-4 * phi * a) * a * kappa) - 1) / a
C.check(FEYNMAN_KAC, 'exponent', 'at constant U = −φa, μd − c²ε/λ = (e^{φa}(1 + e^{−4φa}aκ)^{1/2} − 1)/a',
        sp.simplify(held_exponent - held_stated) == 0)

held_series = sp.expand(sp.series(held_stated, a, 0, 2).removeO())
C.check(FEYNMAN_KAC, 'factor', 'its series is φ + κ/2 + a(φ²/2 − 3φκ/2 − κ²/8) + O(a²): beyond the heat kernel’s κ/2 the '
        'step carries φ = εV/λ, the Feynman–Kac factor e^{−εV/λ}',
        sp.expand(held_series - phi - kappa / 2 - a * (phi ** 2 / 2 - 3 * phi * kappa / 2 - kappa ** 2 / 8)) == 0)

held_weight = sp.expand(sp.series(sp.exp(-(held_stated - phi - kappa / 2)), a, 0, 2).removeO())
normalization = sp.expand(gaussian_mean(held_weight))
gaussian_total = sp.integrate(4 * sp.pi * r ** 2 * sp.exp(-r ** 2 / (2 * lam * eps)), (r, 0, sp.oo))
coefficient = sp.expand((normalization - 1) / a)
C.check(FEYNMAN_KAC, 'normalization', 'the step’s weight integrates over Δ to e^{−c²ε/λ}(2πλε)^{3/2}e^{−εV/λ}'
        '(1 + a(15/8 + 9φ/2 − φ²/2) + O(a²)), so at fixed φ its departure falls as λ/(c²ε)',
        sp.simplify(gaussian_total - (2 * sp.pi * lam * eps) ** sp.Rational(3, 2)) == 0
        and sp.expand(coefficient - (sp.Rational(15, 8) + 9 * phi / 2 - phi ** 2 / 2)) == 0, detail=f'coefficient {coefficient}')

T_total, N, k = sp.symbols('T N k', positive=True)
riemann = sp.summation((T_total / N) * (k * T_total / N) ** 2, (k, 1, N))
C.check(FEYNMAN_KAC, 'product', 'over a history of N steps the factors multiply to e^{−(1/λ)Σ εV}, whose limit is '
        'e^{−(1/λ)∫V dτ}: for V = τ² on [0, T] the sum tends to T³/3',
        sp.limit(riemann, N, sp.oo) == sp.integrate(sp.Symbol('tau') ** 2, (sp.Symbol('tau'), 0, T_total)))

# ==== step.weight_limit.diffusivity ====================================================================================
d2 = sp.Lambda((sp.Symbol('e'), sp.Symbol('x'), sp.Symbol('u')),
               c ** 2 * sp.Symbol('e') ** 2 * sp.exp(-2 * sp.Symbol('u')) + sp.exp(2 * sp.Symbol('u')) * sp.Symbol('x') ** 2)
C.check(DIFFUSIVITY, 'scaling', 'd(ε, Δ; U)² = d(e^{−U}ε, e^{U}Δ; 0)²: at constant U the step is one at U = 0 of proper time '
        'e^{−U}ε and proper displacement e^{U}Δ', sp.simplify(d2(eps, r, U) - d2(sp.exp(-U) * eps, sp.exp(U) * r, 0)) == 0)

changed = []
for power in (2, 4):
    moved = sp.exp(-step_exponent(eps, sp.exp(-U) * s, U)) * (sp.exp(-U) * s) ** power * sp.exp(-U)
    still = sp.exp(-(power + 1) * U) * sp.exp(-step_exponent(sp.exp(-U) * eps, s, 0)) * s ** power
    changed.append(sp.simplify(moved / still))
C.check(DIFFUSIVITY, 'change_of_variables', 'with |Δ| = e^{−U}s the integrands of Z and of ∫|Δ|² become e^{−3U} and e^{−5U} '
        'times those at U = 0 and step e^{−U}ε, so the variance per dimension is e^{−2U} times its value there',
        changed == [1, 1])

rho = variance_ratio                                               # the variance over λε at U = 0, in a = λ/(c²ε)
coordinate = sp.limit(sp.exp(-2 * U) * lam * sp.exp(-U) * rho.subs(a, a * sp.exp(U)) / 2, a, 0)
proper = sp.limit(sp.exp(2 * U) * sp.exp(-2 * U) * lam * sp.exp(-U) * eps * rho.subs(a, a * sp.exp(U))
                  / (2 * sp.exp(-U) * eps), a, 0)
C.check(DIFFUSIVITY, 'coordinates', 'above the Compton time the diffusivity is Var/(2ε) = (λ/2)e^{−3U} in the held form’s '
        'coordinates', sp.simplify(coordinate - lam * sp.exp(-3 * U) / 2) == 0, detail=f'D = {coordinate}')
C.check(DIFFUSIVITY, 'proper', 'and λ/2 in proper length e^{U}|Δ| and proper time e^{−U}ε',
        sp.simplify(proper - lam / 2) == 0)
C.check(DIFFUSIVITY, 'not_e_U', '(λ/2)e^{−3U} is not (λ/2)e^{U}: their ratio is e^{−4U}, one only at U = 0',
        sp.simplify(coordinate / (lam * sp.exp(U) / 2) - sp.exp(-4 * U)) == 0
        and sp.solve(sp.Eq(sp.exp(-4 * U), 1), U) == [0])

speed = sp.Symbol('v', positive=True)
light = [v_ for v_ in sp.solve(sp.Eq(-sp.exp(-2 * U) * c ** 2 + sp.exp(2 * U) * speed ** 2, 0), speed)]
reversal = c ** 2 / lam                                            # mc²/ħ per unit proper time
telegraph = light[0] ** 2 / (2 * reversal * sp.exp(-U))            # D = c²/2a at the local speed and rate
C.check(DIFFUSIVITY, 'flow_beneath', 'a flow beneath at the local light speed ce^{−2U} of the held form, reversing at '
        'ae^{−U} per unit t with a = c²/λ, diffuses at (λ/2)e^{−3U}, the telegraph’s c²/2a in these coordinates',
        len(light) == 1 and sp.simplify(light[0] - c * sp.exp(-2 * U)) == 0
        and sp.simplify(telegraph - coordinate) == 0)

held_variance = sp.expand(sp.series(gaussian_mean(kappa * held_weight) / (3 * gaussian_mean(held_weight)), a, 0, 2)
                          .removeO())
scaled = sp.expand(sp.series((sp.exp(-3 * U) * rho.subs(a, a * sp.exp(U))).subs(U, -phi * a), a, 0, 2).removeO())
C.check(DIFFUSIVITY, 'series', 'at fixed φ the Feynman–Kac series’ variance λε(1 + a(5/2 + 3φ)) is e^{−3U} times the '
        'variance at U = 0 and step e^{−U}ε, to order a', sp.expand(held_variance - scaled) == 0
        and sp.expand(held_variance - 1 - a * (sp.Rational(5, 2) + 3 * phi)) == 0)

# ---- displays ---------------------------------------------------------------------------------------------------------
Dabs = sp.Symbol(r'|\Delta|')
lam_term = sp.expand(lam * stated_correction.subs(r, Dabs))
C.display('display.weight_limit.correction', EXPANSION,
          r'\frac{1}{\lambda}\left(' + sp.latex(lam_term, order='rev-lex') + r'\right) + O(c^{-2})',
          lhs=r'c^{2}\left(\mu d - \frac{c^{2}\varepsilon}{\lambda} - \frac{|\Delta|^{2}}{2\lambda\varepsilon} '
              r'- \frac{\varepsilon V}{\lambda}\right)')
compton = lam / (c ** 2 * eps)
C.display('display.weight_limit.variance', WIENER,
          r'\lambda\varepsilon\left(1 + ' + sp.latex(first * compton) + ' + ' + sp.latex(second * compton ** 2)
          + r' + O(c^{-6})\right)', lhs=r'\frac{\langle|\Delta|^{2}\rangle}{3}')
C.display('display.weight_limit.normalization', FEYNMAN_KAC,
          r'e^{-c^{2}\varepsilon/\lambda}\,(2\pi\lambda\varepsilon)^{3/2}\,e^{-\varepsilon V/\lambda}\left(1 + '
          r'\frac{\lambda}{c^{2}\varepsilon}\left(' + sp.latex(coefficient.subs(phi, eps * V / lam), order='rev-lex')
          + r'\right) + O(c^{-4})\right)', lhs=r'\int e^{-\mu d}\,d^{3}\Delta')
C.display('display.weight_limit.diffusivity', DIFFUSIVITY, sp.latex(coordinate), lhs='D')

sys.exit(C.finish())
