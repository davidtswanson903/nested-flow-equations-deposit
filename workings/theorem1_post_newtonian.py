#!/usr/bin/env python3
"""The post-Newtonian limit (proposition.post_newtonian), its static, spherical part: the bend family's member in
isotropic coordinates.

The member, g̃ = dr² + ρ² dΩ² with ρ² = r² − ξm² and U′ = −m/ρ², takes isotropic coordinates at r = s + ξm²/(4s): then
dr/ds = ρ/s, so its rulers e^{2U}(dr² + ρ² dΩ²) are ψ(ds² + s² dΩ²) with ψ = e^{2U} ρ²/s². In w = m/s,
    −g_tt = e^{−2U} = 1 + a1 w + 2β w² + a3 w³ + O(w⁴),      ψ = 1 + 2γ w + (3/2)δ w² + O(w³),
and the series of the member's exact field give, at every ξ,
    a1 = −2,   β = 1,   γ = 1,   δ = (4 − ξ)/3,   a3 = −(8 + ξ)/6,
so at ξ = 1, the member Selection (theorem.selection) selects, δ = 1 and a3 = −3/2. A second way at every ξ, apart
from the exact depth and its series: along the isotropic radius dU/ds = U′(r) dr/ds = −m/(s² − ξm²/4), so
dU/dw = 1/(1 − ξw²/4), whose geometric series integrated term by term gives U = w + ξw³/12 + ξ²w⁵/80 + …; with
ρ/s = 1 − ξw²/4 the clock e^{−2U} and ψ = e^{2U}(1 − ξw²/4)², their exponentials summed as truncated power
series, give the same coefficients.

The coefficients' names are those of the post-Newtonian expansion of a static, spherical field in isotropic
coordinates: β and γ are Eddington and Robertson's parameters, δ and a3 the next order's.

Its step:
  step.post_newtonian.coefficients   the member's coefficients at every ξ, general relativity's at ξ = 1; second
                                     route the depth's series along the isotropic radius, at every ξ

Writes paper/displays/display.*.tex and workings/out/theorem1_post_newtonian.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

COEFF = 'step.post_newtonian.coefficients'

C = Checks('theorem1_post_newtonian', HERE.parent)
xi = sp.Symbol('xi', positive=True)
w, s, m = sp.symbols('w s m', positive=True)
ENDS = (sp.Integer(0), sp.Rational(1, 2), sp.Integer(1))


# ---- the member's field ----------------------------------------------------------------------------------------
def exact_depth(r, m_, xi_):
    """The member's depth, U′ = −m/(r² − ξm²) with U → 0 far away: m/r at ξ = 0, else
    log((r + √ξ m)/(r − √ξ m))/(2√ξ)."""
    if xi_ == 0:
        return m_ / r
    q = sp.sqrt(xi_)
    return sp.log((r + q * m_) / (r - q * m_)) / (2 * q)


def exact_space(r, m_, xi_):
    """The member's space, g̃ = dr² + ρ² dΩ²: returns ρ² = r² − ξm²."""
    return r**2 - xi_ * m_**2


def isotropic_radius(s_, m_, xi_):
    """The member's r at the isotropic radius s, where dr/ds = ρ/s: r = s + ξm²/(4s)."""
    return s_ + xi_ * m_**2 / (4 * s_)


def isotropic(xi_, terms=5):
    """The member at ξ in isotropic coordinates, m = 1 and w = 1/s, as series in w to `terms`: −g_tt = e^{−2U} and
    ψ = e^{2U} ρ² w²."""
    r = isotropic_radius(1 / w, 1, xi_)
    U = exact_depth(r, 1, xi_)
    lapse2 = sp.series(sp.exp(-2 * U), w, 0, terms).removeO()
    psi = sp.series(sp.exp(2 * U) * exact_space(r, 1, xi_) * w**2, w, 0, terms).removeO()
    return sp.expand(lapse2), sp.expand(psi)


def coefficients(lapse2, psi):
    """a1, β, γ, δ and a3 of −g_tt = 1 + a1 w + 2β w² + a3 w³ + … and ψ = 1 + 2γ w + (3/2)δ w² + …"""
    a = sp.series(lapse2, w, 0, 4).removeO()
    b = sp.series(psi, w, 0, 3).removeO()
    return (a.coeff(w, 1), a.coeff(w, 2) / 2, b.coeff(w, 1) / 2, sp.Rational(2, 3) * b.coeff(w, 2), a.coeff(w, 3))


# ---- the stated values; each display is printed from them -------------------------------------------------------
def stated(xi_):
    """a1, β, γ, δ, a3 at ξ, as the step states them."""
    return (sp.Integer(-2), sp.Integer(1), sp.Integer(1), (4 - xi_) / 3, -((8 + xi_) / 6))


# ---- the member's coefficients at every ξ -------------------------------------------------------------------------
r_s = isotropic_radius(s, m, xi)
rho2 = exact_space(r_s, m, xi)
C.check(COEFF, 'isotropic', 'with r = s + ξm²/(4s), (dr/ds)² = ρ²/s², so the rulers e^(2U)(dr² + ρ² dΩ²) are '
        'ψ(ds² + s² dΩ²) with ψ = e^(2U) ρ²/s²', vanishes(sp.diff(r_s, s)**2 - rho2 / s**2, 'rational'))
lapse2, psi = isotropic(xi)
found = coefficients(lapse2, psi)
terms = sum(not vanishes(f - g, 'rational') for f, g in zip(found, stated(xi)))
C.check(COEFF, 'general', 'at every ξ, a1 = −2, β = 1, γ = 1, δ = (4 − ξ)/3 and a3 = −(8 + ξ)/6, from the series of '
        'the member’s exact field', terms == 0, detail=f'terms left {terms}')
values = []
for v in ENDS:
    at = [sp.nsimplify(e.subs(xi, v)) for e in found]
    values += [f'delta {v} {at[3]}', f'cubic {v} {at[4]}']
C.check(COEFF, 'members', 'δ and a3 at ξ = 0, 1/2 and 1, from the series at each',
        all(vanishes(sp.nsimplify(e.subs(xi, v)) - g, 'rational') for v in ENDS
            for e, g in zip(found, stated(v))), detail='; '.join(values))
one = [sp.nsimplify(e.subs(xi, 1)) for e in found]
C.check(COEFF, 'einstein', 'at ξ = 1 β = γ = δ = 1 and a3 = −3/2, general relativity’s values in isotropic coordinates',
        one[1:4] == [1, 1, 1] and one[4] == sp.Rational(-3, 2), detail=f'delta {one[3]}; cubic {one[4]}')

# ---- a second way at every ξ: the depth's series along the isotropic radius, apart from the exact depth ------------
q = sp.Symbol('q', positive=True)                         # the isotropic radius, apart from the first route's s
rad = q + xi * m**2 / (4 * q)                            # r at q
C.check(COEFF, 'radial_rate', 'along the isotropic radius r = q + ξm²/(4q), U′ = −m/(r² − ξm²) and dr/dq give '
        'dU/dq = −m/(q² − ξm²/4), so dU/dw = 1/(1 − ξw²/4) in w = m/q; and r² − ξm² = (q − ξm²/(4q))², so '
        'ρ/q = 1 − ξw²/4',
        vanishes([(-m / (rad**2 - xi * m**2)) * sp.diff(rad, q) + m / (q**2 - xi * m**2 / 4),
                  ((-m / (q**2 - xi * m**2 / 4)) * sp.diff(m / w, w)).subs(q, m / w) - 1 / (1 - xi * w**2 / 4),
                  rad**2 - xi * m**2 - (q - xi * m**2 / (4 * q))**2,
                  ((q - xi * m**2 / (4 * q)) / q).subs(q, m / w) - (1 - xi * w**2 / 4)], 'rational'),
        route='second')
ORDER = 4                                                   # every series below is kept through w⁴


def cut(e):
    """A polynomial in w with its terms above w^ORDER dropped."""
    e = sp.expand(e)
    return sp.Add(*[e.coeff(w, k) * w**k for k in range(ORDER + 1)])


def depth_series():
    """U(w) from dU/dw = 1/(1 − ξw²/4), U(0) = 0: the geometric series Σ (ξw²/4)^k integrated term by term."""
    return cut(sp.Add(*[(xi / 4)**k * w**(2 * k + 1) / (2 * k + 1) for k in range(ORDER)]))


def exponential(e):
    """e^e for a polynomial e in w with no constant term, as the power series Σ e^j/j! cut at w^ORDER."""
    total, term = sp.Integer(1), sp.Integer(1)
    for j in range(1, ORDER + 1):
        term = cut(term * e) / j
        total += term
    return cut(total)


def series_coefficients(clock, rulers):
    """a1, β, γ, δ and a3 of −g_tt = 1 + a1 w + 2β w² + a3 w³ + … and ψ = 1 + 2γ w + (3/2)δ w² + …, from the
    polynomials' coefficients."""
    c, s_ = sp.Poly(clock, w), sp.Poly(rulers, w)
    k = lambda P, n: P.coeff_monomial(w**n)                 # noqa: E731
    return (k(c, 1), k(c, 2) / 2, k(s_, 1) / 2, k(s_, 2) * sp.Rational(2, 3), k(c, 3))


Ud = depth_series()
C.check(COEFF, 'depth_series', 'the depth’s series is U = w + ξw³/12 + O(w⁵), its w² and w⁴ terms zero',
        vanishes(Ud - (w + xi * w**3 / 12), 'rational'), route='second', detail=f'U = {Ud}')
clock = exponential(-2 * Ud)
rulers = cut(exponential(2 * Ud) * (1 - xi * w**2 / 4)**2)
series_values = series_coefficients(clock, rulers)
left = sum(not vanishes(a - b, 'rational') for a, b in zip(series_values, stated(xi)))
C.check(COEFF, 'depth_coefficients', 'from the depth’s series, −g_tt = e^(−2U) and ψ = e^(2U)(1 − ξw²/4)² give a1 = −2, '
        'β = γ = 1, δ = (4 − ξ)/3 and a3 = −(8 + ξ)/6 at every ξ, and at ξ = 0, 1/2 and 1 the first route’s values',
        left == 0 and all(vanishes(a.subs(xi, v) - b.subs(xi, v), 'rational')
                          for v in ENDS for a, b in zip(series_values, found)),
        route='second', detail=f'terms left {left}')
planted = series_coefficients(clock, cut(exponential(2 * Ud)))
caught = sum(not vanishes(a - b, 'rational') for a, b in zip(planted, stated(xi)))
C.check(COEFF, 'depth_plant', 'the route tells a wrong form apart: rulers taken as e^(2U), without the radius’s '
        '(ρ/s)², miss δ', caught > 0, route='second', detail=f'planted terms left {caught}')

# ---- displays ------------------------------------------------------------------------------------------------------
LHS = (r'a_{1}', r'\beta', r'\gamma', r'\delta', r'a_{3}')


def row(vals, keep=range(5)):
    return r', \quad '.join(f'{LHS[i]} = {sp.latex(vals[i], order="none")}' for i in keep)


with sp.evaluate(False):
    general = stated(xi)
C.display('display.post_newtonian.coefficients', COEFF, row(general))
C.display('display.post_newtonian.einstein', COEFF, row(stated(sp.Integer(1)), keep=(3, 4)))

sys.exit(C.finish())
