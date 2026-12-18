#!/usr/bin/env python3
"""The static pair's part 4 by direct differentiation: each end's heat equation put in for its time derivative, in one
dimension and then component by component in three, apart from workings/drifts.py, whose code it does not use.

The ends obey ∂_τη = −(λ/2)∇²η + (V/λ)η and ∂_τη* = (λ/2)∇²η* − (V/λ)η*, the static pair divided by λ; every time
derivative of an end, and every space derivative of one, is replaced by the same derivatives of its equation's right
side before anything is simplified.

Its checks, each filed as a second route:
  step.static_pair.drifts         n = ηη* obeys ∂_τn + ∇·(nb₊) − (λ/2)∇²n = 0 with b₊ = λ∇η/η and
                                  ∂_τn + ∇·(nb₋) + (λ/2)∇²n = 0 with b₋ = −λ∇η*/η*; half their difference is
                                  (λ/2)∇n/n and half their sum (λ/2)(∇η/η − ∇η*/η*)
  step.static_pair.euclidean_law  ∂_τb₊ + (b₊·∇)b₊ + (λ/2)∇²b₊ and ∂_τb₋ + (b₋·∇)b₋ − (λ/2)∇²b₋ are ∇V
  step.static_pair.drag           in one dimension with V = x⁴ and the drift −μV′, the density e^{−μV/λ}φ makes φ obey the
                                  pair with V_μ = (μ²/2)V′² − (λμ/2)V″, and the two-ended drift's acceleration is V_μ′,
                                  not V′

Writes workings/out/drifts_direct.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

DRIFTS = 'step.static_pair.drifts'
LAW = 'step.static_pair.euclidean_law'
DRAG = 'step.static_pair.drag'

C = Checks('drifts_direct', HERE.parent)

lam, mu = sp.symbols('lambda mu', positive=True)
tau = sp.Symbol('tau', real=True)


def put_in(expr, end, rate):
    """Replace each derivative of `end` taken once in τ by the same space derivatives of `rate`."""
    def swap(d):
        rest = [v for v, k in d.variable_count for _ in range(k) if v != tau]
        return sp.diff(rate, *rest) if rest else rate
    return expr.replace(lambda e: isinstance(e, sp.Derivative) and e.expr == end
                        and sum(k for v, k in e.variable_count if v == tau) == 1, swap)


def vanishes(expr):
    return sp.simplify(sp.together(sp.expand(expr))) == 0


def setting(coordinates):
    """The two ends, the potential and the ends' time derivatives from the pair, over the given coordinates."""
    eta = sp.Function('eta', positive=True)(*coordinates, tau)
    eta_star = sp.Function('eta_star', positive=True)(*coordinates, tau)
    V = sp.Function('V', real=True)(*coordinates)
    second = lambda f: sum(sp.diff(f, z, 2) for z in coordinates)  # noqa: E731
    return eta, eta_star, V, -lam / 2 * second(eta) + V * eta / lam, lam / 2 * second(eta_star) - V * eta_star / lam


def both_in(expr, eta, eta_star, rate, rate_star):
    return put_in(put_in(expr, eta, rate), eta_star, rate_star)


results = {}
for label, coordinates in (('line', sp.symbols('x', real=True, seq=True)), ('space', sp.symbols('x y z', real=True))):
    coordinates = tuple(coordinates)
    eta, eta_star, V, rate, rate_star = setting(coordinates)
    n = eta * eta_star
    plus = [lam * sp.diff(eta, z) / eta for z in coordinates]
    minus = [-lam * sp.diff(eta_star, z) / eta_star for z in coordinates]
    lap_n = sum(sp.diff(n, z, 2) for z in coordinates)
    forward_fp = sp.diff(n, tau) + sum(sp.diff(n * b, z) for b, z in zip(plus, coordinates)) - lam / 2 * lap_n
    backward_fp = sp.diff(n, tau) + sum(sp.diff(n * b, z) for b, z in zip(minus, coordinates)) + lam / 2 * lap_n
    halves = [(p - m) / 2 - lam / 2 * sp.diff(n, z) / n for p, m, z in zip(plus, minus, coordinates)] \
        + [(p + m) / 2 - lam / 2 * (sp.diff(eta, z) / eta - sp.diff(eta_star, z) / eta_star)
           for p, m, z in zip(plus, minus, coordinates)]
    results[(DRIFTS, label)] = (vanishes(both_in(forward_fp, eta, eta_star, rate, rate_star))
                                and vanishes(both_in(backward_fp, eta, eta_star, rate, rate_star))
                                and all(vanishes(h) for h in halves))
    accel_plus = [sp.diff(b, tau) + sum(c * sp.diff(b, z) for c, z in zip(plus, coordinates))
                  + lam / 2 * sum(sp.diff(b, z, 2) for z in coordinates) for b in plus]
    accel_minus = [sp.diff(b, tau) + sum(c * sp.diff(b, z) for c, z in zip(minus, coordinates))
                   - lam / 2 * sum(sp.diff(b, z, 2) for z in coordinates) for b in minus]
    results[(LAW, label)] = all(vanishes(put_in(a, eta, rate) - sp.diff(V, z)) for a, z in zip(accel_plus, coordinates)) \
        and all(vanishes(put_in(a, eta_star, rate_star) - sp.diff(V, z)) for a, z in zip(accel_minus, coordinates))

C.check(DRIFTS, 'line', 'in one dimension, with the pair put in for ∂_τη and ∂_τη*, n = ηη* obeys the forward equation at '
        'b₊ = λη′/η and the backward one at b₋ = −λη*′/η*, and the drifts’ half difference and half sum are (λ/2)n′/n '
        'and (λ/2)(η′/η − η*′/η*)', results[(DRIFTS, 'line')], route='second')
C.check(DRIFTS, 'space', 'the same in three dimensions, component by component in x, y and z', results[(DRIFTS, 'space')],
        route='second')
C.check(LAW, 'line', 'in one dimension, with the pair put in, ∂_τb₊ + b₊b₊′ + (λ/2)b₊″ = V′ and '
        '∂_τb₋ + b₋b₋′ − (λ/2)b₋″ = V′', results[(LAW, 'line')], route='second')
C.check(LAW, 'space', 'in three dimensions, each component of D₊b₊ and of D₋b₋ is the matching component of ∇V',
        results[(LAW, 'space')], route='second')

# ==== the drag, in one dimension with V = x⁴ ===========================================================================
x = sp.Symbol('x', real=True)
quartic = x ** 4
phi = sp.Function('phi', positive=True)(x, tau)
rho = sp.exp(-mu * quartic / lam) * phi
fp = sp.diff(rho, tau) - lam / 2 * sp.diff(rho, x, 2) - sp.diff(mu * sp.diff(quartic, x) * rho, x)   # drift −μV′
v_mu = mu ** 2 / 2 * sp.diff(quartic, x) ** 2 - lam * mu / 2 * sp.diff(quartic, x, 2)
pair_form = lam * sp.diff(phi, tau) - lam ** 2 / 2 * sp.diff(phi, x, 2) + v_mu * phi
phi_back = sp.Function('phi_tilde', positive=True)(x, tau)
drift = lam * sp.diff(phi_back, x) / phi_back
accel = put_in(sp.diff(drift, tau) + drift * sp.diff(drift, x) + lam / 2 * sp.diff(drift, x, 2), phi_back,
               -lam / 2 * sp.diff(phi_back, x, 2) + v_mu * phi_back / lam)
gap = sp.expand(sp.simplify(accel) - sp.diff(quartic, x))
C.check(DRAG, 'line', 'in one dimension with V = x⁴, the drift −μV′ and n = e^{−μV/λ}φ give λ∂_τφ = (λ²/2)φ″ − V_μφ with '
        'V_μ = (μ²/2)V′² − (λμ/2)V″, and the two-ended drift λφ̃′/φ̃ accelerates at V_μ′, which differs from V′ = 4x³ at '
        'every μ', vanishes(lam * fp / sp.exp(-mu * quartic / lam) - pair_form)
        and vanishes(sp.simplify(accel) - sp.diff(v_mu, x)) and gap.coeff(x, 3) == -4, route='second',
        detail=f'acceleration minus V′: {gap}')

sys.exit(C.finish())
