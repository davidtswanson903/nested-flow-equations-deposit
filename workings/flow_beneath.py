#!/usr/bin/env python3
"""The flow beneath the static weight: when it coarse-grains to the diffusion of the Newtonian limit
(lemma.weight_limit) above the Compton time.

The Newtonian limit (lemma.weight_limit) gives Wiener measure at diffusivity λ/2, with λ = ħ/m, from the weight on
histories. A flow beneath that moves at the light speed c spreads its histories at D = c²τ_v/d in d dimensions, τ_v
being the time in which its velocity decorrelates, so it agrees with the Newtonian limit exactly when τ_v = dλ/2c²,
and two such flows coarse-grain to it exactly.

Its steps, each check filed under one:
  step.flow_beneath.taylor      ⟨|X(t) − X(0)|²⟩ = 2∫₀ᵗ (t − s) C(s) ds; with C = c² e^{−s/τ_v} it grows at 2c²τ_v,
                                so D = c²τ_v/d, which is λ/2 exactly at τ_v = dλ/2c²; second route the double integral
  step.flow_beneath.two_stream  streams at ±c exchanging at rate a keep the flow's continuity (definition.flow) and
                                balance momentum with τ = n(c² − v²) and an exchange −2a nv; the telegraph's
                                characteristic function is, on the diffusive scale, e^{−Dk²t}(1 + O(1/at)) with
                                D = c²/2a; second route the generator's slow mode, which carries Wiener measure's
                                finite-dimensional distributions, and the Feynman–Kac shift V/λ
  step.flow_beneath.isotropic   at speed c with the direction re-drawn uniformly at rate α the slow pole is
                                s = ck cot(ck/α) − α = −c²k²/3α + O(k⁴), so D = c²/3α; second route Taylor's formula
  step.flow_beneath.uniform     a uniform flow solves the flow's equation (definition.flow) with τ = 0, and its
                                histories never spread

Writes paper/displays/display.*.tex and workings/out/flow_beneath.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

TAYLOR = 'step.flow_beneath.taylor'
TWO = 'step.flow_beneath.two_stream'
ISO = 'step.flow_beneath.isotropic'
UNIFORM = 'step.flow_beneath.uniform'

C_ = Checks('flow_beneath', HERE.parent)
s, u, t, tau, c, d, lam, a, al, D, k, V, A, eps, kap = sp.symbols(
    's u t tau_v c d lambda a alpha D k V A epsilon kappa', positive=True)
x = sp.Symbol('x', real=True)
I = sp.I

# ---- Taylor's formula ---------------------------------------------------------------------------------------------
Cs = c**2 * sp.exp(-s / tau)
taylor = 2 * sp.integrate((t - s) * Cs, (s, 0, t))
closed = 2 * c**2 * tau * (t - tau * (1 - sp.exp(-t / tau)))
C_.check(TAYLOR, 'formula', '2∫₀ᵗ (t − s) c² e^(−s/τ_v) ds = 2c²τ_v (t − τ_v(1 − e^(−t/τ_v)))', sp.simplify(taylor - closed) == 0)
direct = 2 * sp.integrate(sp.integrate(c**2 * sp.exp(-(s - u) / tau), (u, 0, s)), (s, 0, t))
C_.check(TAYLOR, 'double_integral', 'the double integral ∫₀ᵗ∫₀ᵗ C(|s − s′|) ds ds′ gives the same', sp.simplify(direct - closed) == 0,
         route='second')
C_.check(TAYLOR, 'slope', 'above τ_v the mean-square displacement grows at 2c²τ_v: 2c²τ_v t − 2c²τ_v² + o(1), so D = c²τ_v/d',
         sp.limit(closed - (2 * c**2 * tau * t - 2 * c**2 * tau**2), t, sp.oo) == 0)
tau_match = sp.solve(sp.Eq(c**2 * tau / d, lam / 2), tau)
C_.check(TAYLOR, 'match', 'D = λ/2 exactly when τ_v = dλ/2c²', tau_match == [d * lam / (2 * c**2)])

# ---- two streams at ±c exchanging at rate a -----------------------------------------------------------------------
P, M = sp.Function('P')(x, t), sp.Function('M')(x, t)               # right- and left-moving densities
rules = {sp.Derivative(P, t): -c * sp.diff(P, x) - a * P + a * M, sp.Derivative(M, t): c * sp.diff(M, x) - a * M + a * P}
n, j = P + M, c * (P - M)
v = j / n
tau_s = n * (c**2 - v**2)
C_.check(TWO, 'balance', 'the streams keep continuity, ∂_t n + ∂_x(nv) = 0, and balance momentum as '
         '∂_t(nv) + ∂_x(nv² + τ) = −2a nv with τ = n(c² − v²)',
         sp.simplify((sp.diff(n, t) + sp.diff(j, x)).subs(rules)) == 0
         and sp.simplify((sp.diff(j, t) + sp.diff(n * v**2 + tau_s, x) + 2 * a * j).subs(rules)) == 0)
w = sp.sqrt(a**2 - c**2 * k**2)
om = sp.Symbol('omega', positive=True)                               # ω, written out in the display
phi = sp.exp(-a * t) * (sp.cosh(w * t) + a / w * sp.sinh(w * t))
Ph, Mh = sp.Function('Ph')(t), sp.Function('Mh')(t)
ode_rules = {sp.Derivative(Ph, t): (-I * c * k - a) * Ph + a * Mh, sp.Derivative(Mh, t): (I * c * k - a) * Mh + a * Ph}
F = Ph + Mh
F1 = sp.diff(F, t).subs(ode_rules)
F2 = sp.diff(F1, t).subs(ode_rules)
C_.check(TWO, 'characteristic', 'the transformed streams give n̂″ + 2a n̂′ + c²k² n̂ = 0, and '
         'e^(−at)(cosh ωt + (a/ω) sinh ωt), ω = √(a² − c²k²), solves it from n̂ = 1, n̂′ = 0',
         sp.expand(F2 + 2 * a * F1 + c**2 * k**2 * F) == 0
         and sp.simplify(sp.diff(phi, t, 2) + 2 * a * sp.diff(phi, t) + c**2 * k**2 * phi) == 0
         and phi.subs(t, 0) == 1 and sp.simplify(sp.diff(phi, t).subs(t, 0)) == 0)
# on the diffusive scale, κ² = Dk²t, with A = at Compton times and c² = 2aD: ωt = √(A² − 2Aκ²) = Ω/ε, A = 1/ε
Om = sp.sqrt(1 - 2 * kap**2 * eps)
slow = (1 + 1 / Om) / 2 * sp.exp((Om - 1) / eps)                      # the e^{ωt − at} part; the rest is O(e^{−2A})
ser = sp.series(slow * sp.exp(kap**2), eps, 0, 2).removeO()
first = sp.expand(ser.coeff(eps, 1))
C_.check(TWO, 'diffusive_scale', 'on the diffusive scale the characteristic function is e^(−Dk²t)(1 + (κ² − κ⁴)/2A + O(A⁻²)), '
         'A = at Compton times, with the remainder O(e^(−2A))',
         sp.expand(ser.coeff(eps, 0)) == 1 and sp.expand(first - (kap**2 - kap**4) / 2) == 0
         and sp.limit(A**6 * sp.exp(-A - sp.sqrt(A**2 - 2 * A * kap**2)), A, sp.oo) == 0,
         detail=f'first correction {first}·ε, ε = 1/at')
Agen = sp.Matrix([[-I * c * k - a, a], [a, I * c * k - a]])
cD = sp.sqrt(2 * a * D)                                              # c at fixed D = c²/2a
s_slow, s_fast = -a + w, -a - w
P_slow = (Agen - s_fast * sp.eye(2)) / (s_slow - s_fast)
C_.check(TWO, 'slow_mode', 'the generator’s eigenvalues are −a ± ω; at fixed D the slow one tends to −Dk², the fast one to −∞, '
         'and the slow projector to the even state, so the finite-dimensional distributions tend to Wiener measure’s at D',
         sp.expand(Agen.charpoly(sp.Symbol('z')).as_expr().subs(sp.Symbol('z'), s_slow)) == 0
         and sp.limit(s_slow.subs(c, cD), a, sp.oo) == -D * k**2 and sp.limit(s_fast.subs(c, cD), a, sp.oo) == -sp.oo
         and (P_slow.subs(c, cD).applyfunc(lambda e: sp.limit(e, a, sp.oo)) - sp.Rational(1, 2) * sp.ones(2)).is_zero_matrix,
         route='second')
AV = Agen - V / lam * sp.eye(2)
C_.check(TWO, 'feynman_kac', 'a potential V weighting histories by e^(−(1/λ)∫V dt) lowers every rate by V/λ, the slow one '
         'to −Dk² − V/λ', all(sp.simplify(ev + V / lam - e0) == 0
                               for ev, e0 in zip(sorted(AV.eigenvals(), key=sp.default_sort_key),
                                                 sorted(Agen.eigenvals(), key=sp.default_sort_key))),
         route='second')
C_.check(TWO, 'display', 'the displayed characteristic function, with ω written out, is the one checked',
         sp.simplify(sp.exp(-a * t) * (sp.cosh(om * t) + a / om * sp.sinh(om * t)) - phi.subs(w, om)) == 0)
a_match = sp.solve(sp.Eq(c**2 / (2 * a), lam / 2), a)
C_.check(TWO, 'rate', 'D = c²/2a is λ/2 exactly at a = c²/λ = mc²/ħ', a_match == [c**2 / lam])

# ---- three dimensions: the direction re-drawn uniformly at rate α ------------------------------------------------------
b, sig = sp.symbols('b sigma', positive=True)
g_hat = sp.atan(b / sig) / b                                          # ∫₀^∞ e^{−σt} sin(bt)/(bt) dt, b = ck
C_.check(ISO, 'flight', 'a flight in a uniform direction has transform ĝ(σ) = arctan(ck/σ)/ck: it has the derivative '
         '−∫ e^(−σt) sin(ckt)/ck dt and vanishes as σ → ∞',
         sp.simplify(sp.diff(g_hat, sig) + sp.integrate(sp.exp(-sig * t) * sp.sin(b * t), (t, 0, sp.oo)) / b) == 0
         and sp.limit(g_hat, sig, sp.oo) == 0)
s_star = c * k * sp.cot(c * k / al) - al
renewal = 1 - al * g_hat.subs({b: c * k, sig: s_star + al})
pole_ser = sp.series(s_star, k, 0, 6).removeO()
C_.check(ISO, 'pole', 'the renewal transform ĝ(s + α)/(1 − α ĝ(s + α)) has its slow pole at s = ck cot(ck/α) − α '
         '= −c²k²/3α − c⁴k⁴/45α³ + O(k⁶)',
         sp.series(renewal, k, 0, 8).removeO() == 0
         and sp.expand(pole_ser - (-c**2 * k**2 / (3 * al) - c**4 * k**4 / (45 * al**3))) == 0)
residue = (s_star + al)**2 / al**2 + (c * k)**2 / al**2
C_.check(ISO, 'residue', 'the slow pole’s residue, ((s + α)² + c²k²)/α², tends to 1 as k → 0, so the slow mode carries the whole '
         'distribution on large scales', sp.limit(residue, k, 0) == 1)
C_.check(ISO, 'taylor', 'Taylor’s formula with the re-drawn flow’s correlation c² e^(−αs) gives D = c²/3α as well',
         sp.simplify((c**2 * tau / d).subs({tau: 1 / al, d: 3}) - c**2 / (3 * al)) == 0
         and sp.simplify(-pole_ser.coeff(k, 2) - c**2 / (3 * al)) == 0, route='second')
al_match = sp.solve(sp.Eq(c**2 / (3 * al), lam / 2), al)
C_.check(ISO, 'rate', 'D = c²/3α is λ/2 exactly at α = 2c²/3λ = 2mc²/3ħ', al_match == [2 * c**2 / (3 * lam)])

# ---- a uniform flow --------------------------------------------------------------------------------------------------
n0, v0, X0 = sp.symbols('n0 v0 X0', real=True)
C_.check(UNIFORM, 'solution', 'n and v constant with τ = 0 solve continuity and Euler, and every history moves by v t, so '
         'the spread of displacements stays zero',
         sp.diff(n0, t) + sp.diff(n0 * v0, x) == 0 and sp.diff(n0 * v0, t) + sp.diff(n0 * v0**2, x) == 0
         and sp.diff((X0 + v0 * t) - X0 - v0 * t, t) == 0)

# ---- displays ----------------------------------------------------------------------------------------------------------
Cf = sp.Function('C')
NAMES = {tau: r'\tau_v', lam: r'\lambda', al: r'\alpha'}


def tex(e):
    return sp.latex(e, symbol_names=NAMES, order='none')


with sp.evaluate(False):
    taylor_disp = sp.Mul(2, sp.Integral(sp.Mul(sp.Add(t, -s), Cf(s)), (s, 0, t)))
    phi_disp = sp.Mul(sp.exp(-a * t), sp.Add(sp.cosh(om * t), sp.Mul(a / om, sp.sinh(om * t))))
    star_disp = sp.Add(c * k * sp.cot(c * k / al), -al)
C_.display('display.flow_beneath.taylor', TAYLOR, tex(taylor_disp).replace(r'\limits_{0}^{t} 1 ', r'\limits_{0}^{t} '), lhs=r'\langle |X(t) - X(0)|^{2}\rangle')
C_.display('display.flow_beneath.taylor_exponential', TAYLOR, tex(closed), lhs=r'\langle |X(t) - X(0)|^{2}\rangle')
C_.display('display.flow_beneath.diffusivity', TAYLOR, tex(c**2 * tau / d), lhs='D')
C_.display('display.flow_beneath.correlation_time', TAYLOR, tex(tau_match[0]), lhs=r'\tau_v')
with sp.evaluate(False):
    C_.display('display.flow_beneath.two_stream_balance', TWO,
               r'-2a\,nv, \qquad \tau = ' + tex(sp.Symbol('n') * (c**2 - sp.Symbol('v')**2)),
               lhs=r'\partial_t(nv) + \partial_x(nv^{2} + \tau)')
C_.display('display.flow_beneath.telegraph', TWO, tex(phi_disp) + r', \qquad \omega = ' + tex(w), lhs=r'\hat n(t, k)')
C_.display('display.flow_beneath.rate_line', TWO, tex(a_match[0]), lhs='a')
C_.display('display.flow_beneath.pole', ISO, tex(star_disp) + ' = ' + tex(pole_ser) + r' + O(k^{6})', lhs=r's_*')
C_.display('display.flow_beneath.rate_space', ISO, tex(al_match[0]), lhs=r'\alpha')

sys.exit(C_.finish())
