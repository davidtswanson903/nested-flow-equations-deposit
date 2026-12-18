#!/usr/bin/env python3
"""Charge as winding around the relabeling circle (proposition.charge_winding), and its planar image.

The connection theorem (theorem.maxwell) changes the content's phase as S → S + λζ with the connection changing by
(mλ/q)∂ζ. Where ψ = √n e^{iS/λ} is single-valued its phase is an angle, so ζ is one too: ζ and ζ + 2π are one
relabeling. A content whose phase turns k times as ζ turns once, ψ_k → e^{ikζ}ψ_k, is single-valued under it only for
integer k, and its covariant derivative keeps the change out with charge kq.

Its two steps, each check filed under it:
  step.charge_winding.integer      e^{2πik} = 1 exactly when k is an integer; ψ_k → e^{ikζ}ψ_k with the connection's
                                   change keeps (∇ − i(kq/mλ)A)ψ_k covariant, so the content's charge is kq; a
                                   composite of windings k₁ and k₂ turns as e^{i(k₁ + k₂)ζ}, so charges add. Second
                                   route: the phase of e^{ikζ} followed numerically round the circle, and the covariant
                                   derivative at sample points
  step.charge_winding.planar_dual  in 2+1 dimensions the dual of a phase φ, Π = κ_φ(∂_yφ, −∂_xφ), satisfies
                                   Π·n dl = κ_φ dφ on every closed curve, so its flux out of a loop is 2πκ_φ times the
                                   winding of φ inside and its divergence vanishes away from the winding: a winding is
                                   a charge of the dual connection. Second route: the flux by quadrature out of
                                   ellipses round the winding and beside it

Writes workings/out/charge_winding.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

INTEGER = 'step.charge_winding.integer'
DUAL = 'step.charge_winding.planar_dual'
C_ = Checks('charge_winding', HERE.parent)
x, y, z, t = sp.symbols('x y z t', real=True)
q, m, lam, kap = sp.symbols('q m lambda kappa_varphi', positive=True)
kk = sp.Symbol('k', integer=True)

# ---- the integer ---------------------------------------------------------------------------------------------------
C_.check(INTEGER, 'period', 'e^(2πik) = 1 for every integer k, and ≠ 1 at k = 1/2, 1/3, 2/5 and √2: ζ and ζ + 2π are '
         'one relabeling of a content only when its winding k is an integer',
         sp.simplify(sp.exp(2 * sp.pi * sp.I * kk)) == 1
         and all(sp.simplify(sp.exp(2 * sp.pi * sp.I * v) - 1) != 0
                 for v in (sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(2, 5), sp.sqrt(2))))
zeta = sp.Function('zeta', real=True)(t, x, y, z)
psi = sp.Function('psi')(t, x, y, z)
A = [sp.Function(f'A{i}', real=True)(t, x, y, z) for i in range(4)]
coords = (t, x, y, z)
k_ = sp.Symbol('k', real=True)
qk = k_ * q
A2 = [A[i] + (m * lam / q) * sp.diff(zeta, coords[i]) for i in range(4)]       # theorem.maxwell's change of the connection
psi2 = sp.exp(sp.I * k_ * zeta) * psi
cov = [sp.diff(psi, coords[i]) - sp.I * (qk / (m * lam)) * A[i] * psi for i in range(4)]
cov2 = [sp.diff(psi2, coords[i]) - sp.I * (qk / (m * lam)) * A2[i] * psi2 for i in range(4)]
C_.check(INTEGER, 'covariant', 'with A_μ → A_μ + (mλ/q)∂_μζ and ψ_k → e^{ikζ}ψ_k, the derivative ∂_μψ_k − i(kq/mλ)A_μψ_k '
         'turns by e^{ikζ} too: the content enters the connection with charge kq',
         all(sp.simplify(cov2[i] - sp.exp(sp.I * k_ * zeta) * cov[i]) == 0 for i in range(4)))
k1, k2 = sp.symbols('k_1 k_2', integer=True)
p1, p2 = sp.Function('psi_1')(x), sp.Function('psi_2')(x)
z0 = sp.Symbol('zeta_0', real=True)
C_.check(INTEGER, 'additive', 'a composite ψ₁ψ₂ of windings k₁ and k₂ turns as e^{i(k₁ + k₂)ζ}: its charge is '
         '(k₁ + k₂)q, so charges add because phases do',
         sp.simplify(sp.exp(sp.I * k1 * z0) * p1 * sp.exp(sp.I * k2 * z0) * p2
                     - sp.exp(sp.I * (k1 + k2) * z0) * p1 * p2) == 0)
# second route: the phase followed round the circle, and the covariant derivative at points
ok_wind = True
for kv in (-2, -1, 1, 3):
    zs = np.linspace(0, 2 * np.pi, 2001)
    ph = np.unwrap(np.angle(np.exp(1j * kv * zs)))
    ok_wind &= abs((ph[-1] - ph[0]) - 2 * np.pi * kv) < 1e-9 and abs(np.exp(1j * kv * 2 * np.pi) - 1) < 1e-12
for kv in (0.5, 1.5, 0.25):
    ok_wind &= abs(np.exp(1j * kv * 2 * np.pi) - 1) > 0.5
rng = np.random.default_rng(1216)
ok_cov = True
for _ in range(3):
    kv, qv, mv, lv, xv, h = rng.integers(-3, 4), 1.3, 0.7, 0.9, rng.uniform(-1, 1), 1e-6
    zf = lambda s: np.sin(2 * s) + s**2                                       # noqa: E731
    pf = lambda s: (1 + s) * np.exp(1j * s)                                   # noqa: E731
    Af = lambda s: np.cos(s)                                                  # noqa: E731

    def D(fun, Afun, s):
        return (fun(s + h) - fun(s - h)) / (2 * h) - 1j * (kv * qv / (mv * lv)) * Afun(s) * fun(s)

    p2f = lambda s: np.exp(1j * kv * zf(s)) * pf(s)                           # noqa: E731
    A2f = lambda s: Af(s) + (mv * lv / qv) * (zf(s + h) - zf(s - h)) / (2 * h)  # noqa: E731
    ok_cov &= abs(D(p2f, A2f, xv) - np.exp(1j * kv * zf(xv)) * D(pf, Af, xv)) < 1e-6
C_.check(INTEGER, 'numeric', 'the phase of e^{ikζ} followed round ζ ∈ [0, 2π] gains 2πk and closes for k = −2, −1, 1 '
         'and 3, and fails to close for k = 1/2, 3/2 and 1/4; the covariant derivative’s turning by e^{ikζ} at three '
         'random points by central differences, within 10⁻⁶', ok_wind and ok_cov, route='second')

# ---- the planar dual -----------------------------------------------------------------------------------------------
N = sp.Symbol('N', integer=True)
phi = N * sp.atan2(y, x)
Pi = sp.Matrix([kap * sp.diff(phi, y), -kap * sp.diff(phi, x)])
C_.check(DUAL, 'divergence', 'Π = κ_φ(∂_yφ, −∂_xφ) with φ = N arg(x + iy) has no divergence away from the winding',
         sp.simplify(sp.diff(Pi[0], x) + sp.diff(Pi[1], y)) == 0)
s_ = sp.Symbol('s', real=True)
X_, Y_ = sp.Function('X', real=True)(s_), sp.Function('Y', real=True)(s_)
f = sp.Function('f', real=True)(x, y)
Pf = sp.Matrix([kap * sp.diff(f, y), -kap * sp.diff(f, x)])
along = (Pf[0] * sp.diff(Y_, s_) - Pf[1] * sp.diff(X_, s_)).subs({x: X_, y: Y_})
C_.check(DUAL, 'stokes', 'on every curve, with outward normal n dl = (dY, −dX), Π·n dl = κ_φ dφ for every φ: the flux out '
         'of a closed loop is κ_φ times φ’s change round it',
         sp.simplify(along - kap * sp.diff(f.subs({x: X_, y: Y_}), s_)) == 0)
R = sp.Symbol('R', positive=True)
th = sp.Symbol('theta', real=True)
circle = {x: R * sp.cos(th), y: R * sp.sin(th)}
flux = sp.integrate(sp.simplify((Pi[0] * R * sp.cos(th) + Pi[1] * R * sp.sin(th)).subs(circle)), (th, 0, 2 * sp.pi))
C_.check(DUAL, 'flux', 'out of every circle round a winding N the flux is 2πκ_φN: the winding is a charge of the dual '
         'connection', sp.simplify(flux - 2 * sp.pi * kap * N) == 0)
# second route: ellipses round the winding and beside it, by quadrature
ok_q, det = True, []
for Nv in (1, -2):
    for (cx, cy, ax, by, inside) in ((0.1, -0.2, 1.5, 0.7, True), (2.0, 1.0, 0.6, 0.9, False)):
        tt, ww = np.polynomial.legendre.leggauss(400)
        tt = np.pi * (tt + 1)
        ww = ww * np.pi
        X = cx + ax * np.cos(tt)
        Y = cy + by * np.sin(tt)
        dX, dY = -ax * np.sin(tt), by * np.cos(tt)
        r2 = X**2 + Y**2
        Px, Py = Nv * X / r2, Nv * Y / r2                                       # κ_φ = 1: (∂_yφ, −∂_xφ)
        fl = np.sum(ww * (Px * dY - Py * dX))
        want = 2 * np.pi * Nv if inside else 0.0
        ok_q &= abs(fl - want) < 1e-10
        det.append(f'N = {Nv}, {"round" if inside else "beside"}: {fl:.10f}')
C_.check(DUAL, 'ellipses', 'κ_φ = 1, N = 1 and −2: the flux out of an ellipse round the winding is 2πN and out of one '
         'beside it 0, by Gauss–Legendre quadrature, within 10⁻¹⁰', ok_q, route='second', detail='; '.join(det))

sys.exit(C_.finish())
