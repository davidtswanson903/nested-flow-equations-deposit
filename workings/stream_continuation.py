#!/usr/bin/env python3
"""Two streams continued: Kac's two streams at ±c, exchanging at rate a, continued to a = −iμ, are the free equation of
a two-component amplitude in 1+1 dimensions with Hamiltonian cσ_z p + mc²σ_x, and each component, with the streams'
sum, obeys Klein–Gordon's equation (proposition.flow_beneath; Gaveau, Jacobson, Kac and Schulman 1984, cited).

The streams f = (P, M) obey ∂_t f = (−cσ_z∂_x − aI + aσ_x)f: P moves right at c and M left, each turning into the other
at rate a. Their sum ρ = P + M obeys the telegraph equation ∂_t²ρ + 2a∂_tρ = c²∂_x²ρ (Kac 1974).

Its one step, each check filed under it:
  step.flow_beneath.continued   f = e^(−at)g removes the decay, ∂_t g = (−cσ_z∂_x + aσ_x)g; at a = −iμ, μ = mc²/ħ,
                                this is iħ∂_t g = (cσ_z p + mc²σ_x)g with p = −iħ∂_x, and f = e^(iμt)g; H(p)² =
                                (c²p² + m²c⁴)I, so each component obeys Klein–Gordon's equation; the streams' symbol is
                                the telegraph equation's, and the telegraph equation continued with ρ = e^(iμt)φ is
                                Klein–Gordon's. Second route: at sample wave numbers, the continued generator's
                                eigenvalues against ±√(c²k² + μ²), its exponential against the closed-form propagator,
                                and the telegraph polynomial's roots shifted by iμ

Writes workings/out/stream_continuation.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

STEP = 'step.flow_beneath.continued'
C_ = Checks('stream_continuation', HERE.parent)
t, x = sp.symbols('t x', real=True)
c, a, mu, m, hbar, k, s = sp.symbols('c a mu m hbar k s', positive=True)
sz = sp.Matrix([[1, 0], [0, -1]])
sx = sp.Matrix([[0, 1], [1, 0]])
I2 = sp.eye(2)

# the streams' generator acting on e^{ikx}: ∂_x → ik
gen = -c * sz * sp.I * k - a * I2 + a * sx
gen_g = gen + a * I2                                    # after f = e^{−at} g
C_.check(STEP, 'decay', 'f = e^(−at)g turns ∂_t f = (−cσ_z∂_x − aI + aσ_x)f into ∂_t g = (−cσ_z∂_x + aσ_x)g',
         sp.simplify(gen_g - (-c * sz * sp.I * k + a * sx)) == sp.zeros(2, 2))
cont = gen_g.subs(a, -sp.I * mu)
H = sp.I * cont                                          # i∂_t g = H g, symbol of H at p = ħk is cσ_z k + μσ_x
C_.check(STEP, 'continued', 'at a = −iμ, i∂_t g = (cσ_z k + μσ_x)g on e^(ikx), which with μ = mc²/ħ and p = ħk is '
         'iħ∂_t g = (cσ_z p + mc²σ_x)g; and f = e^(−at)g = e^(iμt)g',
         sp.simplify(H - (c * k * sz + mu * sx)) == sp.zeros(2, 2)
         and sp.simplify((hbar * H).subs(mu, m * c**2 / hbar) - (c * (hbar * k) * sz + m * c**2 * sx)) == sp.zeros(2, 2)
         and sp.exp(-a * t).subs(a, -sp.I * mu) == sp.exp(sp.I * mu * t))
C_.check(STEP, 'square', 'σ_z and σ_x anticommute, so H² = (c²k² + μ²)I: in p, (c²p² + m²c⁴)/ħ²',
         sp.simplify(sz * sx + sx * sz) == sp.zeros(2, 2) and sp.simplify(H * H - (c**2 * k**2 + mu**2) * I2) == sp.zeros(2, 2))
g1, g2 = sp.Function('g1')(t, x), sp.Function('g2')(t, x)
G = sp.Matrix([g1, g2])
Hop = lambda F: c * sz * (-sp.I) * F.diff(x) + mu * sx * F           # noqa: E731
dt_G = -sp.I * Hop(G)
second = -sp.I * Hop(dt_G)                                           # ∂_t²G from i∂_tG = HG applied twice
kg = second - c**2 * G.diff(x, 2) + mu**2 * G
C_.check(STEP, 'klein_gordon', 'applied twice, i∂_t g = Hg gives ∂_t²g = c²∂_x²g − μ²g: each component obeys '
         'Klein–Gordon’s equation (∂_t² − c²∂_x² + (mc²/ħ)²)g = 0',
         sp.simplify(kg) == sp.zeros(2, 1))
C_.check(STEP, 'telegraph', 'the streams’ symbol, det(sI − generator), is s² + 2as + c²k², the telegraph equation’s '
         '∂_t²ρ + 2a∂_tρ = c²∂_x²ρ, which the sum ρ = P + M obeys',
         sp.expand((s * I2 - gen).det() - (s**2 + 2 * a * s + c**2 * k**2)) == 0)
rho_phi = sp.Function('phi')(t, x)
rho = sp.exp(sp.I * mu * t) * rho_phi
tel = (rho.diff(t, 2) + 2 * (-sp.I * mu) * rho.diff(t) - c**2 * rho.diff(x, 2)) * sp.exp(-sp.I * mu * t)
C_.check(STEP, 'telegraph_continued', 'continued to a = −iμ with ρ = e^(iμt)φ, the telegraph equation is '
         'φ_tt − c²φ_xx + μ²φ = 0, Klein–Gordon’s',
         sp.simplify(sp.expand(tel) - (rho_phi.diff(t, 2) - c**2 * rho_phi.diff(x, 2) + mu**2 * rho_phi)) == 0)

# second route: numbers
rng = np.random.default_rng(20261216)
ok_eig, ok_prop, ok_roots, worst = True, True, True, 0.0
cc, mm = 1.7, 0.9
for kk in rng.uniform(-5, 5, 6):
    Hn = np.array([[cc * kk, mm], [mm, -cc * kk]], dtype=complex)
    ev = np.sort(np.linalg.eigvalsh(Hn))
    w = np.hypot(cc * kk, mm)
    ok_eig &= np.allclose(ev, [-w, w], atol=1e-12)
    # the continued generator −iH exponentiated against cos(wt)I − i sin(wt)H/w
    for tt in (0.3, 1.1):
        vals, vecs = np.linalg.eigh(Hn)
        U = vecs @ np.diag(np.exp(-1j * vals * tt)) @ vecs.conj().T
        closed = np.cos(w * tt) * np.eye(2) - 1j * np.sin(w * tt) * Hn / w
        worst = max(worst, np.max(np.abs(U - closed)))
        ok_prop &= np.max(np.abs(U - closed)) < 1e-12
    # telegraph roots at a = −iμ: s² − 2iμs + c²k² = 0, so s − iμ = ±i√(c²k² + μ²)
    roots = np.roots([1, -2j * mm, (cc * kk)**2])
    ok_roots &= np.allclose(np.sort((roots - 1j * mm).imag), [-w, w], atol=1e-10) and np.allclose((roots - 1j * mm).real, 0, atol=1e-10)
C_.check(STEP, 'numeric', 'at c = 1.7, μ = 0.9 and six wave numbers: H’s eigenvalues are ±√(c²k² + μ²); e^(−iHt) equals '
         'cos(ωt)I − i sin(ωt)H/ω at t = 0.3 and 1.1 within 10⁻¹²; the continued telegraph polynomial’s roots less iμ '
         'are ±i√(c²k² + μ²)', ok_eig and ok_prop and ok_roots, route='second', detail=f'largest propagator difference {worst:.1e}')

sys.exit(C_.finish())
