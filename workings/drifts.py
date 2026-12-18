#!/usr/bin/env python3
"""The static pair's part 4: the two drifts of the diffusion fixed at two ends, and the Euclidean law they obey.

Symbolic in three dimensions for general functions η(x, τ), η*(x, τ), n(x, τ) and V(x). The ends' residuals are
E₁ = −λ∂_τη − (λ²/2)∇²η + Vη and E₂ = λ∂_τη* − (λ²/2)∇²η* + Vη*, zero exactly where they obey the static pair. A
diffusion at D with drift b carries its density n where the Fokker–Planck residual ∂_τn + ∇·(nb) − D∇²n vanishes.

Its steps, each check filed under one; the direct differentiations of the second routes are workings/drifts_direct.py:
  step.static_pair.drifts        Doob's h-transform (Doob 1957): R conditioned by η, a solution of the backward
                                 equation, is the diffusion at λ/2 with drift b₊ = λ∇ln η, and conditioned by η* along
                                 the reversed time, the one with drift λ∇ln η*, so b₋ = −λ∇ln η*. Ported: for any n and
                                 b the reversed
                                 diffusion's drift is −b + 2D∇ln n; n = ηη* is carried by λ∇ln η with residual
                                 (ηE₂ − η*E₁)/λ; the reversed drift of λ∇ln η is λ∇ln η*; the drifts' half sum
                                 v = ½(b₊ + b₋) is ∇S, S = (λ/2)ln(η/η*), and half their difference u is (λ/2)∇ln n
  step.static_pair.euclidean_law in ψ = ln η: with D±f = ∂_τf + b±·∇f ± (λ/2)∇²f, D₊b₊ − ∇V = −∇(E₁/η) and
                                 D₋b₋ − ∇V = −∇(E₂/η*) for every η, η* and V, so both are ∇V where the ends obey the pair
  step.static_pair.drag          the control: were V a drag of mobility μ, the drift −μ∇V, then n = e^{−μV/λ}φ turns the
                                 Fokker–Planck equation into λ∂_τφ = (λ²/2)∇²φ − V_μφ with
                                 V_μ = (μ²/2)∇V·∇V − (λμ/2)∇²V, the two-ended drift is λ∇ln φ̃ for the backward solution
                                 φ̃, and D₊b₊ = ∇V_μ, which is not ∇V: for V = x⁴ at no μ, for V = ω²x²/2 at μ = 1/ω only

Writes workings/out/drifts.json; exits 1 on any failure.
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

C = Checks('drifts', HERE.parent)

XS = sp.symbols('x1:4', real=True)
tau = sp.Symbol('tau', real=True)
lam, diffusivity, mobility = sp.symbols('lambda D mu', positive=True)


def laplacian(f):
    return sum(sp.diff(f, x, 2) for x in XS)


def grad(f):
    return [sp.diff(f, x) for x in XS]


def terms_left(expressions):
    """How many of the expressions stay nonzero once simplified."""
    return sum(sp.simplify(e) != 0 for e in expressions)


def fokker_planck_residual(density, drift, time):
    """∂n + ∇·(nb) − D∇²n for a diffusion at D with drift b."""
    return sp.diff(density, time) + sum(sp.diff(density * b, x) for b, x in zip(drift, XS)) - diffusivity * laplacian(density)


def time_reversed_drift(drift, density, spread):
    """The drift of the same diffusion along the reversed time, −b + 2D∇ln n."""
    return [-b + 2 * spread * sp.diff(sp.log(density), x) for b, x in zip(drift, XS)]


def backward_heat_residual(eta, potential):
    """E₁ = −λ∂_τη − (λ²/2)∇²η + Vη."""
    return -lam * sp.diff(eta, tau) - lam ** 2 / 2 * laplacian(eta) + potential * eta


def forward_heat_residual(eta_star, potential):
    """E₂ = λ∂_τη* − (λ²/2)∇²η* + Vη*."""
    return lam * sp.diff(eta_star, tau) - lam ** 2 / 2 * laplacian(eta_star) + potential * eta_star


def mean_derivative(f, drift, sign):
    """D±f = ∂_τf + b±·∇f ± (λ/2)∇²f."""
    return sp.diff(f, tau) + sum(b * sp.diff(f, x) for b, x in zip(drift, XS)) + sign * lam / 2 * laplacian(f)


eta, eta_star = (sp.Function(name, positive=True)(*XS, tau) for name in ('eta', 'eta_star'))
V = sp.Function('V', real=True)(*XS)
E1, E2 = backward_heat_residual(eta, V), forward_heat_residual(eta_star, V)
density = eta * eta_star
b_plus = [lam * sp.diff(sp.log(eta), x) for x in XS]
b_hat = [lam * sp.diff(sp.log(eta_star), x) for x in XS]           # the drift along the reversed time
b_minus = [-b for b in b_hat]

# ==== the drifts: Doob's h-transform (Doob 1957), the conditioned generator ===========================================
probe = sp.Function('f')(*XS, tau)
generator = lambda h_, time_sign: (time_sign * sp.diff(h_, tau) + lam / 2 * laplacian(h_) - V / lam * h_)  # noqa: E731
conditioned = sp.expand(generator(eta * probe, 1) / eta)
expected = sp.diff(probe, tau) + sum(b * sp.diff(probe, x) for b, x in zip(b_plus, XS)) + lam / 2 * laplacian(probe) \
    - probe * E1 / (lam * eta)
C.check(DRIFTS, 'h_transform', 'R conditioned by η: (1/η)(∂_τ + (λ/2)∇² − V/λ)(ηf) = (∂_τ + λ∇ln η·∇ + (λ/2)∇²)f − '
        'fE₁/(λη), so where η obeys the backward equation the conditioned diffusion has diffusivity λ/2, no weight, '
        'and drift b₊ = λ∇ln η', terms_left([conditioned - expected]) == 0)
conditioned_back = sp.expand(generator(eta_star * probe, -1) / eta_star)
expected_back = -sp.diff(probe, tau) + sum(b * sp.diff(probe, x) for b, x in zip(b_hat, XS)) + lam / 2 * laplacian(probe) \
    - probe * E2 / (lam * eta_star)
C.check(DRIFTS, 'h_transform_reversed', 'along the reversed time, ∂ = −∂_τ, R conditioned by η* has drift λ∇ln η* where '
        'η* obeys the forward equation, so along τ the backward drift is b₋ = −λ∇ln η*',
        terms_left([conditioned_back - expected_back]) == 0)

# The port: a diffusion's two drifts, for general n and b, and for the two ends at D = λ/2.
n = sp.Function('n', positive=True)(*XS, tau)
b = [sp.Function(f'b{i}', real=True)(*XS, tau) for i in (1, 2, 3)]
s_ = sp.Symbol('s', real=True)
along_reversed = time_reversed_drift(b, n, diffusivity)
turned = sp.simplify(fokker_planck_residual(n.subs(tau, -s_), [f.subs(tau, -s_) for f in along_reversed], s_)
                      .subs(s_, -tau) + fokker_planck_residual(n, b, tau))
left = terms_left([turned])
C.check(DRIFTS, 'time_reversal', 'for any density n and drift b, the reversed diffusion’s Fokker–Planck residual at '
        '−b + 2D∇ln n is minus the forward one’s', left == 0, detail=f'time reversal terms left {left}')

carried = fokker_planck_residual(density, b_plus, tau).subs(diffusivity, lam / 2) - (eta * E2 - eta_star * E1) / lam
left = terms_left([carried])
C.check(DRIFTS, 'carried', 'n = ηη* is carried by b₊ = λ∇ln η at λ/2 with residual (ηE₂ − η*E₁)/λ, zero where the ends '
        'obey the pair', left == 0, detail=f'carried terms left {left}')

reversal = [a - c for a, c in zip(time_reversed_drift(b_plus, density, lam / 2), b_hat)]
left = terms_left(reversal)
C.check(DRIFTS, 'reversed_drift', 'the reversed drift of λ∇ln η, −λ∇ln η + λ∇ln n, is λ∇ln η*', left == 0,
        detail=f'reversed drift terms left {left}')

osmotic = [lam / 2 * sp.diff(sp.log(density), x) for x in XS]
phase = lam / 2 * sp.log(eta / eta_star)
symmetric = [sp.expand_log((f + r) / 2 - o, force=True) for f, r, o in zip(b_plus, b_hat, osmotic)]
antisymmetric = [sp.expand_log((f - r) / 2 - sp.diff(phase, x), force=True) for f, r, x in zip(b_plus, b_hat, XS)]
left_sym, left_anti = terms_left(symmetric), terms_left(antisymmetric)
C.check(DRIFTS, 'symmetric_part', 'half the difference of the drifts, u = ½(b₊ − b₋), is the osmotic velocity '
        '(λ/2)∇ln n', left_sym == 0, detail=f'symmetric part terms left {left_sym}')
C.check(DRIFTS, 'antisymmetric_part', 'half their sum, v = ½(b₊ + b₋), is ∇S with S = (λ/2)ln(η/η*)', left_anti == 0,
        detail=f'antisymmetric part terms left {left_anti}')

# ==== the Euclidean law: in ψ = ln η ===================================================================================
forward_law = [sp.simplify(mean_derivative(bi, b_plus, 1) - sp.diff(V, x) + sp.diff(E1 / eta, x))
               for bi, x in zip(b_plus, XS)]
backward_law = [sp.simplify(mean_derivative(bi, b_minus, -1) - sp.diff(V, x) + sp.diff(E2 / eta_star, x))
                for bi, x in zip(b_minus, XS)]
C.check(LAW, 'forward', 'D₊b₊ − ∇V = −∇(E₁/η) for every η and V, component by component: D₊b₊ = ∇V exactly where η obeys '
        'the backward equation', terms_left(forward_law) == 0)
C.check(LAW, 'backward', 'D₋b₋ − ∇V = −∇(E₂/η*) for every η* and V: D₋b₋ = ∇V exactly where η* obeys the forward '
        'equation', terms_left(backward_law) == 0)
gradient_form = [sp.simplify(mean_derivative(bi, b_plus, 1)
                             - sp.diff(lam * sp.diff(sp.log(eta), tau) + lam ** 2 / 2 * sum(g ** 2 for g in grad(sp.log(eta)))
                                       + lam ** 2 / 2 * laplacian(sp.log(eta)), x)) for bi, x in zip(b_plus, XS)]
C.check(LAW, 'logarithm','with b₊ = λ∇ψ, ψ = ln η, D₊b₊ is the gradient of λ∂_τψ + (λ²/2)|∇ψ|² + (λ²/2)∇²ψ, which the '
        'backward equation makes V', terms_left(gradient_form) == 0)

# ==== the control: V entering as a drag =================================================================================
phi = sp.Function('phi', positive=True)(*XS, tau)
dragged = sp.exp(-mobility * V / lam) * phi
drag_fp = fokker_planck_residual(dragged, [-mobility * g for g in grad(V)], tau).subs(diffusivity, lam / 2)
drag_potential = mobility ** 2 / 2 * sum(g ** 2 for g in grad(V)) - lam * mobility / 2 * laplacian(V)
C.check(DRAG, 'potential', 'with the drift −μ∇V at λ/2, n = e^{−μV/λ}φ turns the Fokker–Planck equation into '
        'λ∂_τφ = (λ²/2)∇²φ − V_μφ, V_μ = (μ²/2)∇V·∇V − (λμ/2)∇²V, in place of V',
        terms_left([sp.expand(drag_fp * lam / sp.exp(-mobility * V / lam)
                              - (lam * sp.diff(phi, tau) - lam ** 2 / 2 * laplacian(phi) + drag_potential * phi))]) == 0)

phi_back = sp.Function('phi_tilde', positive=True)(*XS, tau)
drag_end = sp.exp(mobility * V / lam) * phi_back
drag_generator = sp.diff(drag_end * probe, tau) + lam / 2 * laplacian(drag_end * probe) \
    - mobility * sum(g * sp.diff(drag_end * probe, x) for g, x in zip(grad(V), XS))
drift_tilde = [lam * sp.diff(sp.log(phi_back), x) for x in XS]
E1_drag = backward_heat_residual(phi_back, drag_potential)
drag_expected = sp.diff(probe, tau) + sum(bi * sp.diff(probe, x) for bi, x in zip(drift_tilde, XS)) \
    + lam / 2 * laplacian(probe) - probe * E1_drag / (lam * phi_back)
C.check(DRAG, 'drift', 'conditioned at its far end by h = e^{μV/λ}φ̃, the drag diffusion has drift −μ∇V + λ∇ln h = λ∇ln φ̃, '
        'where φ̃ obeys −λ∂_τφ̃ = (λ²/2)∇²φ̃ − V_μφ̃', terms_left([sp.expand(drag_generator / drag_end - drag_expected)]) == 0)

drag_law = [sp.simplify(mean_derivative(bi, drift_tilde, 1) - sp.diff(drag_potential, x) + sp.diff(E1_drag / phi_back, x))
            for bi, x in zip(drift_tilde, XS)]
x_ = sp.Symbol('x', real=True)
omega = sp.Symbol('omega', positive=True)
quartic_gap = sp.expand(sp.diff((mobility ** 2 / 2 * sp.diff(x_ ** 4, x_) ** 2 - lam * mobility / 2 * sp.diff(x_ ** 4, x_, 2))
                                - x_ ** 4, x_))
harmonic = omega ** 2 * x_ ** 2 / 2
harmonic_gap = sp.expand(sp.diff(mobility ** 2 / 2 * sp.diff(harmonic, x_) ** 2 - lam * mobility / 2 * sp.diff(harmonic, x_, 2)
                                 - harmonic, x_))
C.check(DRAG, 'law', 'so D₊b₊ = ∇V_μ where φ̃ obeys its equation, and ∇V_μ − ∇V does not vanish: for V = x⁴ its x³ '
        'coefficient is −4 at every μ, and for V = ω²x²/2 it vanishes only at μ = 1/ω',
        terms_left(drag_law) == 0 and quartic_gap.coeff(x_, 3) == -4
        and sp.solve(sp.Eq(harmonic_gap, 0), mobility) == [1 / omega], detail=f'quartic gap {quartic_gap}')

sys.exit(C.finish())
