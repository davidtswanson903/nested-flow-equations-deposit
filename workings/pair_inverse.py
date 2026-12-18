#!/usr/bin/env python3
"""Part 1 of Schrödinger's equation (theorem.schrodinger) the other way: from a density and a phase obeying
continuity and Hamilton–Jacobi with −(V + Q), back to the two heat equations.

Given n > 0 and S, the ends are built as η = √n e^{S/λ} and η* = √n e^{−S/λ}, so ηη* = n and η/η* = e^{2S/λ}. Their
equations' residuals, −λ∂η − (λ²/2)∇²η + Vη over η and λ∂η* − (λ²/2)∇²η* + Vη* over η*, come out as −H − (λ/2n)C
and −H + (λ/2n)C, with C = ∂n + ∇·(n∇S) and H = ∂S + |∇S|²/2 − V − Q, Q = −(λ²/2)∇²√n/√n: continuity and
Hamilton–Jacobi give the pair, in one dimension and in three. Two explicit cases close it: the harmonic ground state,
n = e^{−ωx²/λ} with S = λωt/2, and the spreading Gaussian, n = e^{−x²/(2λt)}/√t with S = −(λ/2)ln n, each obeying
continuity and Hamilton–Jacobi, each giving ends that obey the pair.

The second route of step.schrodinger.pair; its first route is workings/pair_equivalence.py, which starts from the ends.

Writes workings/out/pair_inverse.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

STEP = 'step.schrodinger.pair'

C = Checks('pair_inverse', HERE.parent)

t = sp.Symbol('t', real=True)
lam, omega = sp.symbols('lambda omega', positive=True)


def residuals(coordinates, density, phase, potential):
    """Continuity's and Hamilton–Jacobi's residuals for the given density and phase, then the backward and forward ends'
    residuals over the ends built from them."""
    def laplacian(f):
        return sum(sp.diff(f, x, 2) for x in coordinates)
    root = sp.sqrt(density)
    q = -lam ** 2 / 2 * laplacian(root) / root
    flow = sp.diff(density, t) + sum(sp.diff(density * sp.diff(phase, x), x) for x in coordinates)
    action = sp.diff(phase, t) + sum(sp.diff(phase, x) ** 2 for x in coordinates) / 2 - potential - q
    later = root * sp.exp(phase / lam)
    earlier = root * sp.exp(-phase / lam)
    backward = (-lam * sp.diff(later, t) - lam ** 2 / 2 * laplacian(later) + potential * later) / later
    forward = (lam * sp.diff(earlier, t) - lam ** 2 / 2 * laplacian(earlier) + potential * earlier) / earlier
    return flow, action, backward, forward


def vanishes(expression):
    return sp.simplify(expression) == 0


for label, coordinates in (('line', (sp.Symbol('x', real=True),)), ('space', sp.symbols('x1:4', real=True))):
    density = sp.Function('n', positive=True)(*coordinates, t)
    phase = sp.Function('S', real=True)(*coordinates, t)
    potential = sp.Function('V', real=True)(*coordinates)
    flow, action, backward, forward = residuals(coordinates, density, phase, potential)
    C.check(STEP, label, f'in {"one dimension" if label == "line" else "three dimensions"}, the ends built from n and S '
            'have residuals −H − (λ/2n)C and −H + (λ/2n)C, for any n > 0, S and V: continuity and Hamilton–Jacobi '
            'with −(V + Q) give the pair', vanishes(backward + action + lam / (2 * density) * flow)
            and vanishes(forward + action - lam / (2 * density) * flow), route='second')

x = sp.Symbol('x', real=True)
cases = {
    'ground_state': (sp.exp(-omega * x ** 2 / lam), lam * omega * t / 2, omega ** 2 * x ** 2 / 2),
    'spreading': (sp.exp(-x ** 2 / (2 * lam * t)) / sp.sqrt(t), None, 0),
}
for label, (density, phase, potential) in cases.items():
    if phase is None:
        phase = -lam / 2 * sp.log(density)
    found = residuals((x,), density, phase, potential)
    C.check(STEP, label, ('the harmonic ground state, n = e^{−ωx²/λ}, S = λωt/2 under V = ω²x²/2' if label == 'ground_state'
                          else 'the spreading Gaussian, n = e^{−x²/(2λt)}/√t, S = −(λ/2)ln n, with no potential')
            + ', obeys continuity and Hamilton–Jacobi, and its ends obey the pair', all(vanishes(r) for r in found),
            route='second')

sys.exit(C.finish())
