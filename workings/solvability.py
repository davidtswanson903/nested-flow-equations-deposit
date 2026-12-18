#!/usr/bin/env python3
"""The solvability lemma on the torus of side L, closed space's model, symbolically.

A periodic U is a Fourier sum over modes m ∈ ℤ³, each with phase 2π(m·x)/L and wavenumber k = 2πm/L. Along each x_i
the integral of ∂ᵢ²U from 0 to L is the boundary term [∂ᵢU] from 0 to L, zero by periodicity, so ∇²U has zero mean
and ∇²U = f needs f's mean to vanish. When it does, U = −Σ f̂_k/|k|² e^{ik·x} over the modes k ≠ 0 solves it, and a
solution of ∇²W = 0 is its constant mode alone, so the solution is unique up to a constant; with a mean f₀ left in f,
∇²U − f is −f₀ everywhere.

Its steps, each check filed under one; the second routes are on a periodic grid, in workings/solvability_grid.py:
  step.solvability.mean      ported: the boundary terms, each zero, on a sum of three modes with symbolic coefficients;
                             and ∇²U integrated over the cube, zero with the constant mode kept
  step.solvability.solution  the solution's coefficients, the residual left by a mean, and the only solutions of
                             ∇²W = 0, on a finite Fourier sum

Writes workings/out/solvability.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

MEAN = 'step.solvability.mean'
SOLUTION = 'step.solvability.solution'

C = Checks('solvability', HERE.parent)

XS = sp.symbols('x1:4', real=True)
edge = sp.Symbol('L', positive=True)
MODES = ((1, 0, 0), (0, 2, 1), (1, -1, 3))


def angle(mode):
    return 2 * sp.pi * sum(m * x for m, x in zip(mode, XS)) / edge


def wavenumber_squared(mode):
    return (2 * sp.pi / edge) ** 2 * sum(m ** 2 for m in mode)


def fourier_sum(cosines, sines, modes=MODES, constant=0):
    return constant + sum(a * sp.cos(angle(m)) + b * sp.sin(angle(m)) for a, b, m in zip(cosines, sines, modes))


def laplacian(f):
    return sum(sp.diff(f, x, 2) for x in XS)


def nonzero(expressions):
    return sum(sp.simplify(e) != 0 for e in expressions)


# ==== the mean, ported =================================================================================================
a = sp.symbols(f'a1:{len(MODES) + 1}', real=True)
b = sp.symbols(f'b1:{len(MODES) + 1}', real=True)
u = fourier_sum(a, b)
ends = [sp.expand(sp.diff(u, XS[i]).subs(XS[i], edge) - sp.diff(u, XS[i]).subs(XS[i], 0), deep=True) for i in range(3)]
left = nonzero(ends)
C.check(MEAN, 'boundary', 'along each xᵢ, ∫₀ᴸ ∂ᵢ²U dxᵢ is the boundary term [∂ᵢU] from 0 to L, zero for a periodic U, on a '
        'sum of three modes with symbolic coefficients', left == 0, detail=f'boundary terms left {left}')
a0 = sp.Symbol('a0', real=True)
total = laplacian(fourier_sum(a, b, constant=a0))
for x in XS:
    total = sp.integrate(sp.expand(total, trig=True), (x, 0, edge))
C.check(MEAN, 'integral', '∇²U integrated over the cube [0, L]³ is zero, with U’s constant mode kept: ∇²U has zero mean, '
        'so ∇²U = f needs f’s mean to vanish', sp.simplify(total) == 0)

# ==== the solution =====================================================================================================
c = sp.symbols(f'c1:{len(MODES) + 1}', real=True)
d = sp.symbols(f'd1:{len(MODES) + 1}', real=True)
f0 = sp.Symbol('f0', real=True)
f = fourier_sum(c, d, constant=f0)
solution = fourier_sum([-ci / wavenumber_squared(m) for ci, m in zip(c, MODES)],
                       [-di / wavenumber_squared(m) for di, m in zip(d, MODES)])
mean = sp.integrate(sp.integrate(sp.integrate(f, (XS[0], 0, edge)), (XS[1], 0, edge)), (XS[2], 0, edge)) / edge ** 3
C.check(SOLUTION, 'existence', 'with f’s mean f₀ zero, U = −Σ f̂_k/|k|² e^{ik·x} over the modes k ≠ 0 solves ∇²U = f; '
        'f₀ is f’s mean over the cube', nonzero([laplacian(solution) - f.subs(f0, 0)]) == 0 and sp.simplify(mean - f0) == 0)
C.check(SOLUTION, 'mean_left', 'with a mean f₀ left in f, the same U leaves ∇²U − f = −f₀ at every point, and no added '
        'mode changes that, since ∇² sends the constant mode to zero', nonzero([laplacian(solution) - f + f0]) == 0
        and laplacian(a0) == 0)
p = sp.symbols(f'p1:{len(MODES) + 1}', real=True)
q = sp.symbols(f'q1:{len(MODES) + 1}', real=True)
w0 = sp.Symbol('w0', real=True)
basis = sp.symbols(f'e1:{2 * len(MODES) + 1}')
flat = laplacian(fourier_sum(p, q, constant=w0)).subs(
    {**{sp.cos(angle(m)): e for m, e in zip(MODES, basis[:len(MODES)])},
     **{sp.sin(angle(m)): e for m, e in zip(MODES, basis[len(MODES):])}})
coefficients = sp.Poly(sp.expand(flat), *basis).coeffs()
kernel = sp.solve(coefficients, [*p, *q, w0], dict=True)
C.check(SOLUTION, 'unique', 'the only Fourier sums with ∇²W = 0 are the constant ones: every other coefficient is zero '
        'and the constant is free, so two solutions of ∇²U = f differ by a constant',
        len(coefficients) == 2 * len(MODES) and kernel == [{v: 0 for v in (*p, *q)}])

sys.exit(C.finish())
