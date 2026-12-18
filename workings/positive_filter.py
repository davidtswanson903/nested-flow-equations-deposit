#!/usr/bin/env python3
"""A positive filter's unresolved stress is a covariance, so positive semidefinite.

A linear filter F leaves on two fields the stress τ_F(w₁, w₂) = F(w₁w₂) − F(w₁)F(w₂) (definition.filtering). At a
point a positive, normalized filter is an average, F(w) = Σ_k g_k w(y_k) with every g_k ≥ 0 and Σ_k g_k = 1, or
its continuum limit ∫G(x − y)w(y)dy with G ≥ 0 and ∫G = 1; there τ_F(v_i, v_j) is the covariance of v under the
weights, Σ_k g_k (v_k − Fv)_i (v_k − Fv)_j, and every quadratic form ζ_i ζ_j τ_F(v_i, v_j) = F((ζ·(v − Fv))²) is a
filtered square, at least zero (Vreman, Geurts and Kuerten, cited.positive_filter; the covariance form is that of
any probability measure). The identity is linear in the weights, so the discrete average settles the continuum's.

Its step, its checks filed under it:
  step.positive_filter.covariance  first route: with five general weights summing to one and five general values of
                                   a three-component field, F(v_iv_j) − F(v_i)F(v_j) = Σ_k g_k(v_k − Fv)_i(v_k − Fv)_j
                                   in all nine components, and ζ_iζ_jτ_ij = Σ_k g_k(ζ·(v_k − Fv))²; the identity
                                   fails when the weights do not sum to one. Second route: random positive
                                   normalized filters on a periodic grid leave no negative eigenvalue of τ_F at any
                                   point, and a normalized filter with one negative weight leaves one

Writes workings/out/positive_filter.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks, vanishes  # noqa: E402

COVARIANCE = 'step.positive_filter.covariance'
POINTS = 5

C = Checks('positive_filter', HERE.parent)

g = sp.symbols(f'g1:{POINTS + 1}')
v = [[sp.Symbol(f'v{k}_{i}') for i in range(3)] for k in range(POINTS)]
zeta = sp.symbols('zeta1:4')
normalized = {g[-1]: 1 - sp.Add(*g[:-1])}


def filtered(values):
    return sp.Add(*[g[k] * values[k] for k in range(POINTS)])


mean = [filtered([v[k][i] for k in range(POINTS)]) for i in range(3)]
stress = sp.Matrix(3, 3, lambda i, j: filtered([v[k][i] * v[k][j] for k in range(POINTS)]) - mean[i] * mean[j])
covariance = sp.Matrix(3, 3, lambda i, j: filtered([(v[k][i] - mean[i]) * (v[k][j] - mean[j]) for k in range(POINTS)]))
C.check(COVARIANCE, 'covariance', 'with weights summing to one, F(v_iv_j) − F(v_i)F(v_j) = '
        'Σ_k g_k(v_k − Fv)_i(v_k − Fv)_j in all nine components, for five general weights and values',
        vanishes((stress - covariance).subs(normalized)))
form = sp.Add(*[zeta[i] * zeta[j] * stress[i, j] for i in range(3) for j in range(3)])
squares = filtered([sp.Add(*[zeta[i] * (v[k][i] - mean[i]) for i in range(3)]) ** 2 for k in range(POINTS)])
C.check(COVARIANCE, 'squares', 'so ζ_iζ_jτ_ij = Σ_k g_k(ζ·(v_k − Fv))², a sum of squares with weights g_k ≥ 0',
        vanishes((form - squares).subs(normalized)))
C.check(COVARIANCE, 'normalization', 'the identity needs the weights to sum to one: without it the two sides differ',
        not vanishes(stress - covariance))

# ==== second route: filters on a periodic grid =========================================================================
rng = np.random.default_rng(20261217)
SITES = 64
cells = np.arange(SITES)
field = sum(rng.normal(size=(3, 1)) * np.cos(2 * np.pi * m * cells / SITES + rng.uniform(0, 2 * np.pi, size=(3, 1)))
            for m in range(1, 6))                                          # a smooth three-component field


def least_eigenvalue(weights):
    """The least eigenvalue of τ_F over the grid, F the periodic convolution with the given weights."""
    width = len(weights) // 2

    def conv(f):
        return sum(weights[s + width] * np.roll(f, -s, axis=-1) for s in range(-width, width + 1))
    mean_ = conv(field)
    tau = np.einsum('i...,j...->ij...', field, field)
    tau = np.stack([np.stack([conv(tau[i, j]) for j in range(3)]) for i in range(3)]) - np.einsum(
        'i...,j...->ij...', mean_, mean_)
    return min(np.linalg.eigvalsh(tau[:, :, site]).min() for site in range(SITES))


positive = []
for _ in range(20):
    weights = rng.uniform(0, 1, size=9)
    positive.append(least_eigenvalue(weights / weights.sum()))
signed = np.array([0.3, 0.3, 0.3, 0.3, -0.2])                                # sums to one, one weight negative
negative = least_eigenvalue(signed / signed.sum())
C.check(COVARIANCE, 'grid', 'twenty random positive normalized filters of nine weights on a periodic grid of 64 sites '
        'leave τ_F no eigenvalue below −10⁻¹², and a normalized filter with one negative weight leaves a negative one',
        min(positive) > -1e-12 and negative < -1e-3, route='second',
        detail=f'least over the positive filters {min(positive):.2e}; with a negative weight {negative:.3f}')

sys.exit(C.finish())
