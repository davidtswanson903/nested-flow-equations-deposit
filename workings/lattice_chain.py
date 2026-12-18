#!/usr/bin/env python3
"""The static pair's parts 1 to 3 on a lattice: a discrete-time walk weighted at each step and fixed at two ends.

One step of length Δτ on a periodic lattice of spacing h moves to each neighbour with probability s = λΔτ/(2h²) and
stays otherwise, the variance per step λΔτ of a diffusion at λ/2, and weights the site it lands on by
w = e^{−VΔτ/λ}. A path x₀, …, x_N then has weight f(x₀) Π_k p(x_{k−1}, x_k)w(x_k) g(x_N). The forward vector is
η*_0 = f, η*_k(y) = Σ_x η*_{k−1}(x)p(x, y)w(y); the backward one η_N = g, η_k(x) = Σ_y p(x, y)w(y)η_{k+1}(y).

Its checks, each filed under one step (written apart from workings/two_ends.py, whose code it does not use):
  step.static_pair.factorization  second route: every path of a short chain summed, exactly in rationals, gives the
                                  density at each step, equal to η*_kη_k at every site, with no use of that formula
  step.static_pair.heat_pair      second route: the forward and backward vectors' one-step equations tend, as Δτ = rh²
                                  and h shrink, to λ∂_τη* = (λ²/2)∇²η* − Vη* and −λ∂_τη = (λ²/2)∇²η − Vη, in one and
                                  in three dimensions; the forward vector converges at the measured order two in h
  step.static_pair.ends           first route: iterative proportional fitting (Deming and Stephan 1940; Sinkhorn 1964)
                                  from several starts meets given end densities and reaches one f and g up to the scale
                                  f → cf, g → g/c, and one joint law of the ends; it illustrates Schrödinger's problem
                                  on the lattice and does not replace its citation

Writes workings/out/lattice_chain.json; exits 1 on any failure.
"""
import itertools
import math
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

FACTORIZATION = 'step.static_pair.factorization'
HEAT_PAIR = 'step.static_pair.heat_pair'
ENDS = 'step.static_pair.ends'

C = Checks('lattice_chain', HERE.parent)


def walk(sites, move):
    """The lazy walk's step probabilities p(x, y) on a periodic line of the given sites."""
    return [[move if (y - x) % sites in (1, sites - 1) else (1 - 2 * move if x == y else 0 * move)
             for y in range(sites)] for x in range(sites)]


# ==== part 1 by enumeration ===========================================================================================
SITES, STEPS = 5, 4
move = Fraction(1, 4)
weight = [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)]      # e^{−V(y)Δτ/λ}
start = [Fraction(1), Fraction(2), Fraction(3), Fraction(2), Fraction(1)]                    # f
end = [Fraction(2), Fraction(1), Fraction(1), Fraction(3), Fraction(1)]                      # g
prob = walk(SITES, move)

density = [[Fraction(0)] * SITES for _ in range(STEPS + 1)]
for path in itertools.product(range(SITES), repeat=STEPS + 1):
    value = start[path[0]] * end[path[-1]]
    for k in range(1, STEPS + 1):
        value *= prob[path[k - 1]][path[k]] * weight[path[k]]
    if value:
        for k, site in enumerate(path):
            density[k][site] += value

forward = [start]
for _ in range(STEPS):
    forward.append([sum(forward[-1][x] * prob[x][y] for x in range(SITES)) * weight[y] for y in range(SITES)])
backward = [end]
for _ in range(STEPS):
    backward.insert(0, [sum(prob[x][y] * weight[y] * backward[0][y] for y in range(SITES)) for x in range(SITES)])
C.check(FACTORIZATION, 'enumeration', f'summing all {SITES ** (STEPS + 1)} paths of a {STEPS}-step chain on {SITES} '
        'sites, exactly in rationals, the density at every step and site equals η*_k(x)η_k(x)',
        all(density[k][x] == forward[k][x] * backward[k][x] for k in range(STEPS + 1) for x in range(SITES)),
        route='second', detail=f'total weight {sum(density[0])}')
C.check(FACTORIZATION, 'mass', 'the enumerated density’s total is the same at every step', len({sum(d) for d in density}) == 1,
        route='second')

# ==== part 2: the one-step equations and their limit ==================================================================
lam, h, ratio = sp.symbols('lambda h r', positive=True)
y = sp.Symbol('y', real=True)
phi, Vf = sp.Function('phi'), sp.Function('V')
dtau = ratio * h ** 2
s_ = lam * dtau / (2 * h ** 2)
landing = sp.exp(-Vf(y) * dtau / lam)
forward_step = ((s_ * phi(y - h) + (1 - 2 * s_) * phi(y) + s_ * phi(y + h)) * landing - phi(y)) / dtau
backward_step = (s_ * sp.exp(-Vf(y - h) * dtau / lam) * phi(y - h) + (1 - 2 * s_) * landing * phi(y)
                 + s_ * sp.exp(-Vf(y + h) * dtau / lam) * phi(y + h) - phi(y)) / dtau
target = lam / 2 * sp.diff(phi(y), y, 2) - Vf(y) * phi(y) / lam
line_ok = all(sp.simplify(sp.series(e, h, 0, 1).removeO() - target) == 0 for e in (forward_step, backward_step))

zs = sp.symbols('z_1 z_2 z_3', real=True)
psi, W = sp.Function('psi'), sp.Function('W')
shifted = lambda i, sign: psi(*[z + sign * h if j == i else z for j, z in enumerate(zs)])  # noqa: E731
space_step = ((sum(s_ * (shifted(i, 1) + shifted(i, -1)) for i in range(3)) + (1 - 6 * s_) * psi(*zs))
              * sp.exp(-W(*zs) * dtau / lam) - psi(*zs)) / dtau
space_target = lam / 2 * sum(sp.diff(psi(*zs), z, 2) for z in zs) - W(*zs) * psi(*zs) / lam
space_ok = sp.simplify(sp.series(space_step, h, 0, 1).removeO() - space_target) == 0
C.check(HEAT_PAIR, 'consistency', 'with Δτ = rh², the forward vector’s step (η*_k − η*_{k−1})/Δτ and the backward one’s '
        '(η_k − η_{k+1})/Δτ tend as h → 0 to (λ/2)∇²η − (V/λ)η, in one dimension and in three: λ times them are the '
        'static pair', line_ok and space_ok, route='second')

LENGTH, END_TIME, RATIO = 12.0, 0.5, 0.25                           # [−6, 6), τ₁, Δτ/h² with λ = 1


def carried_forward(sites):
    """The forward vector at τ₁ for V = x²/2 and f = e^{−(x − 1)²}, on `sites` points, in floats."""
    spacing = LENGTH / sites
    steps = round(END_TIME / (RATIO * spacing ** 2))
    stay, hop = 1 - RATIO, RATIO / 2                               # s = λΔτ/(2h²) with λ = 1
    points = [-LENGTH / 2 + j * spacing for j in range(sites)]
    land = [math.exp(-(z * z / 2) * RATIO * spacing ** 2) for z in points]
    vec = [math.exp(-(z - 1) ** 2) for z in points]
    for _ in range(steps):
        vec = [(stay * vec[j] + hop * (vec[j - 1] + vec[(j + 1) % sites])) * land[j] for j in range(sites)]
    return vec


levels = [48, 96, 192, 384]
solutions = {n: carried_forward(n) for n in levels}
errors = [max(abs(solutions[n][j] - solutions[2 * n][2 * j]) for j in range(n)) for n in levels[:-1]]
orders = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
C.check(HEAT_PAIR, 'convergence', 'the forward vector at τ = 1/2 for V = x²/2 converges as h halves (Δτ = h²/4), at '
        'the measured order two', all(abs(o - 2) < 0.1 for o in orders), route='second',
        detail='; '.join(f'order {o:.4f}' for o in orders) + '; ' + '; '.join(f'difference {e:.3e}' for e in errors))

# ==== part 3: iterative proportional fitting ==========================================================================
FIT_SITES, FIT_STEPS = 8, 6
fit_prob = walk(FIT_SITES, 1 / 8)
fit_weight = [math.exp(-0.1 * (j - 3.5) ** 2 / 4) for j in range(FIT_SITES)]
one_step = [[fit_prob[i][j] * fit_weight[j] for j in range(FIT_SITES)] for i in range(FIT_SITES)]
chain = [[float(i == j) for j in range(FIT_SITES)] for i in range(FIT_SITES)]
for _ in range(FIT_STEPS):
    chain = [[sum(chain[i][k] * one_step[k][j] for k in range(FIT_SITES)) for j in range(FIT_SITES)]
             for i in range(FIT_SITES)]
start_density = [1 + j for j in range(FIT_SITES)]
end_density = [1 + (j - 2) ** 2 for j in range(FIT_SITES)]
start_density = [v / sum(start_density) for v in start_density]
end_density = [v / sum(end_density) for v in end_density]


def fitted(guess, sweeps=400):
    """f, g with f_i(Kg)_i = ρ₀(i) and g_j(Kᵀf)_j = ρ_T(j), by alternating the two scalings from g = guess."""
    g = list(guess)
    for _ in range(sweeps):
        f = [start_density[i] / sum(chain[i][j] * g[j] for j in range(FIT_SITES)) for i in range(FIT_SITES)]
        g = [end_density[j] / sum(f[i] * chain[i][j] for i in range(FIT_SITES)) for j in range(FIT_SITES)]
    return f, g


starts = [[1.0] * FIT_SITES, [1.0 + j for j in range(FIT_SITES)], [1 / (1 + j * j) for j in range(FIT_SITES)],
          [math.exp(math.sin(j)) for j in range(FIT_SITES)]]
found = [fitted(guess) for guess in starts]
met = max(max(abs(f[i] * sum(chain[i][j] * g[j] for j in range(FIT_SITES)) - start_density[i]) for i in range(FIT_SITES))
          + max(abs(g[j] * sum(f[i] * chain[i][j] for i in range(FIT_SITES)) - end_density[j]) for j in range(FIT_SITES))
          for f, g in found)
scaled = [([v / f[0] for v in f], [v * f[0] for v in g]) for f, g in found]
spread = max(abs(a - b) for sf, sg in scaled[1:] for a, b in zip(sf + sg, scaled[0][0] + scaled[0][1]))
joint = [[[f[i] * chain[i][j] * g[j] for j in range(FIT_SITES)] for i in range(FIT_SITES)] for f, g in found]
joint_spread = max(abs(J[i][j] - joint[0][i][j]) for J in joint[1:] for i in range(FIT_SITES) for j in range(FIT_SITES))
C.check(ENDS, 'fitting', f'on {FIT_SITES} sites over {FIT_STEPS} steps, iterative proportional fitting from '
        f'{len(starts)} starts meets both end densities within 10⁻¹³', met < 1e-13, detail=f'largest miss {met:.2e}')
C.check(ENDS, 'one_solution', 'every start reaches the same f and g once f(0) = 1 fixes the scale f → cf, g → g/c, '
        'and the same joint law of the ends, within 10⁻¹²', spread < 1e-12 and joint_spread < 1e-12,
        detail=f'spread {spread:.2e}; joint {joint_spread:.2e}')

sys.exit(C.finish())
