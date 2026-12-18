#!/usr/bin/env python3
"""The static pair's parts 1 to 3, exactly: a diffusion at λ/2 weighted by a harmonic V and fixed at two ends.

R is Wiener measure at λ/2 weighted by e^{−(1/λ)∫V dτ}; with V = ω²x²/2 its kernel, that of (λ/2)∂² − V/λ, is
Mehler's (Mehler 1866), here written in p = e^{ωτ} so that every check is an identity of rational functions:

    K_τ(x₀, x) = (ωp/(πλ(p² − 1)))^{1/2} exp(−ω((x² + x₀²)(p² + 1) − 4x x₀ p)/(2λ(p² − 1))).

Nothing rests on the citation: the kernel is checked to solve its equation, to start as the heat kernel at λ/2 and to
compose. With Gaussian ends f(x₀) = e^{−α(x₀ − m₀)²} and g(x_T) = e^{−β(x_T − m_T)²}, P = f(X₀)g(X_T)R, every integral
is Gaussian and is done in closed form by gaussian_integral.

Its checks, each filed under one step:
  step.static_pair.factorization  P's density at τ, ∫∫f(x₀)K_τ(x₀, x)K_{T−τ}(x, x_T)g(x_T), is η*(x, τ)η(x, τ);
                                  the kernel composes (K_s then K_t is K_{s+t}), so carrying η back over a further
                                  time gives η at the earlier time, and ∫η*η dx is the same at every τ
  step.static_pair.heat_pair      η* = ∫K_τ(x₀, x)f(x₀)dx₀ obeys λ∂_τη* = (λ²/2)η*″ − Vη* and η = ∫K_{T−τ}(x, x_T)g
                                  dx_T obeys −λ∂_τη = (λ²/2)η″ − Vη, the static pair; in three dimensions with
                                  V = Σω_i²x_i²/2 the products of the ends obey it too
  step.static_pair.potential      the harmonic V = ω²x²/2, and Σω_i²x_i²/2 in three dimensions, is bounded below,
                                  its least value 0 at the origin: the condition under which the theorem draws the
                                  Feynman–Kac formula (Kac 1949); second route: its Hessian positive definite
  step.static_pair.ends           second route: on a chain of two sites with a positive kernel, the system
                                  f_i(Kg)_i = ρ₀(i), g_j(Kᵀf)_j = ρ_T(j) has one positive solution once f₀ = 1 fixes the
                                  scale f → cf, g → g/c

Writes workings/out/two_ends.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

POTENTIAL = 'step.static_pair.potential'
FACTORIZATION = 'step.static_pair.factorization'
HEAT_PAIR = 'step.static_pair.heat_pair'
ENDS = 'step.static_pair.ends'

C = Checks('two_ends', HERE.parent)

lam, omega = sp.symbols('lambda omega', positive=True)
alpha, beta = sp.symbols('alpha beta', positive=True)
x, x0, x1, x2, xT, m0, mT = sp.symbols('x x_0 x_1 x_2 x_T m_0 m_T', real=True)
p, q, r_, growth_T = sp.symbols('p q r P', positive=True)      # e^{ωτ}, e^{ω(T − τ)}, e^{ωt}, e^{ωT}
tau = sp.Symbol('tau', positive=True)


def potential(at):
    return omega ** 2 * at ** 2 / 2


def kernel(start, end, growth):
    """Mehler's kernel (Mehler 1866) over a time τ, growth = e^{ωτ}, as (its square's prefactor, its exponent)."""
    return (omega * growth / (sp.pi * lam * (growth ** 2 - 1)),
            -omega * ((start ** 2 + end ** 2) * (growth ** 2 + 1) - 4 * start * end * growth) / (2 * lam * (growth ** 2 - 1)))


def times(*factors):
    """The product of functions held as (prefactor², exponent)."""
    return sp.Mul(*[f[0] for f in factors]), sp.Add(*[f[1] for f in factors])


def gaussian_integral(function, var):
    """∫ e^{E}√w d(var) over the line for E = −A var² + B var + C and w free of var: (w π/A, B²/4A + C)."""
    weight, exponent = function
    if sp.simplify(sp.diff(exponent, var, 3)) != 0 or var in weight.free_symbols:
        raise ValueError('not a Gaussian integrand')
    A = sp.cancel(-sp.diff(exponent, var, 2) / 2)
    B = sp.cancel(sp.diff(exponent, var).subs(var, 0))
    C = sp.cancel(exponent.subs(var, 0))
    return sp.cancel(weight * sp.pi / A), sp.cancel(B ** 2 / (4 * A) + C)


def log_of(function):
    return sp.log(function[0]) / 2 + function[1]


def heat_residual(function, var, growth):
    """λω·growth·∂_growth ln F − (λ²/2)((∂ ln F)² + ∂² ln F) + V: zero when λ∂_τF = (λ²/2)F″ − VF with
    growth = e^{ωτ}, and when −λ∂_τF = (λ²/2)F″ − VF with growth = e^{ω(T − τ)}, since then ∂_τ = −ω·growth·∂_growth."""
    ln = log_of(function)
    return sp.cancel(sp.together(lam * omega * growth * sp.diff(ln, growth)
                                 - lam ** 2 / 2 * (sp.diff(ln, var) ** 2 + sp.diff(ln, var, 2)) + potential(var)))


def same(first, second):
    """Two functions held as (prefactor², exponent) are equal: equal prefactors and exponents."""
    return sp.cancel(first[0] - second[0]) == 0 and sp.cancel(sp.together(first[1] - second[1])) == 0


# ==== the kernel ======================================================================================================
K = kernel(x0, x, p)
C.check(HEAT_PAIR, 'kernel_equation', 'Mehler’s kernel solves λ∂_τK = (λ²/2)∂²K − VK in its end point, V = ω²x²/2',
        heat_residual(K, x, p) == 0)
C.check(HEAT_PAIR, 'kernel_symmetric', 'it is symmetric in its two points, so it solves the same equation in its start',
        same(K, kernel(x, x0, p)))

hyperbolic = sp.log(omega / (2 * sp.pi * lam * sp.sinh(omega * tau))) / 2 \
    - omega * ((x ** 2 + x0 ** 2) * sp.cosh(omega * tau) - 2 * x * x0) / (2 * lam * sp.sinh(omega * tau))
free = -sp.log(2 * sp.pi * lam * tau) / 2 - (x - x0) ** 2 / (2 * lam * tau)
C.check(HEAT_PAIR, 'kernel_start', 'as τ → 0 its logarithm differs from the heat kernel’s at λ/2 by a vanishing amount, so it '
        'starts at δ(x − x₀); as ω → 0 it is the heat kernel at λ/2; in p = e^{ωτ} it is the hyperbolic form',
        sp.limit(hyperbolic - free, tau, 0, '+') == 0 and sp.simplify(sp.limit(hyperbolic, omega, 0) - free) == 0
        and sp.simplify((log_of(K) - hyperbolic).subs(p, sp.exp(omega * tau)).rewrite(sp.exp)) == 0)

composed = gaussian_integral(times(kernel(x0, x1, p), kernel(x1, x2, r_)), x1)
C.check(FACTORIZATION, 'kernel_composes', 'the kernel composes: ∫K_s(x₀, x₁)K_t(x₁, x₂)dx₁ = K_{s+t}(x₀, x₂), the '
        'semigroup property of R', same(composed, kernel(x0, x2, p * r_)))

# ==== the ends =========================================================================================================
f_end = (sp.Integer(1), -alpha * (x0 - m0) ** 2)
g_end = (sp.Integer(1), -beta * (xT - mT) ** 2)
forward = gaussian_integral(times(kernel(x0, x, p), f_end), x0)          # η*(x, τ), p = e^{ωτ}
backward = gaussian_integral(times(kernel(x, xT, q), g_end), xT)         # η(x, τ), q = e^{ω(T − τ)}
C.check(HEAT_PAIR, 'forward', 'η*(x, τ) = ∫K_τ(x₀, x)f(x₀)dx₀ obeys λ∂_τη* = (λ²/2)η*″ − Vη*, the static pair’s first '
        'equation, for Gaussian f of any width and centre', heat_residual(forward, x, p) == 0)
C.check(HEAT_PAIR, 'backward', 'η(x, τ) = ∫K_{T−τ}(x, x_T)g(x_T)dx_T obeys −λ∂_τη = (λ²/2)η″ − Vη, its second, for '
        'Gaussian g', heat_residual(backward, x, q) == 0)

marginal = gaussian_integral(gaussian_integral(times(f_end, kernel(x0, x, p), kernel(x, xT, q), g_end), x0), xT)
C.check(FACTORIZATION, 'marginal', 'P’s density at τ, ∫∫f(x₀)K_τ(x₀, x)K_{T−τ}(x, x_T)g(x_T)dx₀dx_T, is η*(x, τ)η(x, τ)',
        same(marginal, times(forward, backward)))

carried = gaussian_integral(times(kernel(x1, x, r_), (backward[0], backward[1])), x)   # η at x₁, a time t earlier
earlier = backward[0].subs(q, q * r_), backward[1].subs(q, q * r_).subs(x, x1)
C.check(FACTORIZATION, 'carried', 'η carried back over a further time t by the kernel is η at the earlier time: '
        '∫K_t(x₁, x)η(x, τ)dx = η(x₁, τ − t), so integrating a later point out of P’s two-time density leaves η*η',
        same(carried, (earlier[0], earlier[1])))

mass = gaussian_integral(times(forward, backward), x)
mass_in_p = (mass[0].subs(q, growth_T / p), mass[1].subs(q, growth_T / p))
C.check(FACTORIZATION, 'mass', '∫η*η dx is the same at every τ: in p = e^{ωτ} with e^{ω(T − τ)} = e^{ωT}/p its '
        'derivative vanishes', sp.cancel(sp.together(sp.diff(log_of(mass_in_p), p))) == 0)

# three dimensions: V = Σω_i²x_i²/2 separates, and the products of one-dimensional ends obey the pair
xs = sp.symbols('y_1 y_2 y_3', real=True)
omegas = sp.symbols('omega_1 omega_2 omega_3', positive=True)
tt = sp.Symbol('t', positive=True)
parts = [sp.Function(f'h_{i}')(xs[i], tt) for i in range(3)]
rule = {sp.Derivative(parts[i], tt): (lam ** 2 / 2 * sp.diff(parts[i], xs[i], 2) - omegas[i] ** 2 * xs[i] ** 2 / 2 * parts[i])
        / lam for i in range(3)}
product = parts[0] * parts[1] * parts[2]
space_residual = (lam * sp.diff(product, tt)).subs(rule) - (lam ** 2 / 2 * sum(sp.diff(product, y, 2) for y in xs)
                                                            - sum(w ** 2 * y ** 2 / 2 for w, y in zip(omegas, xs)) * product)
C.check(HEAT_PAIR, 'three_dimensions', 'in three dimensions with V = Σω_i²x_i²/2, a product of ends each obeying the '
        'one-dimensional equation in its own coordinate obeys λ∂_τη* = (λ²/2)∇²η* − Vη*', sp.expand(space_residual) == 0)

# ==== the condition on V: a potential bounded below ====================================================================
# The Feynman–Kac formula (Kac 1949) gives the weighted measure the kernel of (λ/2)∇² − V/λ for a potential bounded
# below; the theorem states that condition where it sets V, and these checks hold the harmonic V of every check above
# to it. Its least value over the line, sympy's minimum over the reals, and over space, the sum of each coordinate's.
CONDITIONED = potential(x)                       # the potential held to the condition, as the checks above use it


def least(function, variables):
    """The least value of a sum of one-coordinate terms over the whole space: the sum of each term's minimum."""
    terms = sp.Add.make_args(sp.expand(function))
    return sp.Add(*(sp.minimum(t, next(iter(t.free_symbols & set(variables))), sp.S.Reals) for t in terms))


one_line = least(CONDITIONED, [x])
C.check(POTENTIAL, 'bounded_below', 'V = ω²x²/2 is bounded below: its least value over the line is 0, at x = 0',
        one_line.is_finite is True and one_line == 0 and CONDITIONED.subs(x, 0) == 0, detail=f'least value {one_line}')
space_potential = sum(w ** 2 * y ** 2 / 2 for w, y in zip(omegas, xs))
over_space = least(space_potential, xs)
C.check(POTENTIAL, 'bounded_below_3d', 'V = Σω_i²x_i²/2 is bounded below in three dimensions, its least value 0',
        over_space.is_finite is True and over_space == 0, detail=f'least value {over_space}')
hessian = sp.hessian(space_potential, xs)
C.check(POTENTIAL, 'positive_form', 'the quadratic form’s Hessian diag(ω₁², ω₂², ω₃²) is positive definite and V and '
        'its gradient vanish at the origin, so V ≥ 0 everywhere', hessian.is_positive_definite is True
        and space_potential.subs({y: 0 for y in xs}) == 0
        and all(sp.diff(space_potential, y).subs({z: 0 for z in xs}) == 0 for y in xs), route='second')

# ==== second route of part 3: two sites, exactly ======================================================================
# On a finite chain with a positive kernel, Schrödinger's problem is the scaling of that kernel to given marginals; its
# positive solution exists and is unique up to f → cf, g → g/c (Sinkhorn 1964 for the doubly stochastic case). Here
# the two-site system is solved outright, apart from the iterative fitting of workings/lattice_chain.py.
step_matrix = sp.Matrix([[sp.Rational(3, 4), sp.Rational(1, 4)], [sp.Rational(1, 4), sp.Rational(3, 4)]]) \
    * sp.diag(sp.Rational(1, 2), sp.Rational(4, 5))                                # lazy walk, weights e^{−VΔτ/λ}
chain = step_matrix ** 3
start_density = [sp.Rational(1, 3), sp.Rational(2, 3)]
end_density = [sp.Rational(3, 5), sp.Rational(2, 5)]
f1, g0, g1 = sp.symbols('f_1 g_0 g_1')
fs, gs = [sp.Integer(1), f1], [g0, g1]
system = [fs[i] * sum(chain[i, j] * gs[j] for j in range(2)) - start_density[i] for i in range(2)] \
    + [gs[j] * sum(fs[i] * chain[i, j] for i in range(2)) - end_density[j] for j in range(2)]
solutions = sp.solve(system[:3], [f1, g0, g1], dict=True)
positive = [s for s in solutions if all(v.is_real and v > 0 for v in s.values())]
C.check(ENDS, 'two_sites', 'on a two-site chain with a positive three-step kernel, the system f_i(Kg)_i = ρ₀(i), '
        'g_j(Kᵀf)_j = ρ_T(j) with f₀ = 1 has exactly one positive solution, and it meets the fourth equation',
        len(positive) == 1 and sp.simplify(system[3].subs(positive[0])) == 0, route='second',
        detail=f'{len(solutions)} solutions, {len(positive)} positive')

sys.exit(C.finish())
