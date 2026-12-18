#!/usr/bin/env python3
"""The closure as Korteweg's capillary stress: Madelung's fluid is an Euler–Korteweg fluid.

Korteweg's capillary stress for a capillarity K(n) is (n∇·(K∇n) + ½(K − nK′)|∇n|²)I − K∇n⊗∇n, and an Euler–Korteweg
fluid (Carles, Danchin and Saut, Nonlinearity 25 (2012) 2843, cited.korteweg_fluid) carries its negative in the
momentum flux, where the deposit's unresolved stress τ enters the flow's equation (definition.flow). The closure is
τ_c = (λ²/4)(∇n∇n/n − I∇²n) (theorem.schrodinger). Symbolic in three dimensions for a general positive n(x).

Its step, its checks filed under it:
  step.korteweg.tensor  first route, in three dimensions: the capillarity matching τ_c's ∇n⊗∇n term is
                        K = λ²/(4n), and with it −[(n∇·(K∇n) + ½(K − nK′)|∇n|²)I − K∇n⊗∇n] equals τ_c in all nine
                        components; second route, apart: the one-dimensional reduction with K a general function,
                        −(nKn″ + ½nK′n′² − ½Kn′²), which K = λ²/(4n) through its derivative K′ = −λ²/(4n²) turns into
                        τ_c's (λ²/4)(n′²/n − n″); and the divergences, the stress of a general K having divergence
                        −n∇(∇·(K∇n) − ½K′|∇n|²), which at K = λ²/(4n) is n∇Q, Q = −(λ²/2)∇²√n/√n, as τ_c's is

Writes paper/displays/display.korteweg.capillarity.tex and workings/out/korteweg.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import N3, Checks, vanishes  # noqa: E402

TENSOR = 'step.korteweg.tensor'

C = Checks('korteweg', HERE.parent)

X = sp.symbols('x1:4', real=True)
lam = sp.Symbol('lambda', positive=True)
nu = sp.Symbol('n', positive=True)          # the density as a variable, of which the capillarity is a function
n = sp.Function('n', positive=True)(*X)     # the density as a field
grad = [sp.diff(n, x) for x in X]
grad2 = sp.Add(*[g ** 2 for g in grad])


def laplacian(f):
    return sp.Add(*[sp.diff(f, x, 2) for x in X])


def korteweg(K, dK):
    """Korteweg's capillary stress (n∇·(K∇n) + ½(K − nK′)|∇n|²)I − K∇n⊗∇n, for K and K′ as expressions in the field."""
    divergence = sp.Add(*[sp.diff(K * grad[k], X[k]) for k in N3])
    scalar = n * divergence + sp.Rational(1, 2) * (K - n * dK) * grad2
    return sp.Matrix(3, 3, lambda i, j: scalar * int(i == j) - K * grad[i] * grad[j])


tau_c = sp.Matrix(3, 3, lambda i, j: lam ** 2 / 4 * (grad[i] * grad[j] / n - int(i == j) * laplacian(n)))
Q = -lam ** 2 / 2 * laplacian(sp.sqrt(n)) / sp.sqrt(n)

# ==== first route: three dimensions, the capillarity solved for, then every component ==================================
k = sp.Symbol('K')
off = sp.solve(sp.Eq(-(-k * grad[0] * grad[1]), tau_c[0, 1]), k)
C.check(TENSOR, 'capillarity', 'the capillarity whose −K∇n⊗∇n term matches τ_c’s (λ²/4)∇n∇n/n is one, K = λ²/(4n)',
        len(off) == 1 and vanishes(off[0] - lam ** 2 / (4 * n), 'rational'), detail=f'K = {off}')
K_of = off[0].subs(n, nu)                   # K as a function of the density
K = K_of.subs(nu, n)
dK = sp.diff(K_of, nu).subs(nu, n)
C.check(TENSOR, 'tensor', 'with K = λ²/(4n), −[(n∇·(K∇n) + ½(K − nK′)|∇n|²)I − K∇n⊗∇n] = τ_c in all nine components, '
        'for a general positive n(x) in three dimensions', vanishes(-korteweg(K, dK) - tau_c, 'rational'))
C.display('display.korteweg.capillarity', TENSOR, sp.latex(K_of), 'K')

# ==== second route: the one-dimensional reduction through K′, for a general capillarity ================================
x = sp.Symbol('x', real=True)
n1 = sp.Function('n', positive=True)(x)
Kf = sp.Function('K')
d1, d2 = sp.diff(n1, x), sp.diff(n1, x, 2)
reduced = -(n1 * sp.diff(Kf(n1) * d1, x) + sp.Rational(1, 2) * (Kf(n1) - n1 * sp.diff(Kf(n1), n1)) * d1 ** 2
            - Kf(n1) * d1 ** 2)
general = -(n1 * Kf(n1) * d2 + sp.Rational(1, 2) * n1 * sp.diff(Kf(n1), n1) * d1 ** 2 - sp.Rational(1, 2) * Kf(n1) * d1 ** 2)
C.check(TENSOR, 'one_dimension', 'in one dimension the stress of a general capillarity K(n) is '
        '−(nKn″ + ½nK′n′² − ½Kn′²)', vanishes(sp.expand(sp.expand(reduced).doit()) - sp.expand(general.doit())),
        route='second')
capillarity = sp.Lambda(nu, lam ** 2 / (4 * nu))
at_K = general.replace(Kf, capillarity).doit()
C.check(TENSOR, 'one_dimension_closure', 'with K = λ²/(4n) and K′ = −λ²/(4n²) it is (λ²/4)(n′²/n − n″), '
        'τ_c in one dimension', vanishes(at_K - lam ** 2 / 4 * (d1 ** 2 / n1 - d2), 'rational'), route='second')

# ==== second route: the divergences =====================================================================================
Kg = Kf(n)
dKg = sp.diff(Kf(nu), nu).subs(nu, n)
stress = -korteweg(Kg, dKg)
potential = sp.Add(*[sp.diff(Kg * grad[k], X[k]) for k in N3]) - dKg * grad2 / 2
left = [sp.Add(*[sp.diff(stress[i, j], X[j]) for j in N3]) + n * sp.diff(potential, X[i]) for i in N3]
C.check(TENSOR, 'divergence_general', 'for a general capillarity K(n) the stress −[(n∇·(K∇n) + ½(K − nK′)|∇n|²)I − '
        'K∇n⊗∇n] has divergence −n∇(∇·(K∇n) − ½K′|∇n|²)', vanishes([sp.expand(e.doit()) for e in left]),
        route='second')
C.check(TENSOR, 'divergence_closure', 'at K = λ²/(4n), ∇·(K∇n) − ½K′|∇n|² = −Q, so that divergence is n∇Q, '
        'as ∇·τ_c is', vanishes(potential.replace(Kf, capillarity).doit() + Q, 'rational')
        and vanishes([sp.Add(*[sp.diff(tau_c[i, j], X[j]) for j in N3]) - n * sp.diff(Q, X[i]) for i in N3],
                     'rational'), route='second')

sys.exit(C.finish())
