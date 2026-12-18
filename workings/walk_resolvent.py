#!/usr/bin/env python3
"""The weight's kernel taken whole (lemma.kernel): the weight summed over lattice walks is the resolvent of the lattice
Laplacian, and in the continuum the kernel is Klein–Gordon's in imaginary time, clustering at the Compton length.

A walk on the lattice aℤ^D, D = d + 1 dimensions of imaginary-time spacetime, takes steps of length a to one of its 2D
neighbours, and the weight (lemma.weight), e^{−μ₀L}, gives each step the factor z = e^{−μ₀a}. With φ(k) = (1/D) Σ_i cos(k_i a)
the characteristic function of one step, the N-step walks from the origin sum, in Fourier space, to (2Dφ)^N, so the
weight summed over walks is Σ_N z^N (2Dφ)^N = 1/(1 − 2Dzφ) where 2D|z| < 1.

Its two steps, each check filed under it:
  step.flow_beneath.weight_kernel  the resolvent identity z a²(−Δ_a + m²) = 1 − 2Dzφ at m² = (1 − 2Dz)/(z a²), −Δ_a's
                                   symbol 2D(1 − φ)/a² tending to |k|²; the bare coefficient μ₀ = ln(2D + m²a²)/a
                                   that keeps m fixed, its series in a, and the divergence at a fixed coefficient;
                                   the Newtonian limit, √(|k|² + m²) = m + |k|²/2m − …, diffusion at c/2m, which is
                                   λ/2 at m = c/λ. Second route: the periodic lattice as matrices, the walks summed
                                   power by power against the inverse of z a²(−Δ_a + m²); the coefficient and the
                                   energy evaluated exactly at small a and small k
  step.flow_beneath.clustering     the radial kernels K₁(mr)/r in four dimensions and e^{−mr}/r in three solve
                                   (−∇² + m²)G = 0 off the origin, and K₁(mr)e^{mr}√r → √(π/2m): the kernel falls as
                                   e^{−mr}, correlation length 1/m, the Compton length λ/c at m = c/λ. Second route:
                                   the kernels as Fourier integrals of 1/(|k|² + m²), by quadrature at several r

Writes paper/displays/display.flow_beneath.resolvent.tex and display.flow_beneath.bare_coefficient.tex and
workings/out/walk_resolvent.json; exits 1 on any failure. Distinct from workings/weight_kernel.py, which integrates
the Newtonian limit's step kernel (lemma.weight_limit).
"""
import itertools
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

KERNEL = 'step.flow_beneath.weight_kernel'
CLUSTER = 'step.flow_beneath.clustering'

C_ = Checks('walk_resolvent', HERE.parent)
a, z, m, D, phi = sp.symbols('a z m D varphi', positive=True)
c, lam = sp.symbols('c lambda', positive=True)

# ---- the resolvent identity, D general ------------------------------------------------------------------------------
m2 = (1 - 2 * D * z) / (z * a**2)
lap_symbol = 2 * D * (1 - phi) / a**2                                  # −Δ_a's symbol in φ
C_.check(KERNEL, 'identity', 'z a²(−Δ_a + m²) = 1 − 2Dzφ, with −Δ_a’s symbol 2D(1 − φ)/a² and m² = (1 − 2Dz)/(z a²), '
         'for every D, z, a and φ',
         sp.simplify(z * a**2 * (lap_symbol + m2) - (1 - 2 * D * z * phi)) == 0)
N = sp.Symbol('N', integer=True, nonnegative=True)
w = sp.Symbol('w')
geo = sp.summation(w**N, (N, 0, sp.oo))                                # Piecewise: 1/(1 − w) where |w| < 1
C_.check(KERNEL, 'geometric', 'the walks summed with z per step, Σ_N (2Dzφ)^N, are 1/(1 − 2Dzφ) where |2Dzφ| < 1',
         isinstance(geo, sp.Piecewise) and sp.simplify(geo.args[0][0] - 1 / (1 - w)) == 0
         and geo.args[0][1] == (sp.Abs(w) < 1))

# −Δ_a's symbol from the lattice Laplacian written out, in D = 1 to 4, and its continuum limit
ok_symbol, ok_limit = True, True
for d in range(1, 5):
    ks = sp.symbols(f'k1:{d + 1}', real=True)
    lattice = sum((2 - 2 * sp.cos(k * a)) for k in ks) / a**2                # from f(x ± a e_i) − 2f(x) on e^{ik·x}
    ph = sum(sp.cos(k * a) for k in ks) / d
    ok_symbol &= sp.simplify(lattice - (2 * d * (1 - ph) / a**2)) == 0
    ok_limit &= sp.simplify(sp.limit(lattice, a, 0) - sum(k**2 for k in ks)) == 0
C_.check(KERNEL, 'symbol', 'the lattice Laplacian, (1/a²)Σ_i (f(x + a e_i) + f(x − a e_i) − 2f(x)), has the symbol '
         '−2D(1 − φ)/a² with φ = (1/D)Σ cos(k_i a), in D = 1 to 4', ok_symbol)
C_.check(KERNEL, 'continuum', 'as a → 0, −Δ_a’s symbol tends to |k|², in D = 1 to 4', ok_limit)

# ---- the bare coefficient that keeps m fixed -----------------------------------------------------------------------
mu0 = sp.log(2 * D + m**2 * a**2) / a
C_.check(KERNEL, 'coefficient', 'z = e^(−μ₀a) gives m² = (1 − 2Dz)/(z a²) exactly at μ₀ = ln(2D + m²a²)/a',
         sp.simplify(m2.subs(z, sp.exp(-mu0 * a)) - m**2) == 0)
series = sp.series(mu0, a, 0, 5).removeO()
expected = sp.log(2 * D) / a + m**2 * a / (2 * D) - m**4 * a**3 / (8 * D**2)
C_.check(KERNEL, 'series', 'μ₀ = ln(2D)/a + m²a/2D − m⁴a³/8D² + O(a⁵): the paths’ entropy ln(2D)/a on top of the mass',
         sp.simplify(sp.expand(series - expected)) == 0)
series4 = sp.series(mu0.subs(D, 4), a, 0, 5).removeO()
C_.check(KERNEL, 'series_four', 'at D = 4, μ₀ = ln 8/a + m²a/8 − m⁴a³/128 + O(a⁵)',
         sp.simplify(series4 - (sp.log(8) / a + m**2 * a / 8 - m**4 * a**3 / 128)) == 0)
Cfix = sp.Symbol('C', positive=True)
C_.check(KERNEL, 'fixed_coefficient', 'a coefficient C held fixed makes 2Dz = 2D e^(−Ca) tend to 2D as a → 0, which '
         'is 8 > 1 at D = 4, where the sum over walks diverges',
         sp.limit(2 * D * sp.exp(-Cfix * a), a, 0) == 2 * D and sp.limit(2 * 4 * sp.exp(-Cfix * a), a, 0) == 8)

# ---- the Newtonian limit -------------------------------------------------------------------------------------------
k, x0 = sp.symbols('k x_0', positive=True)
energy = sp.sqrt(k**2 + m**2)
e_series = sp.series(energy, k, 0, 6).removeO()
C_.check(KERNEL, 'energy', '√(k² + m²) = m + k²/2m − k⁴/8m³ + O(k⁶)',
         sp.simplify(e_series - (m + k**2 / (2 * m) - k**4 / (8 * m**3))) == 0)
# In imaginary time x₀ = cτ the continuum kernel of mode k falls as e^{−x₀√(k² + m²)}: a rest factor times diffusion.
diff_rate = sp.simplify((e_series.coeff(k, 2) * x0) / (x0 / c))            # Dk² per unit τ, with x₀ = cτ
C_.check(KERNEL, 'diffusivity', 'e^(−x₀√(k² + m²)) = e^(−m x₀) e^(−(x₀/2m)k²)(1 + O(k⁴)), and with x₀ = cτ the '
         'diffusivity is c/2m, which is λ/2 exactly at m = c/λ',
         sp.simplify(diff_rate - c / (2 * m)) == 0 and sp.solve(sp.Eq(diff_rate, lam / 2), m) == [c / lam])

# ---- second route: the periodic lattice as matrices -----------------------------------------------------------------


def lattice_adjacency(dim, side):
    """The periodic lattice (ℤ/side)^dim: A[x, y] counts the i and the sign with y = x ± e_i."""
    sites = list(itertools.product(range(side), repeat=dim))
    index = {s: i for i, s in enumerate(sites)}
    A = np.zeros((len(sites), len(sites)))
    for s in sites:
        for i in range(dim):
            for sign in (1, -1):
                t = list(s)
                t[i] = (t[i] + sign) % side
                A[index[s], index[tuple(t)]] += 1
    return A


ok_series, ok_identity, detail = True, True, []
for dim, side, zz, aa in ((2, 5, 0.2, 0.5), (3, 4, 0.12, 0.3), (4, 3, 0.1, 1.0)):
    A = lattice_adjacency(dim, side)
    I = np.eye(len(A))
    lap = (A - 2 * dim * I) / aa**2                                  # the lattice Laplacian as a matrix
    mm2 = (1 - 2 * dim * zz) / (zz * aa**2)
    resolvent = np.linalg.inv(zz * aa**2 * (-lap + mm2 * I))
    partial, power = np.zeros_like(A), I.copy()
    for _ in range(400):
        partial += power
        power = power @ (zz * A)
    ok_series &= np.max(np.abs(partial - resolvent)) < 1e-10
    ok_identity &= np.max(np.abs(zz * aa**2 * (-lap + mm2 * I) - (I - zz * A))) < 1e-12
    ok_identity &= np.allclose(A.sum(axis=1), 2 * dim)
    detail.append(f'D = {dim}, side {side}, 2Dz = {2 * dim * zz:.2f}')
C_.check(KERNEL, 'lattice_matrices', 'on the periodic lattice as matrices, the walks summed with z per step, Σ (zA)^N to '
         '400 terms, equal (z a²(−Δ_a + m²))⁻¹ within 1e−10, and z a²(−Δ_a + m²) = I − zA, each row of A summing to 2D',
         ok_series and ok_identity, route='second', detail='; '.join(detail))

mp.mp.dps = 30
ok_mu = True
for dd, mm in ((4, 1.0), (4, 2.5), (2, 0.7)):
    for aa in (mp.mpf('1e-2'), mp.mpf('1e-3')):
        exact = mp.log(2 * dd + mm**2 * aa**2) / aa
        approx = mp.log(2 * dd) / aa + mm**2 * aa / (2 * dd) - mm**4 * aa**3 / (8 * dd**2)
        ok_mu &= abs(exact - approx) < 2 * mm**6 * aa**5 / (24 * dd**3) + mp.mpf('1e-25')
        zz = mp.e**(-exact * aa)
        ok_mu &= abs((1 - 2 * dd * zz) / (zz * aa**2) - mm**2) < mp.mpf('1e-20')
C_.check(KERNEL, 'coefficient_numeric', 'μ₀ = ln(2D + m²a²)/a evaluated at a = 10⁻² and 10⁻³ differs from its three '
         'terms by less than the next, m⁶a⁵/24D³, and its z gives back m² within 10⁻²⁰', ok_mu, route='second')
ok_e = True
for mm in (1.0, 3.0):
    for kk in (mp.mpf('1e-2'), mp.mpf('1e-3')):
        exact = mp.sqrt(kk**2 + mm**2)
        ok_e &= abs(exact - (mm + kk**2 / (2 * mm) - kk**4 / (8 * mm**3))) < kk**6 / mm**5
C_.check(KERNEL, 'energy_numeric', '√(k² + m²) evaluated at k = 10⁻² and 10⁻³ differs from m + k²/2m − k⁴/8m³ by '
         'less than k⁶/m⁵', ok_e, route='second')

# ---- clustering ----------------------------------------------------------------------------------------------------
r = sp.Symbol('r', positive=True)
G4 = sp.besselk(1, m * r) / r
G3 = sp.exp(-m * r) / r
radial4 = -(sp.diff(r**3 * sp.diff(G4, r), r) / r**3) + m**2 * G4
radial3 = -(sp.diff(r**2 * sp.diff(G3, r), r) / r**2) + m**2 * G3
C_.check(CLUSTER, 'four', 'K₁(mr)/r solves (−∇² + m²)G = 0 off the origin in four dimensions, radially',
         sp.simplify(radial4) == 0)
C_.check(CLUSTER, 'three', 'e^(−mr)/r solves (−∇² + m²)G = 0 off the origin in three dimensions, radially',
         sp.simplify(radial3) == 0)
asym = sp.limit(sp.besselk(1, m * r) * sp.exp(m * r) * sp.sqrt(r), r, sp.oo)
C_.check(CLUSTER, 'asymptote', 'K₁(mr) e^(mr) √r → √(π/2m) as r → ∞, so the four-dimensional kernel falls as '
         'e^(−mr)/r^(3/2), correlation length 1/m, which is λ/c at m = c/λ',
         sp.simplify(asym - sp.sqrt(sp.pi / (2 * m))) == 0)

# second route: the kernels as Fourier integrals of 1/(|k|² + m²)
mp.mp.dps = 20
ok3, ok4 = True, True
for mm in (1.0, 2.0):
    for rr in (0.5, 1.5, 3.0):
        three = mp.quadosc(lambda q: q * mp.sin(q * rr) / (q**2 + mm**2), [0, mp.inf], omega=rr) / (2 * mp.pi**2 * rr)
        ok3 &= abs(three / (mp.e**(-mm * rr) / (4 * mp.pi * rr)) - 1) < 1e-8
        # ∫ k² J₁(kr)/(k² + m²) dk = 1/r − m² ∫ J₁(kr)/(k² + m²) dk, the second absolutely convergent
        tail = mp.quadosc(lambda q: mp.besselj(1, q * rr) / (q**2 + mm**2), [0, mp.inf], omega=rr)
        four = (1 / rr - mm**2 * tail) / (4 * mp.pi**2 * rr)
        ok4 &= abs(four / (mm * mp.besselk(1, mm * rr) / (4 * mp.pi**2 * rr)) - 1) < 1e-8
C_.check(CLUSTER, 'fourier_three', 'in three dimensions (1/2π²r)∫₀^∞ k sin(kr)/(k² + m²) dk = e^(−mr)/4πr by quadrature, '
         'm = 1 and 2, r = 0.5, 1.5 and 3, within 10⁻⁸', ok3, route='second')
C_.check(CLUSTER, 'fourier_four', 'in four dimensions (1/4π²r)∫₀^∞ k² J₁(kr)/(k² + m²) dk = m K₁(mr)/4π²r by quadrature, '
         'the same m and r, within 10⁻⁸', ok4, route='second')

# ---- displays -----------------------------------------------------------------------------------------------------
# the resolvent with m² as the identity check gives it; the bare coefficient with its first three terms from the series
C_.display('display.flow_beneath.resolvent', KERNEL,
           r'\frac{1}{1 - 2Dz\,\varphi} = \big[z a^{2}\,(-\Delta_a + m^{2})\big]^{-1}, \qquad m^{2} = \frac{'
           + sp.latex(sp.numer(sp.together(m2)), order='rev-lex') + '}{' + sp.latex(sp.denom(sp.together(m2))) + '}',
           lhs=r'\sum_{N} z^{N} W_{N}')
t1, t2, t3 = (series.coeff(a, -1) / a, series.coeff(a, 1) * a, series.coeff(a, 3) * a**3)
assert sp.simplify(t1 + t2 + t3 - series) == 0 and sp.simplify(t3 + m**4 * a**3 / (8 * D**2)) == 0
C_.display('display.flow_beneath.bare_coefficient', KERNEL,
           sp.latex(mu0, ln_notation=True) + ' = ' + sp.latex(t1, ln_notation=True) + ' + ' + sp.latex(t2) + ' - '
           + sp.latex(-t3) + r' + O(a^{5})', lhs=r'\mu_0')

sys.exit(C_.finish())
