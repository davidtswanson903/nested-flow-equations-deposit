#!/usr/bin/env python3
"""Two checks behind two open items: the square that gives Pauli's coupling (open.two_components) and the θ-term's
oddness under time reversal (open.nonabelian_twist).

Its two steps, each check filed under it:
  step.two_components.square    for π = p − qA with p = −iħ∇ acting on two components, (σ·π)² = π² − qħ σ·B with
                                B = ∇ × A: the first-order form's square carries the magnetic coupling with g = 2
                                (Lévy-Leblond 1967, cited). Second route: both sides at a point, for an explicit A and
                                spinor, by numerical differentiation
  step.nonabelian_twist.theta   under time reversal, A₀(t, x) → A₀(−t, x) and A(t, x) → −A(−t, x), so E → E and B → −B:
                                E·B, the θ-term's density, is odd, and a class even under time reversal excludes it; for
                                one connection it is a total derivative, ε^{μνρσ}F_μνF_ρσ = 4∂_μ(ε^{μνρσ}A_ν∂_ρA_σ).
                                Second route: E·B at points for an explicit connection and its reversal

Writes workings/out/pauli_theta.json; exits 1 on any failure.
"""
import itertools
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

SQUARE = 'step.two_components.square'
THETA = 'step.nonabelian_twist.theta'
C_ = Checks('pauli_theta', HERE.parent)
t = sp.Symbol('t', real=True)
X = sp.symbols('x y z', real=True)
q, hbar = sp.symbols('q hbar', positive=True)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]

A = [sp.Function(f'A{i + 1}', real=True)(*X) for i in range(3)]
u = sp.Matrix([sp.Function('u1')(*X), sp.Function('u2')(*X)])


def pi_op(i, F):
    return -sp.I * hbar * F.diff(X[i]) - q * A[i] * F


def sigma_pi(F):
    return sum((sig[i] * pi_op(i, F) for i in range(3)), sp.zeros(2, 1))


lhs = sigma_pi(sigma_pi(u))
pi2 = sum((pi_op(i, pi_op(i, u)) for i in range(3)), sp.zeros(2, 1))
B = [sp.diff(A[2], X[1]) - sp.diff(A[1], X[2]), sp.diff(A[0], X[2]) - sp.diff(A[2], X[0]),
     sp.diff(A[1], X[0]) - sp.diff(A[0], X[1])]
rhs = pi2 - q * hbar * sum((sig[i] * B[i] * u for i in range(3)), sp.zeros(2, 1))
C_.check(SQUARE, 'identity', '(σ·π)² = π² − qħ σ·B for π = p − qA, p = −iħ∇, B = ∇ × A, on every two-component u: the '
         'first-order form squares to Pauli’s operator with the magnetic coupling of g = 2',
         sp.simplify(sp.expand(lhs - rhs)) == sp.zeros(2, 1))
# second route: an explicit A and u at a point, by numerical differentiation
mp.mp.dps = 30
qv, hv = mp.mpf('0.8'), mp.mpf('1.1')
Af = [lambda x, y, z: y * z + mp.sin(x), lambda x, y, z: x**2 - z, lambda x, y, z: mp.cos(y) * x]
uf = [lambda x, y, z: mp.e**(-(x**2 + y**2)) * (1 + 1j * z), lambda x, y, z: (x + 2j * y) * mp.cos(z)]
sx = [[0, 1], [1, 0]]
sy = [[0, -1j], [1j, 0]]
sz = [[1, 0], [0, -1]]
S = [sx, sy, sz]


def apply_pi(i, F):
    def out(x, y, z):
        p = [x, y, z]
        return [-1j * hv * mp.diff(lambda s: F(*(p[:i] + [s] + p[i + 1:]))[a], p[i]) - qv * Af[i](x, y, z) * F(x, y, z)[a]
                for a in range(2)]
    return out


def apply_sigma_pi(F):
    parts = [apply_pi(i, F) for i in range(3)]

    def out(x, y, z):
        vals = [pp(x, y, z) for pp in parts]
        return [sum(S[i][a][b] * vals[i][b] for i in range(3) for b in range(2)) for a in range(2)]
    return out


U = lambda x, y, z: [uf[0](x, y, z), uf[1](x, y, z)]                                  # noqa: E731
pt = (mp.mpf('0.3'), mp.mpf('-0.4'), mp.mpf('0.7'))
left = apply_sigma_pi(apply_sigma_pi(U))(*pt)
pi2n = [0, 0]
for i in range(3):
    v = apply_pi(i, apply_pi(i, U))(*pt)
    pi2n = [pi2n[a] + v[a] for a in range(2)]


def curl(i, x, y, z):
    j, k = (i + 1) % 3, (i + 2) % 3
    p = [x, y, z]
    return (mp.diff(lambda s: Af[k](*(p[:j] + [s] + p[j + 1:])), p[j])
            - mp.diff(lambda s: Af[j](*(p[:k] + [s] + p[k + 1:])), p[k]))


Bn = [curl(i, *pt) for i in range(3)]
u0 = U(*pt)
right = [pi2n[a] - qv * hv * sum(S[i][a][b] * Bn[i] * u0[b] for i in range(3) for b in range(2)) for a in range(2)]
diff = max(abs(left[a] - right[a]) for a in range(2))
C_.check(SQUARE, 'numeric', 'for A = (yz + sin x, x² − z, x cos y), u = (e^(−x²−y²)(1 + iz), (x + 2iy)cos z), q = 0.8, '
         'ħ = 1.1, at (0.3, −0.4, 0.7): both sides by numerical differentiation agree within 10⁻¹⁵',
         diff < 1e-15, route='second', detail=f'largest difference {mp.nstr(diff, 3)}')

# ---- the θ-term ---------------------------------------------------------------------------------------------------
A0 = sp.Function('A0', real=True)(t, *X)
Av = [sp.Function(f'a{i + 1}', real=True)(t, *X) for i in range(3)]


def fields(a0, av):
    E = [-sp.diff(a0, X[i]) - sp.diff(av[i], t) for i in range(3)]
    Bf = [sp.diff(av[2], X[1]) - sp.diff(av[1], X[2]), sp.diff(av[0], X[2]) - sp.diff(av[2], X[0]),
          sp.diff(av[1], X[0]) - sp.diff(av[0], X[1])]
    return E, Bf


E, Bf = fields(A0, Av)
tau = sp.Symbol('tau', real=True)
A0r = A0.subs(t, -t)
Avr = [-a.subs(t, -t) for a in Av]
Er, Br = fields(A0r, Avr)
ok_E = all(sp.simplify(Er[i] - E[i].subs(t, -t)) == 0 for i in range(3))
ok_B = all(sp.simplify(Br[i] + Bf[i].subs(t, -t)) == 0 for i in range(3))
EB = sum(E[i] * Bf[i] for i in range(3))
EBr = sum(Er[i] * Br[i] for i in range(3))
C_.check(THETA, 'odd', 'under A₀(t, x) → A₀(−t, x), A(t, x) → −A(−t, x), E(t, x) → E(−t, x) and B(t, x) → −B(−t, x), so '
         'E·B → −E·B: the θ-term’s density is odd under time reversal',
         ok_E and ok_B and sp.simplify(EBr + EB.subs(t, -t)) == 0)
coords = (t, *X)
Amu = [A0, *[-a for a in Av]]                                     # A_μ with signature (+, −, −, −)
Fm = [[sp.diff(Amu[n], coords[m_]) - sp.diff(Amu[m_], coords[n]) for n in range(4)] for m_ in range(4)]
eps = {p: sp.LeviCivita(*p) for p in itertools.permutations(range(4))}
FF = sum(e * Fm[p[0]][p[1]] * Fm[p[2]][p[3]] for p, e in eps.items())
K = [sum(e * Amu[p[1]] * sp.diff(Amu[p[3]], coords[p[2]]) for p, e in eps.items() if p[0] == mu_) for mu_ in range(4)]
divK = sum(sp.diff(K[mu_], coords[mu_]) for mu_ in range(4))
C_.check(THETA, 'total_derivative', 'for one connection ε^{μνρσ}F_μνF_ρσ = −8E·B (ε^{0123} = 1, signature (+, −, −, −)) '
         '= 4∂_μ(ε^{μνρσ}A_ν∂_ρA_σ): a total derivative, entering no equation of the connection',
         sp.simplify(sp.expand(FF - 4 * divK)) == 0 and sp.simplify(sp.expand(FF + 8 * EB)) == 0)
# second route: explicit connection, E·B at points before and after reversal
a0e = t * X[0] + X[1]**2
ave = [t**2 * X[2] + X[1], sp.sin(t) * X[0] + X[2] * X[0], t * X[1] * X[2]]
Ee, Be = fields(a0e, ave)
Eer, Ber = fields(a0e.subs(t, -t), [-a.subs(t, -t) for a in ave])
ok = True
for pv in ((0.3, 1.0, -0.5, 0.8), (-1.2, 0.4, 0.9, -0.3)):
    at = dict(zip(coords, pv))
    atr = dict(zip(coords, (-pv[0], *pv[1:])))
    v1 = float(sum(Eer[i] * Ber[i] for i in range(3)).subs(at))
    v2 = float(sum(Ee[i] * Be[i] for i in range(3)).subs(atr))
    ok &= abs(v1 + v2) < 1e-12 and abs(v2) > 1e-3
C_.check(THETA, 'numeric', 'for A₀ = tx + y², A = (t²z + y, x sin t + zx, tyz), E·B of the reversed connection at '
         '(t, x) is minus E·B at (−t, x), at two points, within 10⁻¹²', ok, route='second')

sys.exit(C_.finish())
