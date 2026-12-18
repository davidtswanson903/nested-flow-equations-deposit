#!/usr/bin/env python3
"""The static pair's part 5 (theorem.static_pair) and part 3 of Schrödinger's equation (theorem.schrodinger)
component by component: in one dimension with n(x, τ), and in three with the components along x, y and z written
out, apart from workings/half_sum.py, whose code it does not use.

In one dimension u = (λ/2)n′/n, Q = −(λ²/2)(√n)″/√n and the closure is τ_c = (λ²/4)(n′²/n − n″).

Its checks, each filed as a second route:
  step.static_pair.half_sum    the half sum of the forward and backward mean accelerations of v ± u is
                               v_τ + vv′ + uu′ + (λ/2)u″, and uu′ + (λ/2)u″ = −Q′; in three dimensions, along x, y, z
  step.static_pair.flux        nv² − τ_c = n(v² − u²) + (λ²/4)n″ and the momentum balance, in one dimension; the nine
                               entries of nvv − τ_c against n(vv − uu) + (λ²/4)I∇²n in three
  step.static_pair.isotropic   n(λ/2)u″ = (λ²/4)(n‴ − 3n′n″/n + 2n′³/n²) and nuu′ = (λ²/4)(n′n″/n − n′³/n²): n‴ only in
                               the first, with the isotropic part's coefficient; for n = e^{−x²}, u″ = 0 while
                               (λ²/4)n‴ is not zero
  step.schrodinger.closure     ∂_xτ_xx + ∂_yτ_xy + ∂_zτ_xz = n∂_xQ and its two companions, and the osmotic velocity's
                               curl, written out along x, y and z

Writes workings/out/half_sum_components.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks  # noqa: E402

HALF = 'step.static_pair.half_sum'
FLUX = 'step.static_pair.flux'
ISOTROPIC = 'step.static_pair.isotropic'
CLOSURE = 'step.schrodinger.closure'

C = Checks('half_sum_components', HERE.parent)

lam = sp.Symbol('lambda', positive=True)
x, y, z, tau = sp.symbols('x y z tau', real=True)


def zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


# ==== one dimension ====================================================================================================
n = sp.Function('n', positive=True)(x, tau)
v = sp.Function('v', real=True)(x, tau)
w = sp.Function('u', real=True)(x, tau)
f_plus, f_minus = v + w, v - w
acc_plus = sp.diff(f_plus, tau) + f_plus * sp.diff(f_plus, x) + lam / 2 * sp.diff(f_plus, x, 2)
acc_minus = sp.diff(f_minus, tau) + f_minus * sp.diff(f_minus, x) - lam / 2 * sp.diff(f_minus, x, 2)
osm = lam / 2 * sp.diff(n, x) / n
root = sp.sqrt(n)
Q = -lam ** 2 / 2 * sp.diff(root, x, 2) / root
line_half = zero((acc_plus + acc_minus) / 2 - (sp.diff(v, tau) + v * sp.diff(v, x) + w * sp.diff(w, x)
                                               + lam / 2 * sp.diff(w, x, 2))) \
    and zero(osm * sp.diff(osm, x) + lam / 2 * sp.diff(osm, x, 2) + sp.diff(Q, x))

# ==== three dimensions, along x, y and z ===============================================================================
N = sp.Function('n', positive=True)(x, y, z, tau)
V1, V2, V3 = (sp.Function(f'v_{c}', real=True)(x, y, z, tau) for c in 'xyz')
U1, U2, U3 = (sp.Function(f'u_{c}', real=True)(x, y, z, tau) for c in 'xyz')


def acceleration(a1, a2, a3, comp, sign):
    """∂_τa_comp + a_x∂_x a_comp + a_y∂_y a_comp + a_z∂_z a_comp ± (λ/2)(∂_x² + ∂_y² + ∂_z²)a_comp."""
    return (sp.diff(comp, tau) + a1 * sp.diff(comp, x) + a2 * sp.diff(comp, y) + a3 * sp.diff(comp, z)
            + sign * lam / 2 * (sp.diff(comp, x, 2) + sp.diff(comp, y, 2) + sp.diff(comp, z, 2)))


P1, P2, P3 = V1 + U1, V2 + U2, V3 + U3
M1, M2, M3 = V1 - U1, V2 - U2, V3 - U3
space_half = all(zero((acceleration(P1, P2, P3, p, 1) + acceleration(M1, M2, M3, m, -1)) / 2
                      - (acceleration(V1, V2, V3, a, 0) + U1 * sp.diff(b, x) + U2 * sp.diff(b, y) + U3 * sp.diff(b, z)
                         + lam / 2 * (sp.diff(b, x, 2) + sp.diff(b, y, 2) + sp.diff(b, z, 2))))
                 for p, m, a, b in ((P1, M1, V1, U1), (P2, M2, V2, U2), (P3, M3, V3, U3)))
o1, o2, o3 = (lam / 2 * sp.diff(N, c) / N for c in (x, y, z))
R = sp.sqrt(N)
QQ = -lam ** 2 / 2 * (sp.diff(R, x, 2) + sp.diff(R, y, 2) + sp.diff(R, z, 2)) / R
space_bohm = all(zero(o1 * sp.diff(o, x) + o2 * sp.diff(o, y) + o3 * sp.diff(o, z)
                      + lam / 2 * (sp.diff(o, x, 2) + sp.diff(o, y, 2) + sp.diff(o, z, 2)) + sp.diff(QQ, c))
                 for o, c in ((o1, x), (o2, y), (o3, z)))
C.check(HALF, 'line', 'in one dimension the half sum of the mean accelerations of v ± u is v_τ + vv′ + uu′ + (λ/2)u″, and '
        'for u = (λ/2)n′/n, uu′ + (λ/2)u″ = −Q′', line_half, route='second')
C.check(HALF, 'space', 'in three dimensions, along x, y and z, the same two identities with every component written out',
        space_half and space_bohm, route='second')

# ==== the momentum flux ================================================================================================
S = sp.Function('S', real=True)(x, tau)
Vx = sp.Function('V', real=True)(x)
vel = sp.diff(S, x)
n_line = n
tau_line = lam ** 2 / 4 * (sp.diff(n_line, x) ** 2 / n_line - sp.diff(n_line, x, 2))
u_line = lam / 2 * sp.diff(n_line, x) / n_line
Q_line = -lam ** 2 / 2 * sp.diff(sp.sqrt(n_line), x, 2) / sp.sqrt(n_line)
balance = sp.diff(n_line * vel, tau) + sp.diff(n_line * vel ** 2 - tau_line, x) - n_line * sp.diff(Vx, x)
cont = sp.diff(n_line, tau) + sp.diff(n_line * vel, x)
euler = sp.diff(vel, tau) + vel * sp.diff(vel, x) - sp.diff(Vx + Q_line, x)
line_flux = zero(n_line * vel ** 2 - tau_line - (n_line * (vel ** 2 - u_line ** 2) + lam ** 2 / 4 * sp.diff(n_line, x, 2))) \
    and zero(balance - vel * cont - n_line * euler)

lapN = sp.diff(N, x, 2) + sp.diff(N, y, 2) + sp.diff(N, z, 2)
SS = sp.Function('S', real=True)(x, y, z, tau)
vels = {c: sp.diff(SS, c) for c in (x, y, z)}
oss = {x: o1, y: o2, z: o3}
entries = []
for a in (x, y, z):
    for b in (x, y, z):
        closure_ab = lam ** 2 / 4 * (sp.diff(N, a) * sp.diff(N, b) / N - (lapN if a == b else 0))
        entries.append(N * vels[a] * vels[b] - closure_ab
                       - (N * (vels[a] * vels[b] - oss[a] * oss[b]) + (lam ** 2 / 4 * lapN if a == b else 0)))
C.check(FLUX, 'line', 'in one dimension nv² − τ_c = n(v² − u²) + (λ²/4)n″, and ∂_τ(nv) + (nv² − τ_c)′ − nV′ is v times '
        'continuity plus n times Euler with (V + Q)′', line_flux, route='second')
C.check(FLUX, 'space', 'in three dimensions the nine entries of nvv − τ_c, written out along x, y and z, are those of '
        'n(vv − uu) + (λ²/4)I∇²n', all(zero(e) for e in entries), route='second')

# ==== the isotropic part, in one dimension =============================================================================
n1, n2, n3 = (sp.diff(n, x, k) for k in (1, 2, 3))
second_order = n * lam / 2 * sp.diff(osm, x, 2)
convective = n * osm * sp.diff(osm, x)
third = sp.Symbol('third')
second_with = sp.expand(second_order.subs(n3, third))
conv_with = sp.expand(convective.subs(n3, third))
x_ = sp.Symbol('x', real=True)
bell = sp.exp(-x_ ** 2)
bell_u = sp.simplify(lam / 2 * sp.diff(bell, x_) / bell)
C.check(ISOTROPIC, 'line', 'in one dimension n(λ/2)u″ = (λ²/4)(n‴ − 3n′n″/n + 2n′³/n²) and nuu′ = (λ²/4)(n′n″/n − n′³/n²): '
        'n‴ enters only the first, with the isotropic part’s coefficient λ²/4; their sum is −τ_c′; for n = e^{−x²}, '
        'u = −λx, so u″ = 0, while (λ²/4)n‴ is not zero',
        zero(second_order - lam ** 2 / 4 * (n3 - 3 * n1 * n2 / n + 2 * n1 ** 3 / n ** 2))
        and zero(convective - lam ** 2 / 4 * (n1 * n2 / n - n1 ** 3 / n ** 2))
        and sp.diff(second_with, third) == lam ** 2 / 4 and sp.diff(conv_with, third) == 0
        and zero(second_order + convective + sp.diff(tau_line, x))
        and sp.simplify(bell_u + lam * x_) == 0 and sp.diff(bell_u, x_, 2) == 0 and sp.diff(bell, x_, 3) != 0,
        route='second')

# ==== the closure, along x, y and z ====================================================================================
rows_ok = True
for a in (x, y, z):
    div_a = sum(sp.diff(lam ** 2 / 4 * (sp.diff(N, a) * sp.diff(N, b) / N - (lapN if a == b else 0)), b) for b in (x, y, z))
    rows_ok = rows_ok and zero(div_a - N * sp.diff(QQ, a))
curl_ok = zero(sp.diff(o3, y) - sp.diff(o2, z)) and zero(sp.diff(o1, z) - sp.diff(o3, x)) \
    and zero(sp.diff(o2, x) - sp.diff(o1, y))
C.check(CLOSURE, 'components', 'written out along x, y and z, ∂_xτ_xx + ∂_yτ_xy + ∂_zτ_xz = n∂_xQ and its two companions '
        'hold, and the osmotic velocity’s curl vanishes component by component', rows_ok and curl_ok, route='second')

sys.exit(C.finish())
