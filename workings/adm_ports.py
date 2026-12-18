#!/usr/bin/env python3
"""Einstein's member of the class is Einstein's equations in 3+1 form, and the river model is its flat-sliced case.

The class (definition.strain_class) has the scalar constraint H = κE, H = ½(R + αK² + βK:K) + (1 − ξ)a·a + c6 D²N/N,
and the balance (∂_t − ℒ_b)K_ij = −D_iD_jN + N(R_ij + c1 K K_ij + c2 K_ik K^k_j + c3 γ_ij K² + c4 γ_ij K:K
+ 2(1 − ξ)a_i a_j + c5 γ_ij D²N/N) + κN(½(S − E)γ_ij − S_ij), with a_i = ∂_i ln N and
K_ij = (1/2N)(−∂_t γ_ij + D_i b_j + D_j b_i). Gourgoulhon's 3+1 notes (cited.adm_equations) state Einstein's
equations, in units with G = c = 1, as the evolution equation (∂_t − ℒ_β)K_ij = −D_iD_jN + N{R_ij + K K_ij
− 2K_ik K^k_j + 4π[(S − E)γ_ij − 2S_ij]} and the scalar (Hamiltonian) constraint R + K² − K_ij K^ij = 16πE, with
K_ij = −(1/2N)(∂_t γ_ij − ℒ_β γ_ij) and β the shift. The river model (Hamilton and Lisle, cited.river_model) takes the
shift for the velocity of a flow through flat slices, and its own case is Schwarzschild's field in the
Gullstrand–Painlevé slicing, ds² = −dt² + (dr + β dt)², β = √(2M/r).

Its steps, each check filed under one:
  step.adm_equations.einstein_member  first route: the class's two equations at (α, β, c1, ..., c6) =
                                      (1, −1, 1, −2, 0, 0, 0, 0) and ξ = 1 are Gourgoulhon's term by term, over the
                                      monomials R, K², K:K, a·a, D²N/N, E and R_ij, K K_ij, K_ik K^k_j, γ_ij K²,
                                      γ_ij K:K, a_i a_j, γ_ij D²N/N, γ_ij S, γ_ij E, S_ij, D_iD_jN, with κ = 8π; and
                                      the two strains agree, ℒ_β γ_ij = D_iβ_j + D_jβ_i for every metric and shift.
                                      Second route: Kasner's vacuum, the flat dust-filled cosmology and Schwarzschild's
                                      static field, each a solution by its four-dimensional Einstein tensor computed
                                      apart, meet the selected member, and a member with any one of α, β, c1 to c4 or ξ
                                      moved fails on one of them
  step.river_model.shift              first route: for every lapse, shift and metric the normal n_μ = (−N, 0) is unit
                                      and the time direction is ∂_t = N n + b^i ∂_i, so the slices' points move at
                                      b^i/N against the normal observers, and at unit lapse at the shift; with flat
                                      slices, unit lapse and b^i = √(2M/r) x^i/r the class's selected member holds
                                      (H = 0, the balance and D^j(K_ij − γ_ij K) = 0), the time change
                                      dt = dt_S + √(2M/r)/(1 − 2M/r) dr carries the metric to Schwarzschild's, and the
                                      normal observers fall as from rest at infinity, (dr/dτ)² = 2M/r with a = 0.
                                      Second route: the four-dimensional Ricci tensor of the same metric, computed
                                      apart, vanishes

The 3+1 formulas are those of Gourgoulhon's notes, chapters 3 and 4; the four-dimensional Christoffel symbols and
Ricci tensor are the standard coordinate formulas. Writes workings/out/adm_ports.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import N3, Checks, christoffel, contract, extrinsic_curvature, hessian, raise_index, ricci, vanishes  # noqa: E402

MEMBER = 'step.adm_equations.einstein_member'
RIVER = 'step.river_model.shift'

C = Checks('adm_ports', HERE.parent)

al, be, c1, c2, c3, c4, c5, c6, xi, kappa = sp.symbols('alpha beta c1:7 xi kappa')
CLASS = (al, be, c1, c2, c3, c4, c5, c6, xi)
EINSTEIN = dict(zip(CLASS, (1, -1, 1, -2, 0, 0, 0, 0, 1)))

# ==== first route: term by term =======================================================================================
# The scalar monomials and the tensor monomials, each a symbol standing for the term it names.
R, K2, KK, aa, LN, E = sp.symbols('R K2 KK aa LapN_N E')
Rij, KKij, KKkij, gK2, gKK, aaij, gLN, gS, gE, Sij, DDN = sp.symbols(
    'R_ij KK_ij KKk_ij gK2_ij gKK_ij aa_ij gLapN_ij gS_ij gE_ij S_ij DDN_ij')
N = sp.Symbol('N', positive=True)

class_scalar = sp.Rational(1, 2) * (R + al * K2 + be * KK) + (1 - xi) * aa + c6 * LN - kappa * E
class_balance = (-DDN + N * (Rij + c1 * KKij + c2 * KKkij + c3 * gK2 + c4 * gKK + 2 * (1 - xi) * aaij + c5 * gLN)
                 + kappa * N * (sp.Rational(1, 2) * (gS - gE) - Sij))
gourgoulhon_scalar = R + K2 - KK - 16 * sp.pi * E                 # R + K² − K_ij K^ij = 16πE, G = 1
gourgoulhon_balance = -DDN + N * (Rij + KKij - 2 * KKkij + 4 * sp.pi * ((gS - gE) - 2 * Sij))
at = {**EINSTEIN, kappa: 8 * sp.pi}                                # κ = 8πG/c⁴ at G = c = 1
C.check(MEMBER, 'scalar', 'at the selected coefficients and ξ = 1, with κ = 8π, H − κE is half of Gourgoulhon’s '
        'R + K² − K_ij K^ij − 16πE, monomial by monomial',
        vanishes(sp.expand(class_scalar.subs(at) - gourgoulhon_scalar / 2)))
C.check(MEMBER, 'balance', 'and the balance’s right side is Gourgoulhon’s, monomial by monomial',
        vanishes(sp.expand(class_balance.subs(at) - gourgoulhon_balance)))
monomials = (R, K2, KK, aa, LN, E)
system = [sp.Poly(class_scalar.subs(kappa, 8 * sp.pi) - gourgoulhon_scalar / 2, *monomials).coeff_monomial(m)
          for m in monomials]
tensor_monomials = (Rij, KKij, KKkij, gK2, gKK, aaij, gLN, gS, gE, Sij, DDN)
system += [sp.Poly(sp.expand(class_balance.subs(kappa, 8 * sp.pi) - gourgoulhon_balance), *tensor_monomials)
           .coeff_monomial(m) for m in tensor_monomials]
solved = sp.solve(system, CLASS, dict=True)
C.check(MEMBER, 'only', 'the term-by-term equations have the selected member as their one solution',
        solved == [EINSTEIN], detail=f'{solved}')

# The strain: Gourgoulhon's K_ij = −(1/2N)(∂_t γ_ij − ℒ_β γ_ij) is the class's (1/2N)(−∂_t γ_ij + D_iβ_j + D_jβ_i),
# since ℒ_β γ_ij = β^k ∂_k γ_ij + γ_kj ∂_i β^k + γ_ik ∂_j β^k = D_iβ_j + D_jβ_i for the Levi-Civita D.
X = sp.symbols('x1:4', real=True)
g = sp.Matrix(3, 3, lambda i, j: sp.Function(f'g{min(i, j)}{max(i, j)}')(*X))
bu = [sp.Function(f'b{k}')(*X) for k in N3]
lie_g = sp.Matrix(3, 3, lambda i, j: sp.Add(*[bu[k] * sp.diff(g[i, j], X[k]) + g[k, j] * sp.diff(bu[k], X[i])
                                              + g[i, k] * sp.diff(bu[k], X[j]) for k in N3]))
low = [sp.Add(*[g[k, m] * bu[m] for m in N3]) for k in N3]
first_kind = [[[sp.Rational(1, 2) * (sp.diff(g[j, m], X[i]) + sp.diff(g[i, m], X[j]) - sp.diff(g[i, j], X[m]))
                for m in N3] for j in N3] for i in N3]                  # Γ_mij = Γ^k_ij γ_km, so Γ^k_ij b_k = Γ_mij b^m
sym_D = sp.Matrix(3, 3, lambda i, j: sp.diff(low[j], X[i]) + sp.diff(low[i], X[j])
                  - 2 * sp.Add(*[first_kind[i][j][m] * bu[m] for m in N3]))
C.check(MEMBER, 'strain', 'ℒ_β γ_ij = D_iβ_j + D_jβ_i for a general metric and shift, so Gourgoulhon’s extrinsic '
        'curvature is the class’s strain with b = β', vanishes(lie_g - sym_D))

# ==== second route: three solutions, each checked in four dimensions apart ============================================
t = sp.Symbol('t', positive=True)
M = sp.Symbol('M', positive=True)


def ricci4(metric, coords):
    """The four-dimensional Ricci tensor R_μν = ∂_ρΓ^ρ_μν − ∂_νΓ^ρ_μρ + Γ^ρ_ρσΓ^σ_μν − Γ^ρ_νσΓ^σ_μρ."""
    inv = metric.inv()
    n = len(coords)
    Gam = [[[sp.simplify(sum(inv[r, s] * (sp.diff(metric[s, m], coords[v]) + sp.diff(metric[s, v], coords[m])
                                          - sp.diff(metric[m, v], coords[s])) for s in range(n)) / 2)
             for v in range(n)] for m in range(n)] for r in range(n)]
    return sp.Matrix(n, n, lambda m, v: sp.simplify(
        sum(sp.diff(Gam[r][m][v], coords[r]) - sp.diff(Gam[r][m][r], coords[v]) for r in range(n))
        + sum(Gam[r][r][s] * Gam[s][m][v] - Gam[r][v][s] * Gam[s][m][r] for r in range(n) for s in range(n))))


def einstein4(metric, coords):
    Ric = ricci4(metric, coords)
    scalar = sp.simplify(contract(metric.inv(), Ric)) if len(coords) == 3 else \
        sp.simplify(sum(metric.inv()[m, v] * Ric[m, v] for m in range(4) for v in range(4)))
    return (Ric - scalar * metric / 2).applyfunc(sp.simplify)


def residuals(gamma, N_, b_low, dT_gamma, dT_K, E_, S_, Y, coeffs, kap):
    """The class's H − κE and balance residual for 3+1 data that do not depend on T beyond dT_gamma and dT_K."""
    gi = gamma.inv()
    Gam = christoffel(gamma, gi, Y)
    Kc = extrinsic_curvature(Gam, N_, b_low, Y, dT_gamma)
    Ric = ricci(Gam, Y)
    trK = contract(gi, Kc)
    KupK = Kc * gi * Kc                                                # K_ik γ^kl K_lj
    KK_ = (gi * Kc * gi * Kc).trace()                                  # K^i_j K^j_i
    a = [sp.diff(sp.log(N_), y) for y in Y]
    aup = raise_index(gi, a)
    DDN_ = hessian(N_, Gam, Y)
    lap = contract(gi, DDN_)
    S_tr = contract(gi, S_)
    al_, be_, k1, k2, k3, k4, k5, k6, xi_ = coeffs
    H = (sp.Rational(1, 2) * (contract(gi, Ric) + al_ * trK ** 2 + be_ * KK_) + (1 - xi_) * sp.Add(
        *[a[i] * aup[i] for i in N3]) + k6 * lap / N_ - kap * E_)
    bu_ = raise_index(gi, b_low)
    lieK = sp.Matrix(3, 3, lambda i, j: sp.Add(*[bu_[k] * sp.diff(Kc[i, j], Y[k]) + Kc[k, j] * sp.diff(bu_[k], Y[i])
                                                 + Kc[i, k] * sp.diff(bu_[k], Y[j]) for k in N3]))
    right = (-DDN_ + N_ * (Ric + k1 * trK * Kc + k2 * KupK + k3 * gamma * trK ** 2 + k4 * gamma * KK_
                           + 2 * (1 - xi_) * sp.Matrix(3, 3, lambda i, j: a[i] * a[j]) + k5 * gamma * lap / N_)
             + kap * N_ * (sp.Rational(1, 2) * (S_tr - E_) * gamma - S_))
    return H, right - (dT_K - lieK), (Kc, trK, a)


Y = sp.symbols('y1:4', real=True)
zero3 = sp.zeros(3, 3)

# Kasner's vacuum, ds² = −dt² + Σ t^{2p_i} dy_i², p = (−1/3, 2/3, 2/3): Σp = Σp² = 1.
p = (sp.Rational(-1, 3), sp.Rational(2, 3), sp.Rational(2, 3))
kasner4 = sp.diag(-1, *[t ** (2 * q) for q in p])
gam_k = sp.diag(*[t ** (2 * q) for q in p])
K_k = sp.diag(*[-q * t ** (2 * q - 1) for q in p])                     # (1/2N)(−∂_t γ), N = 1, b = 0
dK_k = K_k.diff(t)
# Dust-filled flat cosmology, a = t^{2/3}, E = ρ = 4/(3κt²), S = 0, comoving.
a_f = t ** sp.Rational(2, 3)
rho = 4 / (3 * kappa * t ** 2)
flrw4 = sp.diag(-1, a_f ** 2, a_f ** 2, a_f ** 2)
gam_f = a_f ** 2 * sp.eye(3)
dK_f = (-a_f * a_f.diff(t) * sp.eye(3)).diff(t)
# Schwarzschild's static field, ds² = −(1 − 2M/r)dt² + dr²/(1 − 2M/r) + r²dΩ², in (r, θ, φ).
r, th, ph = sp.symbols('r theta phi', positive=True)
f = 1 - 2 * M / r
schw4 = sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2)
gam_s = sp.diag(1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2)

u = sp.Matrix([1, 0, 0, 0])
cases = {
    'kasner': (kasner4, (t, *Y), sp.zeros(4, 4), (gam_k, sp.Integer(1), [0, 0, 0], gam_k.diff(t), dK_k, 0, zero3, Y)),
    'dust': (flrw4, (t, *Y), kappa * rho * (u * u.T).applyfunc(lambda e: e),
             (gam_f, sp.Integer(1), [0, 0, 0], gam_f.diff(t), dK_f, rho, zero3, Y)),
    'schwarzschild': (schw4, (t, r, th, ph), sp.zeros(4, 4),
                      (gam_s, sp.sqrt(f), [0, 0, 0], zero3, zero3, 0, zero3, (r, th, ph))),
}
for name, (metric, coords, source, _) in cases.items():
    G4 = einstein4(metric, coords)
    lowered = (metric * source * metric) if name == 'dust' else source       # T_μν = ρ u_μ u_ν, κT for dust
    C.check(MEMBER, f'{name}_solution', f'{name}: its four-dimensional Einstein tensor, computed apart, is κT_μν',
            vanishes(G4 - lowered, 'rational'), route='second')


def meets(coeffs, kap=kappa):
    out = []
    for name, (_, _, _, data) in cases.items():
        gam, N_, b_low, dTg, dTK, E_, S_, Yc = data
        H, Bal, _ = residuals(gam, N_, b_low, dTg, dTK, E_, S_, Yc, coeffs, kap)
        out.append(vanishes([H] + list(Bal), 'rational'))
    return out


selected = tuple(EINSTEIN[s] for s in CLASS)
ok = meets(selected)
C.check(MEMBER, 'meets', 'Kasner’s vacuum, the dust-filled cosmology and Schwarzschild’s static field each meet the '
        'selected member', all(ok), route='second', detail=f'{dict(zip(cases, ok))}')
moved = {}
for index, symbol in enumerate(CLASS):
    if symbol in (c5, c6):
        continue                                                    # D²N/N vanishes in all three: the first route sets them
    trial = list(selected)
    trial[index] += 1
    moved[str(symbol)] = not all(meets(tuple(trial)))
C.check(MEMBER, 'moved', 'a member with any one of α, β, c1 to c4 or ξ moved by one fails on one of them; c5 and c6 '
        'multiply D²N/N, zero in all three, and only the first route sets them', all(moved.values()),
        route='second', detail=f'{moved}')

# ==== the river model =================================================================================================
Nf = sp.Function('N', positive=True)(t, *X)
bf = [sp.Function(f'beta{k}')(t, *X) for k in N3]
gf = sp.Matrix(3, 3, lambda i, j: sp.Function(f'h{min(i, j)}{max(i, j)}')(t, *X))
blow = [sp.Add(*[gf[k, m] * bf[m] for m in N3]) for k in N3]
g4 = sp.zeros(4, 4)                                                 # ds² = −N²dt² + γ_ij(dx^i + b^i dt)(dx^j + b^j dt)
g4[0, 0] = -Nf ** 2 + sp.Add(*[blow[k] * bf[k] for k in N3])
for i in N3:
    g4[0, i + 1] = g4[i + 1, 0] = blow[i]
    for j in N3:
        g4[i + 1, j + 1] = gf[i, j]
normal_low = sp.Matrix([-Nf, 0, 0, 0])
normal_up = sp.Matrix([1 / Nf] + [-bk / Nf for bk in bf])
C.check(RIVER, 'normal', 'for every lapse, shift and metric, n^μ = (1/N, −b^i/N) lowers to n_μ = (−N, 0, 0, 0), which '
        'annihilates every tangent ∂_i of the slice, and n·n = −1', vanishes(g4 * normal_up - normal_low, 'rational')
        and vanishes((normal_low.T * normal_up)[0] + 1, 'rational'))
time_direction = sp.Matrix([1, 0, 0, 0])
C.check(RIVER, 'points', '∂_t = N n + b^i∂_i: the slices’ points, at fixed x, move against the normal observers by b^i '
        'per unit of t, b^i/N per unit of their proper time', vanishes(time_direction - (Nf * normal_up
                                                                                         + sp.Matrix([0] + bf))))

rr = sp.sqrt(sum(x ** 2 for x in X))
shift_up = [sp.sqrt(2 * M / rr) * x / rr for x in X]                # flat slices: b_i = b^i
H, Bal, (Kc, trK, a_) = residuals(sp.eye(3), sp.Integer(1), shift_up, zero3, zero3, 0, zero3, X, selected, kappa)
gi3 = sp.eye(3)
Gam0 = christoffel(sp.eye(3), gi3, X)
momentum = [sp.Add(*[sp.diff(Kc[i, j] - int(i == j) * trK, X[j]) for j in N3]) for i in N3]
C.check(RIVER, 'vacuum', 'with flat slices, unit lapse and b^i = √(2M/r) x^i/r, stationary, the selected member '
        'holds: H = 0, the balance, and D^j(K_ij − γ_ij K) = 0', vanishes([H] + list(Bal) + momentum, 'rational'))
tS = sp.Symbol('t_S')
dt, dr, dts = sp.symbols('dt dr dt_S')
beta_r = sp.sqrt(2 * M / r)
gp_radial = -dt ** 2 + (dr + beta_r * dt) ** 2
schw_radial = -f * dts ** 2 + dr ** 2 / f
C.check(RIVER, 'schwarzschild', 'the time change dt = dt_S + √(2M/r)/(1 − 2M/r) dr carries −dt² + (dr + √(2M/r)dt)² '
        'to −(1 − 2M/r)dt_S² + dr²/(1 − 2M/r), the angular part r²dΩ² unchanged',
        vanishes(gp_radial.subs(dt, dts + beta_r / f * dr) - schw_radial, 'rational'))
dr_dtau = -beta_r                               # n^r = −b^r/N at N = 1, the normal observer's dr/dτ, τ = t
dts_dtau = 1 - beta_r / f * dr_dtau             # dt_S/dτ = dt/dτ − (√(2M/r)/(1 − 2M/r))dr/dτ
C.check(RIVER, 'fall', 'the normal observers have a_i = ∂_i ln N = 0, proper time t, dr/dτ = −√(2M/r), so '
        '(dr/dτ)² = 2M/r and their Schwarzschild energy (1 − 2M/r)dt_S/dτ is 1: a radial fall from rest at infinity',
        all(e == 0 for e in a_) and vanishes(dr_dtau ** 2 - 2 * M / r, 'rational')
        and vanishes(f * dts_dtau - 1, 'rational'), detail='E = 1 is rest at infinity')
gp4 = sp.Matrix([[-1 + 2 * M / r, beta_r, 0, 0], [beta_r, 1, 0, 0], [0, 0, r ** 2, 0],
                 [0, 0, 0, r ** 2 * sp.sin(th) ** 2]])
C.check(RIVER, 'ricci', 'the four-dimensional Ricci tensor of ds² = −dt² + (dr + √(2M/r)dt)² + r²dΩ², computed apart, '
        'vanishes', vanishes(ricci4(gp4, (t, r, th, ph)), 'rational'), route='second')

sys.exit(C.finish())
