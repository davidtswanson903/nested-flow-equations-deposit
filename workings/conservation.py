#!/usr/bin/env python3
"""Conservation (proposition.conservation): the content's conservation, its Newtonian limit, and riding derived
from it.

The content is the flow, T^{μν} = ρu^μu^ν + τ^{μν} with ρ = mn and τ spatial (definition.content). Einstein's member,
G^{μν} = κT^{μν}, conserves it, because Einstein's tensor is divergence-free for every metric. In the held form with c
restored, ds² = −c²e^{−2U}dt² + e^{2U}g̃_ij dx^i dx^j with U = −V/c², the conservation at leading order in 1/c is
the flow's equation (definition.flow) with the force −ρ∇V, and a free history accelerates as −∇V whatever its mass:
riding.

Its steps, each check filed under one:
  step.conservation.bianchi    ∇_μG^{μν} = 0 at the origin of metrics whose 3-jets there are random and rational,
                               computed exactly; second route the held form with U(t, x) and g̃ flat, where it vanishes
                               identically
  step.conservation.newtonian  on the held form's slices E, J and S lead with ρc², ρc v and ρvv + τ; the time component
                               of ∇_μT^{μν} leads with continuity, and the space components with Euler, carrying τ and
                               −ρ∇V; second route the divergence written ∂T + ΓT + ΓT with g̃ = δ + h/c², h any
                               symmetric matrix of functions, which drops out at that order
  step.conservation.riding     a free history's acceleration leads with −∇V, and no mass enters it; second route Euler's
                               equation with τ = 0, which with continuity moves each element of the flow as Dv/Dt = −∇V

Writes paper/displays/display.conservation.*.tex and workings/out/conservation.json; exits 1 on any failure.
"""
import itertools
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sympy as sp  # noqa: E402

from adm import Checks, truncate, vanishes  # noqa: E402

BIANCHI = 'step.conservation.bianchi'
NEWTON = 'step.conservation.newtonian'
RIDING = 'step.conservation.riding'

C = Checks('conservation', HERE.parent)
N4 = range(4)


# ---- four-dimensional geometry ------------------------------------------------------------------------------------
def christoffel4(g, gi, X, cut=lambda e: e):
    """Γ^a_bc = ½ g^ad (∂_b g_dc + ∂_c g_db − ∂_d g_bc), as nested lists Gam[a][b][c]."""
    dg = [[[sp.diff(g[i, j], x) for x in X] for j in N4] for i in N4]               # dg[i][j][l] = ∂_l g_ij
    return [[[cut(sp.Add(*[gi[a, d] * (dg[d][c][b] + dg[d][b][c] - dg[b][c][d]) for d in N4]) / 2)
              for c in N4] for b in N4] for a in N4]


def ricci4(Gd, Gp, X, cut=lambda e: e):
    """R_bd = ∂_a Γ^a_db − ∂_d Γ^a_ab + Γ^a_ae Γ^e_db − Γ^a_de Γ^e_ab, the contraction R^a_bad of
    R^a_bcd = ∂_c Γ^a_db − ∂_d Γ^a_cb + Γ^a_ce Γ^e_db − Γ^a_de Γ^e_cb. Gd is differentiated, Gp multiplied."""
    return sp.Matrix(4, 4, lambda b, d: cut(sp.Add(*[
        sp.diff(Gd[a][d][b], X[a]) - sp.diff(Gd[a][a][b], X[d])
        + sp.Add(*[Gp[a][a][e] * Gp[e][d][b] - Gp[a][d][e] * Gp[e][a][b] for e in N4]) for a in N4])))


def einstein_upper(g, gi, Ric, cut=lambda e: e):
    """G^μν = g^μa g^νb (R_ab − ½ g_ab R)."""
    R = cut(sp.Add(*[gi[b, d] * Ric[b, d] for b in N4 for d in N4]))
    Glow = (Ric - g * R / 2).applyfunc(cut)
    return (gi * Glow * gi).applyfunc(cut)


def divergence(T, Gam, X):
    """∇_μ T^μν = ∂_μ T^μν + Γ^μ_μλ T^λν + Γ^ν_μλ T^μλ, for symmetric T."""
    return [sp.Add(*[sp.diff(T[m, n], X[m]) for m in N4])
            + sp.Add(*[Gam[m][m][l] * T[l, n] for m in N4 for l in N4])
            + sp.Add(*[Gam[n][m][l] * T[m, l] for m in N4 for l in N4]) for n in N4]


# ---- step.conservation.bianchi: random rational 3-jets, exact at the origin ----------------------------------------
X4 = sp.symbols('x0:4', real=True)
ETA = sp.diag(-1, 1, 1, 1)
MONOS = [m for deg in (1, 2, 3) for m in itertools.combinations_with_replacement(range(4), deg)]
ORIGIN = {x: 0 for x in X4}


def random_jet(seed):
    """η plus a symmetric polynomial of degrees 1 to 3 with random rational coefficients: any metric's 3-jet."""
    rng = random.Random(seed)
    h = sp.zeros(4, 4)
    for i in N4:
        for j in range(i, 4):
            h[i, j] = h[j, i] = sp.Add(*[sp.Rational(rng.randint(-3, 3), rng.randint(1, 4)) * sp.Mul(*[X4[k] for k in m])
                                         for m in MONOS if rng.random() < 0.5])
    return h


def cut_to(d):
    return lambda e: truncate(e, X4, d)


def bianchi_at_origin(h):
    g = ETA + h
    A = ETA * h                                                                  # g = η(1 + ηh), so g⁻¹ = (1 + ηh)⁻¹η
    A2 = (A * A).applyfunc(cut_to(3))
    A3 = (A2 * A).applyfunc(cut_to(3))
    gi = ((sp.eye(4) - A + A2 - A3) * ETA).applyfunc(cut_to(3))
    exact = vanishes((g * gi - sp.eye(4)).applyfunc(cut_to(3)))
    G2 = christoffel4(g, gi.applyfunc(cut_to(2)), X4, cut_to(2))               # differentiated once more: degree 2
    G1 = [[[truncate(e, X4, 1) for e in row] for row in mat] for mat in G2]      # multiplied: degree 1
    Ric = ricci4(G2, G1, X4, cut_to(1))
    Gup = einstein_upper(g, gi.applyfunc(cut_to(1)), Ric, cut_to(1))
    div = [e.subs(ORIGIN) for e in divergence(Gup, G1, X4)]
    nonflat = any(e.subs(ORIGIN) != 0 for e in Gup)
    return exact, nonflat, div


SEEDS = (1, 2, 3)
results = [bianchi_at_origin(random_jet(s)) for s in SEEDS]
C.check(BIANCHI, 'jets', '∇_μG^μν vanishes exactly at the origin of every sampled metric, whose 3-jet there is random '
        'and rational and whose Einstein tensor there is nonzero',
        all(ex and nf and all(e == 0 for e in dv) for ex, nf, dv in results),
        detail=f'seeds {list(SEEDS)}; inverse exact through degree 3: {[r[0] for r in results]}; '
               f'G^μν(0) ≠ 0: {[r[1] for r in results]}')

t, x, y, z = sp.symbols('t x y z', real=True)
XH = (t, x, y, z)
Uh = sp.Function('U')(*XH)
gh = sp.diag(-sp.exp(-2 * Uh), sp.exp(2 * Uh), sp.exp(2 * Uh), sp.exp(2 * Uh))
ghi = sp.diag(*[1 / gh[i, i] for i in N4])
Gamh = christoffel4(gh, ghi, XH, sp.expand)
Ric_h = ricci4(Gamh, Gamh, XH, sp.expand)
Gup_h = einstein_upper(gh, ghi, Ric_h, sp.expand)
C.check(BIANCHI, 'held_form', 'on the held form with U(t, x) and g̃ flat, ∇_μG^μν vanishes identically, and G^μν does not',
        vanishes(divergence(Gup_h, Gamh, XH), 'rational') and sp.cancel(sp.together(Gup_h[0, 0])) != 0,
        route='second')

# ---- the held form with c restored, the content, and the conservation at leading order ----------------------------
w = sp.symbols('w', positive=True)                                               # w = 1/c
V = sp.Function('V')(x, y, z)                                                    # the depth, U = −V/c²
rho = sp.Function('rho')(*XH)
vf = [sp.Function(f'v{i}')(*XH) for i in (1, 2, 3)]
tau = [[sp.Function(f'tau{min(i, j)}{max(i, j)}')(*XH) for j in (1, 2, 3)] for i in (1, 2, 3)]
hs = [[sp.Function(f'h{min(i, j)}{max(i, j)}')(x, y, z) for j in (1, 2, 3)] for i in (1, 2, 3)]


def held(h=None):
    """g and g⁻¹ of ds² = −c²e^{−2U}dt² + e^{2U}g̃_ij dx^i dx^j, U = −V/c²; g̃ = δ, or δ + h/c² with g̃⁻¹ through 1/c⁴."""
    U = -V * w**2
    H = sp.zeros(3, 3) if h is None else sp.Matrix(h)
    gt, gti = sp.eye(3) + w**2 * H, sp.eye(3) - w**2 * H + w**4 * H * H
    g, gi = sp.zeros(4, 4), sp.zeros(4, 4)
    g[0, 0], gi[0, 0] = -sp.exp(-2 * U) / w**2, -w**2 * sp.exp(2 * U)
    for i in range(3):
        for j in range(3):
            g[i + 1, j + 1], gi[i + 1, j + 1] = sp.exp(2 * U) * gt[i, j], sp.exp(-2 * U) * gti[i, j]
    return g, gi


def content(g):
    """T^μν = ρu^μu^ν + τ^μν, with u^i = u^0 v^i and g_μν u^μu^ν = −c², τ spatial."""
    u0 = 1 / sp.sqrt(-(g[0, 0] + sp.Add(*[g[i + 1, j + 1] * vf[i] * vf[j] for i in range(3) for j in range(3)])) * w**2)
    u = [u0] + [u0 * vi for vi in vf]
    return sp.Matrix(4, 4, lambda m, n: rho * u[m] * u[n] + (tau[m - 1][n - 1] if m and n else 0))


def leading(e, p=0):
    """The coefficient of w^p in e, and whether every lower power of w is absent."""
    s = sp.expand(sp.series(sp.expand(e * w**(-p)), w, 0, 1).removeO())
    return s.coeff(w, 0), all(s.coeff(w, q) == 0 for q in range(-6, 0))


def continuity_form(dt_rho, div_flow):
    return dt_rho + div_flow                                                         # = 0


def euler_form(dt_momentum, div_flux, density, grad_V):
    return dt_momentum + div_flux, -density * grad_V                                 # lhs = rhs


def riding_form(grad_V):
    return -grad_V                                                                   # the acceleration


def euler_residual(i):
    lhs, rhs = euler_form(sp.diff(rho * vf[i], t),
                          sp.Add(*[sp.diff(rho * vf[i] * vf[j] + tau[i][j], XH[j + 1]) for j in range(3)]),
                          rho, sp.diff(V, XH[i + 1]))
    return lhs - rhs


cont = continuity_form(sp.diff(rho, t), sp.Add(*[sp.diff(rho * vf[j], XH[j + 1]) for j in range(3)]))
euler = [euler_residual(i) for i in range(3)]

g, gi = held()
T = content(g)
# energy, current and stress on the slices t = const: n^0 = 1/√(−g_00), E = T_μν n^μ n^ν, J_i = −T_0i n^0, S_ij = T_ij
n0 = 1 / sp.sqrt(-g[0, 0])
Tlow = g * T * g
E_lead, E_ok = leading(Tlow[0, 0] * n0**2, -2)
J_lead = [leading(-Tlow[0, i + 1] * n0, -1) for i in range(3)]
S_lead = [[leading(Tlow[i + 1, j + 1], 0) for j in range(3)] for i in range(3)]
C.check(NEWTON, 'projections', 'on the slices E, J_i and S_ij lead with ρc², ρc v_i and ρv_iv_j + τ_ij',
        E_ok and sp.simplify(E_lead - rho) == 0
        and all(ok and sp.simplify(e - rho * vf[i]) == 0 for i, (e, ok) in enumerate(J_lead))
        and all(ok and sp.simplify(e - rho * vf[i] * vf[j] - tau[i][j]) == 0
                for i in range(3) for j, (e, ok) in enumerate(S_lead[i])))

sqrt_g = sp.exp(2 * (-V * w**2)) / w                                             # √(−det g) with g̃ flat
Gam = christoffel4(g, gi, XH)
div1 = [sp.Add(*[sp.diff(sqrt_g * T[m, n], XH[m]) for m in N4]) / sqrt_g
        + sp.Add(*[Gam[n][m][l] * T[m, l] for m in N4 for l in N4]) for n in N4]
lead1 = [leading(e) for e in div1]
C.check(NEWTON, 'continuity', 'the time component of ∇_μT^μν, written (1/√−g)∂_μ(√−g T^μν) + Γ^ν_μλT^μλ, leads with '
        'continuity', lead1[0][1] and sp.simplify(lead1[0][0] - cont) == 0)
C.check(NEWTON, 'euler', 'its space components lead with Euler: the unresolved stress τ enters through ∂_jτ_ij and the '
        'depth through −ρ∂_iV', all(ok and sp.simplify(e - euler[i]) == 0 for i, (e, ok) in enumerate(lead1[1:])))

g2, gi2 = held(hs)
T2 = content(g2)
lead2 = [leading(e) for e in divergence(T2, christoffel4(g2, gi2, XH), XH)]
C.check(NEWTON, 'christoffel_form', 'written ∂_μT^μν + Γ^μ_μλT^λν + Γ^ν_μλT^μλ, with g̃ = δ + h/c² for any symmetric h, '
        'the divergence leads with the same continuity and Euler, h dropping out',
        lead2[0][1] and sp.simplify(lead2[0][0] - cont) == 0
        and all(ok and sp.simplify(e - euler[i]) == 0 for i, (e, ok) in enumerate(lead2[1:])), route='second')

# ---- step.conservation.riding ---------------------------------------------------------------------------------------
vs = sp.symbols('u1:4', real=True)                                               # a free history's velocity dx^i/dt
xd = [sp.Integer(1)] + list(vs)                                                  # dx^μ/dt, x^0 = t
acc = [sp.Add(*[-Gam[i + 1][m][n] * xd[m] * xd[n] + Gam[0][m][n] * xd[m] * xd[n] * xd[i + 1] for m in N4 for n in N4])
       for i in range(3)]                                                         # d²x^i/dt² from u^μ∇_μu^ν = 0
acc_lead = [leading(a) for a in acc]
C.check(RIDING, 'geodesic', 'a free history, u^μ∇_μu^ν = 0, accelerates as d²x^i/dt² = −∂_iV at leading order, and no '
        'mass enters', all(ok and sp.simplify(a - riding_form(sp.diff(V, XH[i + 1]))) == 0
                           for i, (a, ok) in enumerate(acc_lead)))

dust = [e.subs({tau[i][j]: 0 for i in range(3) for j in range(3)}).doit() for e in euler]
material = [rho * (sp.diff(vf[i], t) + sp.Add(*[vf[j] * sp.diff(vf[i], XH[j + 1]) for j in range(3)])
                   - riding_form(sp.diff(V, XH[i + 1]))) for i in range(3)]
C.check(RIDING, 'flow', 'Euler with τ = 0, less v_i times continuity, is ρ(Dv_i/Dt + ∂_iV): each element of the flow moves '
        'as Dv_i/Dt = −∂_iV', all(sp.expand(dust[i] - vf[i] * cont - material[i]) == 0 for i in range(3)),
        route='second')

# ---- displays ----------------------------------------------------------------------------------------------------------
P = {k: sp.Symbol(k) for k in ('dtrho', 'divj', 'dtp', 'divS', 'rho', 'dV')}
TEX = {P['dtrho']: r'\partial_t\rho', P['divj']: r'\partial_j(\rho v_j)', P['dtp']: r'\partial_t(\rho v_i)',
       P['divS']: r'\partial_j(\rho v_iv_j + \tau_{ij})', P['rho']: r'\rho', P['dV']: r'\partial_iV'}


def tex(e):
    return sp.latex(e, symbol_names=TEX, order='none')


with sp.evaluate(False):
    lhs_e, rhs_e = euler_form(P['dtp'], P['divS'], P['rho'], P['dV'])
    C.display('display.conservation.continuity', NEWTON, '0', lhs=tex(continuity_form(P['dtrho'], P['divj'])))
    C.display('display.conservation.euler', NEWTON, tex(rhs_e), lhs=tex(lhs_e))
    C.display('display.conservation.riding', RIDING, tex(riding_form(P['dV'])), lhs=r'\frac{d^{2}x_i}{dt^{2}}')

sys.exit(C.finish())
