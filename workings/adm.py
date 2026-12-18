"""Machinery shared by the workings: three-dimensional spatial geometry and ADM quantities.

Conventions, fixed for the whole paper:
  Christoffel symbols   Gam[k][i][j] = Γ^k_ij = ½ γ^kl (∂_i γ_jl + ∂_j γ_il − ∂_l γ_ij)
  Ricci tensor          R_ij = ∂_k Γ^k_ij − ∂_j Γ^k_ik + Γ^k_kl Γ^l_ij − Γ^k_jl Γ^l_ik
  Extrinsic curvature   K_ij = (1/2N)(−∂_T γ_ij + D_i b_j + D_j b_i)      (K = −∇n)
  Lie derivative        (ℒ_b K)_ij = b^k ∂_k K_ij + K_kj ∂_i b^k + K_ik ∂_j b^k
  Momentum constraint   V_i = D^j K_ij − D_i K       (vacuum)

A function whose name ends in _at returns values at one point `pt`, a substitution dict. It
differentiates first and substitutes second, so its input fields need to be exact only through
the order of the derivatives it takes there: two for a metric or a lapse, one for a connection
or an extrinsic curvature.

Each check is filed under the key of the step it checks, with its route, first or second, and a name
unique within that step. Each worked display is written whole under its own key into paper/displays/,
which the paper sets as it stands, and filed under the step whose checks verify it. The record,
workings/out/<working>.json, holds the checks, the displays with their hashes, and the hashes of the
sources the working ran, by which `make check` finds it current without running the working again.
A check may carry the integers it computed, `values={'rank.name': 6}`, which workings/records.py
writes into paper/numbers.tex as \\val{value.rank.name}, so that the paper prints them from the
record and never types them.
"""
import hashlib
import json
import pathlib
import platform
import re
import sys
import time

DEPOSIT = pathlib.Path(__file__).resolve().parents[1]


def require_python(version=tuple(sys.version_info)):
    """Refuse an interpreter older than the least one pyproject.toml's requires-python names, naming both."""
    text = (DEPOSIT / 'pyproject.toml').read_text(encoding='utf-8')
    found = re.search(r'^requires-python\s*=\s*">=\s*(\d+)\.(\d+)', text, re.M)
    least = (int(found.group(1)), int(found.group(2))) if found else None
    if least and tuple(version[:2]) < least:
        raise SystemExit('the workings need Python %d.%d or later (requires-python in pyproject.toml); this is '
                         'Python %d.%d' % (least + tuple(version[:2])))


require_python()
for _stream in (sys.stdout, sys.stderr):  # the records' symbols print on any console, redirected or not
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

import sympy as sp  # noqa: E402

N3 = range(3)
PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
TRIPLES = [(i, j, k) for i in N3 for j in range(i, 3) for k in range(j, 3)]


# ---- geometry ------------------------------------------------------------------------------
def christoffel(g, gi, X):
    """Γ^k_ij as nested lists Gam[k][i][j]."""
    dg = [[[sp.diff(g[i, j], x) for x in X] for j in N3] for i in N3]   # dg[i][j][l] = ∂_l γ_ij
    return [[[sp.Add(*[gi[k, l] * (dg[j][l][i] + dg[i][l][j] - dg[i][j][l]) for l in N3]) / 2
              for j in N3] for i in N3] for k in N3]


def christoffel_at(g, gi, X, pt):
    dg = [[[sp.diff(g[i, j], x).subs(pt) for x in X] for j in N3] for i in N3]
    gi0 = gi.subs(pt)
    return [[[sp.Add(*[gi0[k, l] * (dg[j][l][i] + dg[i][l][j] - dg[i][j][l]) for l in N3]) / 2
              for j in N3] for i in N3] for k in N3]


def map_gamma(Gam, f):
    return [[[f(Gam[k][i][j]) for j in N3] for i in N3] for k in N3]


def ricci(Gam, X):
    return sp.Matrix(3, 3, lambda i, j:
                     sp.Add(*[sp.diff(Gam[k][i][j], X[k]) - sp.diff(Gam[k][i][k], X[j]) for k in N3])
                     + sp.Add(*[Gam[k][k][l] * Gam[l][i][j] - Gam[k][j][l] * Gam[l][i][k]
                                for k in N3 for l in N3]))


def ricci_at(Gam, X, pt):
    G0 = map_gamma(Gam, lambda e: e.subs(pt))

    def dG(k, i, j, l):
        return sp.diff(Gam[k][i][j], X[l]).subs(pt)
    return sp.Matrix(3, 3, lambda i, j:
                     sp.Add(*[dG(k, i, j, k) - dG(k, i, k, j) for k in N3])
                     + sp.Add(*[G0[k][k][l] * G0[l][i][j] - G0[k][j][l] * G0[l][i][k]
                                for k in N3 for l in N3]))


def hessian(f, Gam, X):
    """D_i D_j f."""
    return sp.Matrix(3, 3, lambda i, j: sp.diff(f, X[i], X[j])
                     - sp.Add(*[Gam[k][i][j] * sp.diff(f, X[k]) for k in N3]))


def hessian_at(f, Gam, X, pt):
    df = [sp.diff(f, x).subs(pt) for x in X]
    return sp.Matrix(3, 3, lambda i, j: sp.diff(f, X[i], X[j]).subs(pt)
                     - sp.Add(*[Gam[k][i][j].subs(pt) * df[k] for k in N3]))


def raise_index(gi, w):
    return [sp.Add(*[gi[i, j] * w[j] for j in N3]) for i in N3]


def contract(A, B):
    """Σ_ij A_ij B_ij; with A = γ^-1 this is γ^ij B_ij."""
    return sp.Add(*[A[i, j] * B[i, j] for i in N3 for j in N3])


# ---- ADM quantities ------------------------------------------------------------------------
def extrinsic_curvature(Gam, N, b, X, dT_g=None):
    """K_ij = (1/2N)(−∂_T γ_ij + D_i b_j + D_j b_i), with b lowered."""
    Db = sp.Matrix(3, 3, lambda i, j: sp.diff(b[j], X[i]) - sp.Add(*[Gam[k][i][j] * b[k] for k in N3]))
    K = (Db + Db.T) / (2 * N)
    return K if dT_g is None else K - dT_g / (2 * N)


def lie_K_at(K, bu, X, pt):
    """(ℒ_b K)_ij at pt, with b raised."""
    K0 = K.subs(pt)
    b0 = [e.subs(pt) for e in bu]
    db = [[sp.diff(bu[k], X[i]).subs(pt) for k in N3] for i in N3]      # db[i][k] = ∂_i b^k
    dK = [[[sp.diff(K[i, j], X[k]).subs(pt) for k in N3] for j in N3] for i in N3]
    return sp.Matrix(3, 3, lambda i, j: sp.Add(*[b0[k] * dK[i][j][k] + K0[k, j] * db[i][k] + K0[i, k] * db[j][k]
                                                for k in N3]))


def divergence_at(T, gi, Gam, X, pt):
    """D^j T_ij at pt, for a symmetric T."""
    T0, gi0 = T.subs(pt), gi.subs(pt)
    G0 = map_gamma(Gam, lambda e: e.subs(pt))

    def DT(k, i, j):                                                   # D_k T_ij
        return (sp.diff(T[i, j], X[k]).subs(pt)
                - sp.Add(*[G0[m][k][i] * T0[m, j] + G0[m][k][j] * T0[i, m] for m in N3]))
    return [sp.Add(*[gi0[j, k] * DT(k, i, j) for j in N3 for k in N3]) for i in N3]


def momentum_at(K, gi, Gam, X, pt):
    """V_i = D^j K_ij − D_i K at pt."""
    trK = contract(gi, K)
    div = divergence_at(K, gi, Gam, X, pt)
    return [div[i] - sp.diff(trK, X[i]).subs(pt) for i in N3]


def momentum(K, gi, Gam, X):
    """V_i = D^j K_ij − D_i K as fields."""
    DK = [[[sp.diff(K[i, j], X[k]) - sp.Add(*[Gam[m][k][i] * K[m, j] + Gam[m][k][j] * K[i, m] for m in N3])
            for j in N3] for i in N3] for k in N3]                     # DK[k][i][j] = D_k K_ij
    trK = contract(gi, K)
    return [sp.Add(*[gi[j, k] * DK[k][i][j] for j in N3 for k in N3]) - sp.diff(trK, X[i]) for i in N3]


# ---- polynomial jets -----------------------------------------------------------------------
def add(*terms):
    """A sum that stays flat when unevaluated, so a display keeps the order of its terms."""
    if any(isinstance(t, sp.MatrixBase) for t in terms):
        out = terms[0]
        for t in terms[1:]:
            out = out + t
        return out
    return sp.Add(*terms)


def truncate(e, X, d):
    """Drop every monomial of total degree above d in X; e is a polynomial in X."""
    e = sp.expand(e)
    if e == 0:
        return sp.Integer(0)
    p = sp.Poly(e, *X)
    return sp.Add(*[c * sp.Mul(*[x ** k for x, k in zip(X, mono)]) for mono, c in p.terms() if sum(mono) <= d])


def truncate_matrix(M, X, d):
    return M.applyfunc(lambda e: truncate(e, X, d))


def inverse_series(A0, A1, X, A2=None, d=1):
    """The inverse of A0 + A1 + A2 (A1 linear, A2 quadratic in X), exact through degree d ≤ 2."""
    Ai = A0.inv()
    S = Ai - Ai * A1 * Ai
    if d >= 2:
        S = S - Ai * A2 * Ai + Ai * A1 * Ai * A1 * Ai
    return truncate_matrix(S, X, d)


# ---- checking and output -------------------------------------------------------------------
def vanishes(e, how='expand'):
    """True when every entry of e is zero.

    'expand' expands polynomials. 'rational' brings an entry over one denominator and cancels, which
    decides rational functions and treats a square root or an exponential as one more generator;
    an entry that this leaves nonzero goes to SymPy's simplify before it counts as nonzero.
    """
    items = list(e) if isinstance(e, (list, tuple, sp.MatrixBase)) else [e]
    for x in items:
        if how == 'expand':
            if sp.expand(x) != 0:
                return False
        elif sp.cancel(sp.together(x)) != 0 and sp.simplify(x) != 0:
            return False
    return True


class Checks:
    """The record one working leaves: its checks, each filed under a step key, and its displays."""

    def __init__(self, working, root):
        self.working = working
        self.root = pathlib.Path(root).resolve()                         # the deposit's root
        self.items, self.displays, self.t0 = [], [], time.time()

    def check(self, step, name, label, ok, route='first', detail='', values=None):
        if not step.startswith('step.') or route not in ('first', 'second'):
            raise ValueError(f'check {name!r}: step {step!r}, route {route!r}')
        if any(c['step'] == step and c['name'] == name for c in self.items):
            raise ValueError(f'check {step} {name} filed twice')
        if values and not all(isinstance(k, str) and isinstance(v, int) for k, v in values.items()):
            raise ValueError(f'check {step} {name}: its values are not integers by name')
        ok = bool(ok)
        entry = {'step': step, 'name': name, 'route': route, 'label': label, 'pass': ok,
                 'detail': detail, 'seconds': round(time.time() - self.t0, 1)}
        if values:
            entry['values'] = {k: int(v) for k, v in values.items()}
        self.items.append(entry)
        print(('PASS  ' if ok else 'FAIL  ') + f'{step} [{route}] {name}: {label}'
              + (f'  [{detail}]' if detail else ''), flush=True)
        return ok

    def display(self, key, step, rhs, lhs=None):
        """Write the display whole, as lhs = rhs, under its key, filed under the step that verifies it."""
        if not key.startswith('display.') or not step.startswith('step.'):
            raise ValueError(f'display {key!r} under {step!r}')
        path = self.root / 'paper' / 'displays' / f'{key}.tex'
        path.parent.mkdir(parents=True, exist_ok=True)
        text = (rhs if lhs is None else f'{lhs} = {rhs}').strip() + '\n'
        path.write_text(text, encoding='utf-8', newline='\n')
        self.displays.append({'key': key, 'step': step, 'file': path.relative_to(self.root).as_posix(),
                              'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()})

    def finish(self):
        out = self.root / 'workings' / 'out'
        out.mkdir(parents=True, exist_ok=True)
        failed = sum(not c['pass'] for c in self.items)
        here = self.root / 'workings'
        files = {here / f'{self.working}.py'} | {pathlib.Path(m.__file__).resolve() for m in list(sys.modules.values())
                                                 if getattr(m, '__file__', None)
                                                 and pathlib.Path(m.__file__).resolve().parent == here}
        sources = {f.relative_to(self.root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
        record = {'working': f'workings/{self.working}.py', 'passed': len(self.items) - failed,
                  'failed': failed, 'seconds': round(time.time() - self.t0, 1),
                  'python': platform.python_version(), 'sympy': sp.__version__, 'sources': sources,
                  'checks': self.items, 'displays': self.displays}
        (out / f'{self.working}.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n',
                                                encoding='utf-8', newline='\n')
        print(f'{self.working}: {record["passed"]} passed, {failed} failed, {record["seconds"]} s', flush=True)
        return 1 if failed else 0
