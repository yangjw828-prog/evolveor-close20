"""Rebuild an exactly feasible rational point from integer values: LP with fixed integers, then exact basis solve."""
import collections
from fractions import Fraction as F
import numpy as np, highspy, check_primal
from snp import highs
def rebuild(core, x, verbose=True):
    m = core.m; n = len(m.cname); M = len(m.rname)
    if not hasattr(core, 'hfix'):
        core.hfix = highs(m); core.hfix.setOptionValue('output_flag', False); core.hfix.setOptionValue('primal_feasibility_tolerance', 1e-9); core.hfix.setOptionValue('dual_feasibility_tolerance', 1e-9)
    h = core.hfix; ints = [j for j in range(n) if m.isint[j]]; val = {j: F(int(round(float(x[j])))) for j in ints}
    for j, b in core.bin.items(): val[b] = F(1 if val[j] > 0 else 0)
    idx = np.array(ints, dtype=np.int32); v = np.array([float(val[j]) for j in ints]); h.changeColsBounds(len(ints), idx, v, v); h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal: return None
    b = h.getBasis(); Bas = highspy.HighsBasisStatus; cs = list(b.col_status); rs = list(b.row_status)
    X = [None] * n; unk = set()
    for j in range(n):
        if j in val: X[j] = val[j]
        elif cs[j] == Bas.kBasic: unk.add(j)
        elif cs[j] == Bas.kUpper and m.ub[j] is not None: X[j] = m.ub[j]
        else: X[j] = m.lb[j] if m.lb[j] is not None else (m.ub[j] if m.ub[j] is not None else F(0))
    eq = {}
    for i in range(M):
        if rs[i] == Bas.kBasic: continue
        side = m.hi[i] if rs[i] == Bas.kUpper and m.hi[i] is not None else m.lo[i] if m.lo[i] is not None else m.hi[i]
        eq[i] = [{}, side]
    for j, c in enumerate(m.col):
        for i, a in c:
            if i in eq:
                if j in unk: eq[i][0][j] = eq[i][0].get(j, 0) + a
                elif X[j]: eq[i][1] -= a * X[j]
    where = collections.defaultdict(set)
    for i, (r, _) in eq.items():
        for j in r: where[j].add(i)
    order = []; todo = set(eq)
    q = [i for i in todo if len(eq[i][0]) <= 1]
    def forward():
        while q:
            i = q.pop()
            if i not in todo or len(eq[i][0]) > 1: continue
            if not eq[i][0]:
                todo.discard(i); continue
            (j, a), = eq[i][0].items(); v = eq[i][1] / a; X[j] = v; todo.discard(i)
            for k in list(where[j]):
                if k in todo:
                    eq[k][1] -= eq[k][0].pop(j) * v
                    if len(eq[k][0]) <= 1: q.append(k)
    forward()
    # column singletons: postpone their equation
    stack = []; cq = [j for j in unk if X[j] is None and len(where[j] & todo) == 1]
    while cq:
        j = cq.pop()
        if X[j] is not None: continue
        w = where[j] & todo
        if len(w) != 1: continue
        i, = w; stack.append((j, i)); todo.discard(i)
        for k in eq[i][0]:
            if k != j and X[k] is None and len(where[k] & todo) == 1: cq.append(k)
    post = {j for j, _ in stack}
    # dense core by sparse Gauss-Jordan
    left = [i for i in todo]; piv = []
    if verbose and left: print('exact core size', len(left), flush=True)
    rows = {i: (dict(eq[i][0]), eq[i][1]) for i in left}; cw = collections.defaultdict(set)
    for i, (r, _) in rows.items():
        for j in r: cw[j].add(i)
    act = set(rows)
    while act:
        i = min(act, key=lambda k: len(rows[k][0])); r, rhs = rows[i]; act.discard(i)
        if not r: continue
        j = min(r, key=lambda c: len(cw[c] & act)); a = r[j]; piv.append((j, i))
        for k in list(cw[j]):
            if k == i or k not in act: continue
            f = rows[k][0][j] / a
            for c, z in r.items():
                nv = rows[k][0].get(c, 0) - f * z
                if nv: rows[k][0][c] = nv; cw[c].add(k)
                else: rows[k][0].pop(c, None); cw[c].discard(k)
            rows[k] = (rows[k][0], rows[k][1] - f * rhs)
    for j, i in reversed(piv):
        r, rhs = rows[i]; X[j] = (rhs - sum(a * X[c] for c, a in r.items() if c != j)) / r[j]
    for j, i in reversed(stack):
        r, rhs = eq[i]; X[j] = (rhs - sum(a * X[c] for c, a in r.items() if c != j)) / r[j]
    if any(v is None for v in X): return None
    obj, bad = check_primal.check(m, X)
    if verbose: print('exact rebuild obj %.6f violations %d %s' % (float(obj), len(bad), [(k, n, float(d)) for k, n, d in bad[:3]]), flush=True)
    return (obj, X) if not bad else None
def write(core, X, path):
    with open(path, 'w') as f: f.writelines('%s %s\n' % (core.m.cname[j], v) for j, v in enumerate(X) if v)
