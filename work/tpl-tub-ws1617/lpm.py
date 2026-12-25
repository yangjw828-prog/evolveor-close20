"""Aggregated LP/MIP built from agg.load. Columns and rows carry tuple names that map back to original rows."""
import re, collections
import numpy as np
dd = collections.defaultdict
INF = float('inf')

class LP:
    def __init__(s): s.cid = {}; s.cn = []; s.c = []; s.l = []; s.u = []; s.int = []; s.rn = []; s.rid = {}; s.lo = []; s.hi = []; s.ri = []; s.rj = []; s.rv = []
    def col(s, n, c, l, u, i=1): s.cid[n] = len(s.cn); s.cn.append(n); s.c.append(c); s.l.append(l); s.u.append(u); s.int.append(i)
    def row(s, n, terms, lo, hi):
        k = len(s.rn); s.rid[n] = k; s.rn.append(n); s.lo.append(lo); s.hi.append(hi)
        for j, a in terms: s.ri.append(k); s.rj.append(s.cid[j]); s.rv.append(a)
    def highs(s, mip=False):
        import highspy, scipy.sparse as sp
        h = highspy.Highs(); lp = highspy.HighsLp(); f = lambda v: np.array(v, dtype=float)
        A = sp.csc_matrix((f(s.rv), (s.ri, s.rj)), shape=(len(s.rn), len(s.cn)))
        lp.num_col_ = len(s.cn); lp.num_row_ = len(s.rn); lp.col_cost_ = f(s.c); lp.col_lower_ = f(s.l); lp.col_upper_ = f(s.u); lp.row_lower_ = f(s.lo); lp.row_upper_ = f(s.hi)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        if mip: lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in s.int]
        h.passModel(lp); return h

def build(A, link=False):
    """Relaxation of the original model (sums of original rows; dominated conflict rows omitted)."""
    L = LP(); sl = A.slots; m = A.m
    preN = dd(int); preW = dd(int); T = {v: len(k) for v, k in A.T.items()}
    for v, k, P in A.preN: preN[v, P] += 1
    for v, k, t, r in A.preY: preW[v, t, r] += 1
    maxN = dd(int)
    for (v, k), o in A.optN.items():
        for P in o: maxN[v, P] += 1
    for (v, P), (mx, _, _) in A.mx.items(): maxN[v, P] = min(maxN[v, P], mx) if (v, P) in maxN else 0
    ycost = {}; ycnt = dd(int)
    for (v, k, t, r), j in A.Yj.items(): ycost.setdefault((v, t, r), A.cost[j]); assert ycost[v, t, r] == A.cost[j]; ycnt[v, t, r] += 1
    for v in sorted(A.T): L.col(('b', v), 10000, 0, T[v])
    for (v, P) in sorted(maxN): L.col(('n', v, P), 0, preN.get((v, P), 0), maxN[v, P])
    for (v, t, r) in sorted(ycost): L.col(('w', v, t, r), ycost[v, t, r], preW.get((v, t, r), 0), ycnt[v, t, r])
    for (v, P) in sorted(A.mn): L.col(('d', v, P), 10, 0, INF, 0)
    for (s, v), o in A.sv.items():
        L.col(('a', s, v), 500, 0, 1, 0)
        for P, c in o.items(): L.col(('x', s, v, P), c, 0, 1)
    for g in A.gz:
        L.col(('c', g), 2, 0, 3, 0)
        for P in A.gz[g]: L.col(('z', g, P), 0, 0, 1)
    for (s, v), o in A.sv.items(): L.row(('stu', s, v), [(('a', s, v), 1)] + [(('x', s, v, P), 1) for P in o], 1, 1)
    best = dd(dict)
    for s, S, i in A.conf:
        if len({v for v, P in S}) > 1: best[s].setdefault(S, i)
    for s, D in best.items():
        for S, i in D.items():
            if not any(S < S2 for S2 in D): L.row(('conf', s, i), [(('x', s, v, P), 1) for v, P in S], -INF, 1)
    for g, mem in A.grp.items():
        v = A.gv[g]
        for s, P in mem: L.row(('grp', g, s, P), [(('z', g, P), 1), (('x', s, v, P), -1)], 0, INF)
    for g in A.gz:
        L.row(('gone', g), [(('z', g, P), 1) for P in A.gz[g]] + [(('c', g), -1)], -INF, 1)
        for s, v in A.gpen.get(g, ()): L.row(('gpen', g, s), [(('c', g), 1), (('a', s, v), -1)], 0, INF)
    byP = dd(list)
    for (v, P) in maxN: byP[v].append(P)
    for v in sorted(A.T): L.row(('tut', v), [(('n', v, P), 1) for P in byP[v]] + [(('b', v), 1)], T[v], T[v])
    wr = dd(list)
    for (v, t, r) in ycost: wr[v, t].append(r)
    for v, t in sorted({(v, t) for v, k, t in A.optY}): L.row(('amt', v, t), [(('n', v, P), 1) for P in byP[v] if t in sl(P)] + [(('w', v, t, r), -1) for r in wr[v, t]], 0, 0)
    xs = dd(list)
    for (s, v), o in A.sv.items():
        for P in o: xs[v, P].append(s)
    A.xs = xs
    pv = dd(set)
    for v, P in xs: pv[v].add(P)
    for (v, t), (caps, nx, i) in sorted(A.cap.items()):
        L.row(('cap', v, t), [(('w', v, t, r), c) for r, c in caps.items() if (v, t, r) in ycost] + [(('x', s, v, P), -1) for P in pv[v] if t in sl(P) for s in xs[v, P]], 0, INF)
    for (v, P), (mn, nx, nn, i) in sorted(A.mn.items()):
        L.row(('min', v, P), [(('x', s, v, P), 1) for s in xs[v, P]] + [(('d', v, P), 1)] + ([(('n', v, P), -mn)] if (v, P) in maxN else []), 0, INF)
    rs = {}
    for n, S in A.room.items():
        k = frozenset(A.key[j][0:1] + A.key[j][2:] for j in S); rs.setdefault(k, n)
    for S, n in rs.items():
        if not any(S < S2 for S2 in rs): L.row(('room', n), [(('w',) + q, 1) for q in S], -INF, 1)
    L.maxN = maxN; L.preN = preN; L.byP = byP; L.wr = wr; L.ycost = ycost; L.T = T
    return L

def project(A, L, x):
    """Original point -> aggregated point (float array)."""
    y = np.zeros(len(L.cn))
    for j, v in enumerate(x):
        if not v: continue
        k, q = A.kind[j], A.key[j]
        n = {'X': lambda: ('x',) + q, 'a': lambda: ('a',) + q, 'c': lambda: ('c', q), 'Z': lambda: ('z',) + q, 'd': lambda: ('d',) + q,
             'b': lambda: ('b', q[0]), 'N': lambda: ('n', q[0], q[2]), 'Y': lambda: ('w', q[0], q[2], q[3])}[k]()
        y[L.cid[n]] += float(v)
    return y
