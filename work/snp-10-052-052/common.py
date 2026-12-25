"""Shared helpers: exact model + float arrays, HiGHS wrappers, exact basic solutions."""
import sys, os, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from fractions import Fraction as F
import numpy as np, scipy.sparse as sp, highspy, mps, check_primal
INF = highspy.kHighsInf

class Fl:
    """Float view of the exact model."""
    def __init__(s, m):
        g = lambda v, d: d if v is None else float(v)
        s.m = m; s.n = len(m.cname); s.k = len(m.rname)
        s.c = np.array([float(v) for v in m.cost]); s.lb = np.array([g(v, -INF) for v in m.lb]); s.ub = np.array([g(v, INF) for v in m.ub])
        s.lo = np.array([g(v, -INF) for v in m.lo]); s.hi = np.array([g(v, INF) for v in m.hi]); s.int = np.array(m.isint, dtype=bool)
        st = np.cumsum([0] + [len(c) for c in m.col])
        s.A = sp.csc_matrix((np.array([float(v) for c in m.col for _, v in c]), np.array([i for c in m.col for i, _ in c], dtype=np.int32), st), shape=(s.k, s.n))
        s.R = s.A.tocsr()

def highs(c, lb, ub, A, lo, hi, integ=None, offset=0.0, **opt):
    h = highspy.Highs(); h.setOptionValue('output_flag', False)
    for k, v in opt.items(): h.setOptionValue(k, v)
    A = A.tocsc(); lp = highspy.HighsLp(); lp.num_col_ = A.shape[1]; lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.asarray(c, float); lp.col_lower_ = np.asarray(lb, float); lp.col_upper_ = np.asarray(ub, float)
    lp.row_lower_ = np.asarray(lo, float); lp.row_upper_ = np.asarray(hi, float); lp.offset_ = float(offset)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    if integ is not None and np.any(integ): lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integ]
    h.passModel(lp); return h

def exact_fixed(m, xint, log=print):
    """Fix integer columns at the integral values xint {j: int}; solve the LP; rebuild the basic solution over Q. Returns full Fraction vector or None."""
    fl = Fl(m); n, k = fl.n, fl.k; t0 = time.time()
    lb = fl.lb.copy(); ub = fl.ub.copy()
    for j, v in xint.items(): lb[j] = ub[j] = float(v)
    h = highs(fl.c, lb, ub, fl.A, fl.lo, fl.hi, primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9); h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal: log('fixed LP status', h.getModelStatus()); return None
    log('fixed LP obj', repr(h.getInfo().objective_function_value), time.time() - t0)
    B = h.getBasis(); S = highspy.HighsBasisStatus; x = [None] * n; unk = set(); val = [F(0)] * k
    for j in range(n):
        st = B.col_status[j]
        if j in xint: x[j] = F(xint[j])
        elif st == S.kBasic: unk.add(j); continue
        elif st == S.kUpper and m.ub[j] is not None: x[j] = m.ub[j]
        else: x[j] = m.lb[j] if m.lb[j] is not None else F(0)
        if x[j]:
            for i, a in m.col[j]: val[i] += a * x[j]
    eq = {}                                         # tight rows -> rhs
    for i in range(k):
        st = B.row_status[i]
        if st == S.kBasic and m.lo[i] != m.hi[i]: continue
        if m.lo[i] == m.hi[i]: eq[i] = m.lo[i]
        elif st == S.kUpper and m.hi[i] is not None: eq[i] = m.hi[i]
        elif m.lo[i] is not None and st == S.kLower: eq[i] = m.lo[i]
        else: eq[i] = m.hi[i] if m.hi[i] is not None else m.lo[i]
    R = [None] * k; 
    for i in eq: R[i] = {}
    for j in unk:
        for i, a in m.col[j]:
            if R[i] is not None: R[i][j] = R[i].get(j, 0) + a
    q = [i for i in eq if len(R[i]) == 1]; left = len(unk)
    def setx(j, v):
        x[j] = v; unk.discard(j)
        for i, a in m.col[j]:
            val[i] += a * v
            if R[i] is not None and j in R[i]:
                del R[i][j]
                if len(R[i]) == 1: q.append(i)
    while q:
        i = q.pop()
        if len(R[i]) != 1: continue
        (j, a), = R[i].items(); setx(j, (eq[i] - val[i]) / a)
    log('unknown basics', left, 'after peeling', len(unk), time.time() - t0)
    if unk:                                         # small kernel: sparse exact elimination
        rows = [[dict(R[i]), eq[i] - val[i]] for i in eq if R[i]]; piv = []
        import heapq
        colrows = collections.defaultdict(set)
        for r, (d, _) in enumerate(rows):
            for j in d: colrows[j].add(r)
        done = set()
        for j in sorted(unk, key=lambda j: len(colrows[j])):
            cand = [r for r in colrows[j] if r not in done]
            if not cand: log('singular at', m.cname[j]); continue
            r = min(cand, key=lambda r: len(rows[r][0])); done.add(r); d, b = rows[r]; a = d[j]
            for r2 in cand:
                if r2 == r: continue
                d2 = rows[r2][0]; f = d2[j] / a
                for jj, v in d.items():
                    w = d2.get(jj, 0) - f * v
                    if w: d2[jj] = w; colrows[jj].add(r2)
                    else: d2.pop(jj, None); colrows[jj].discard(r2)
                rows[r2][1] -= f * b
            piv.append((j, r))
        for j, r in reversed(piv):
            d, b = rows[r]; x[j] = (b - sum(v * x[jj] for jj, v in d.items() if jj != j)) / d[j]
        for j in range(n):
            if x[j] is None: x[j] = F(0)
    log('exact basics done', time.time() - t0)
    return x

def write_sol(m, x, path):
    with open(path, 'w') as f:
        for j, v in enumerate(x):
            if v: f.write('%s %s\n' % (m.cname[j], v))
