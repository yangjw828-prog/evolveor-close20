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

def exact_fixed(m, xint, log=lambda *a: print(*a, flush=True)):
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
    if unk:
        # columns with a single live tight row are determined last; then min-degree elimination on what is left
        colrows = {j: {i for i, _ in m.col[j] if R[i] is not None and j in R[i]} for j in unk}
        rows = {i: [dict(R[i]), eq[i] - val[i]] for i in eq if R[i]}; post = []; st = [j for j in unk if len(colrows[j]) == 1]
        while st:
            j = st.pop()
            if j not in colrows or len(colrows[j]) != 1: continue
            i = next(iter(colrows[j])); d, b = rows.pop(i); post.append((j, d, b)); del colrows[j]
            for jj in d:
                if jj in colrows:
                    colrows[jj].discard(i)
                    if len(colrows[jj]) == 1: st.append(jj)
        log('kernel after column peeling', len(colrows), 'rows', len(rows), time.time() - t0)
        import heapq
        hp = [(len(r), j) for j, r in colrows.items()]; heapq.heapify(hp); cnt = 0
        while hp:
            dg, j = heapq.heappop(hp)
            if j not in colrows: continue
            if dg != len(colrows[j]): heapq.heappush(hp, (len(colrows[j]), j)); continue
            rs = colrows.pop(j)
            if not rs: x[j] = F(0); log('undetermined', m.cname[j]); continue
            i = min(rs, key=lambda i: len(rows[i][0])); d, b = rows.pop(i); a = d[j]; post.append((j, d, b))
            for jj in d:
                if jj in colrows: colrows[jj].discard(i)
            for i2 in rs:
                if i2 == i: continue
                d2 = rows[i2][0]; f = d2[j] / a
                for jj, v in d.items():
                    w = d2.get(jj, 0) - f * v
                    if w: d2[jj] = w; colrows.get(jj, set()).add(i2)
                    else: d2.pop(jj, None); colrows.get(jj, set()).discard(i2)
                rows[i2][1] -= f * b
            cnt += 1
            if cnt % 2000 == 0: log('eliminated', cnt, 'left', len(colrows), time.time() - t0)
        for j, d, b in reversed(post): x[j] = (b - sum(v * x[jj] for jj, v in d.items() if jj != j)) / d[j]
    log('exact basics done', time.time() - t0)
    return x

def write_sol(m, x, path):
    with open(path, 'w') as f:
        for j, v in enumerate(x):
            if v: f.write('%s %s\n' % (m.cname[j], v))
