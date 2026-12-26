"""Per-course subproblems of the priced model: LP (links generated lazily), MIP, reduced-cost data."""
import time, numpy as np, scipy.sparse as sp, highspy
inf = float('inf')

def passlp(M, c, lo, hi, l, u, ints=None, **opt):
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); lp = highspy.HighsLp(); K = M.tocsc()
    lp.num_col_ = M.shape[1]; lp.num_row_ = M.shape[0]; lp.col_cost_ = c; lp.col_lower_ = l; lp.col_upper_ = u; lp.row_lower_ = lo; lp.row_upper_ = hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = K.indptr; lp.a_matrix_.index_ = K.indices; lp.a_matrix_.value_ = K.data
    if ints is not None: lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in ints]
    for k, v in opt.items(): h.setOptionValue(k, v)
    h.passModel(lp); return h

def reduce(M, lo, hi, lb, ub):
    """Drop fixed columns and rows that cannot be violated. Returns kept rows/cols, shifted sides."""
    free = np.flatnonzero(lb < ub); fx = np.where(lb < ub, 0, lb); s = M @ fx; lo = lo - s; hi = hi - s; R = M[:, free].tocsr()
    P = R.maximum(0); N = R.minimum(0); l, u = lb[free], ub[free]; big = 1e18
    U = np.where(np.isinf(u), big, u); mx = P @ U + N @ l; mn = P @ l + N @ U
    bad = (mn > hi + 1e-7) | (mx < lo - 1e-7); need = (mx > hi + 1e-9) | (mn < lo - 1e-9)
    return free, np.flatnonzero(need), R, lo, hi, bool(bad.any())

class Block:
    """min c x over the rows of course v within a box."""
    def __init__(s, C, v): s.v = v; s.J = C.cols[v]; s.I = C.own[v]; s.M = C.M[s.I][:, s.J].tocsr(); s.lo = C.lo[s.I]; s.hi = C.hi[s.I]; s.int = C.isint[s.J]; s.typ = C.typ[s.J]; pos = {j: k for k, j in enumerate(s.J)}; s.lk = np.array([(pos[j], pos[k]) for j, k in C.links if k in pos and C.typ[j] == 'x' and C.lb[k] < 1]).reshape(-1, 2)
    def lp(s, c, lb, ub, tl=600):
        """returns value, x, reduced costs, duals (rows, active links)"""
        free, need, R, lo, hi, bad = reduce(s.M, s.lo, s.hi, lb, ub)
        if bad: return inf, None, None, None
        const = float(c @ np.where(lb < ub, 0, lb)); pos = -np.ones(len(lb), int); pos[free] = range(len(free))
        h = passlp(R[need], c[free], lo[need], hi[need], lb[free], ub[free], time_limit=float(tl)); act = []
        lk = s.lk[(ub[s.lk[:, 0]] > 0) & (lb[s.lk[:, 1]] < 1)] if len(s.lk) else s.lk; on = np.zeros(len(lk), bool)
        while True:
            h.run(); st = str(h.getModelStatus())
            if 'kInfeasible' in st: return inf, None, None, None
            if 'kOptimal' not in st: return None, None, None, None
            z = np.array(h.getSolution().col_value); x = np.where(lb < ub, 0, lb); x[free] = z
            viol = x[lk[:, 0]] - x[lk[:, 1]] if len(lk) else np.zeros(0); add = np.flatnonzero((viol > 1e-6) & ~on)
            if not len(add): break
            for q in add:
                i, k = lk[q]; on[q] = True; act.append(q); r = [(pos[i], -1.), (pos[k], 1.)]; b = 0.
                if pos[i] < 0: b += lb[i]; r = r[1:]
                if pos[k] < 0: b -= lb[k]; r = [t for t in r if t[0] >= 0]
                h.addRow(b, inf, len(r), np.array([t[0] for t in r], np.int32), np.array([t[1] for t in r]))
        d = np.array(h.getSolution().row_dual); y = np.zeros(len(s.I)); y[need] = d[:len(need)]; yl = {tuple(lk[q]): d[len(need) + t] for t, q in enumerate(act) if abs(d[len(need) + t]) > 1e-9}
        rc = c - s.M.T @ y
        for (i, k), w in yl.items(): rc[i] += w; rc[k] -= w
        return h.getInfo().objective_function_value + const, x, rc, (y, yl)
    def mip(s, c, lb, ub, tl=120, stop=None, links=True, gap=1e-4, pool=False, hint=None):
        """returns dual bound, best value, solution. stop: threshold; stops once bound > stop or a solution <= stop is known"""
        free, need, R, lo, hi, bad = reduce(s.M, s.lo, s.hi, lb, ub)
        if bad: return (inf, inf, None) + (([],) if pool else ())
        const = float(c @ np.where(lb < ub, 0, lb)); K = R[need]; lo, hi = lo[need], hi[need]
        lk = s.lk[(ub[s.lk[:, 0]] > 0) & (lb[s.lk[:, 1]] < 1)] if len(s.lk) else s.lk
        if links and len(lk) and len(lk) < 20000:
            fx = np.where(lb < ub, 0, lb); q = len(lk); E = sp.csr_matrix((np.r_[-np.ones(q), np.ones(q)], (np.r_[np.arange(q), np.arange(q)], np.r_[lk[:, 0], lk[:, 1]])), shape=(q, len(lb)))
            K = sp.vstack([K, E[:, free]]).tocsr(); lo = np.r_[lo, -(E @ fx)]; hi = np.r_[hi, np.full(q, inf)]
        h = passlp(K, c[free], lo, hi, lb[free], ub[free], s.int[free], time_limit=float(tl), mip_rel_gap=0., mip_abs_gap=gap)
        got = []
        if pool: h.cbMipImprovingSolution.subscribe(lambda e: got.append(np.array(e.data_out.mip_solution)))
        if hint is not None: z = highspy.HighsSolution(); z.col_value = list(hint[free]); h.setSolution(z)
        if stop is not None:
            def cb(e):
                if e.data_out.mip_dual_bound + const > stop or e.data_out.mip_primal_bound + const <= stop: e.interrupt()
            h.cbMipInterrupt.subscribe(cb)
        h.run(); st = str(h.getModelStatus()); I = h.getInfo()
        if 'kInfeasible' in st: return (inf, inf, None) + (([],) if pool else ())
        x = None; o = inf
        if I.primal_solution_status == 2: x = np.where(lb < ub, 0, lb); x[free] = np.array(h.getSolution().col_value); o = I.objective_function_value + const
        b = I.mip_dual_bound + const
        b = b if abs(b) < 1e15 else -inf
        if not pool: return b, o, x
        res = [x] if x is not None else []; base = np.where(lb < ub, 0, lb)
        for g in got[-4:]: z = base.copy(); z[free] = g; res.append(z)
        return b, o, x, res
