"""Better prices for the coupling rows. Master LP = mixture of the full LP (weight mu) and the convex hull of integer plans found so far (weight 1-mu) for the four
plant blocks with products 0, 1, 4; its coupling duals are used to price the blocks, a MIP (early weeks integer, late weeks linear with programme rows) returns new plans.
Everything here is floating point: the result is a price vector (out/dual.pkl) for the exact block search and a pool of plans."""
import blkp, emip
from blk import *
class Oracle:
    def __init__(o, b, e, T, X):
        o.b = b; o.n = b.lp.num_col_; o.lpg = g = highspy.Highs(); g.setOptionValue('output_flag', False); g.setOptionValue('threads', 1); g.passModel(b.lp); o.I = [int(j) for j in b.ints if emip.early(e, int(j), T)]
        o.g = h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.passModel(b.lp); nm = []
        for q in range(e.ncut, len(e.ext)):
            if q in b.xrow and emip.early(e, e.n + q, T): h.addVar(0.0, 1e6); c = h.getNumCol() - 1; h.changeCoeff(b.xrow[q], c, -1.0); h.changeRowBounds(b.xrow[q], 0.0, 0.0); nm.append((c, [b.ncol[j] for j in e.ext[q][0]]))
        o.nm = nm; ix = np.array([b.ncol[j] for j in o.I] + [c for c, _ in nm], dtype=np.int32); h.changeColsIntegrality(len(ix), ix, np.array([highspy.HighsVarType.kInteger] * len(ix))); o.ix = np.arange(o.n, dtype=np.int32); o.X = X; o.ex = [(int(j), float(X[int(j)])) for j in b.ints]
    def known(o, cost, full=True):
        """best completion of the known solution (all its integers, or the early ones only) at these prices"""
        g = o.lpg; g.changeColsCost(o.n, o.ix, cost); L = o.ex if full else [(j, float(o.X[j])) for j in o.I]
        for j, v in L: g.changeColBounds(o.b.ncol[j], v, v)
        g.run(); s = np.array(g.getSolution().col_value)
        for j, _ in L: x = o.b.ncol[j]; g.changeColBounds(x, o.b.lp.col_lower_[x], o.b.lp.col_upper_[x])
        return s
    def lpval(o, cost): g = o.lpg; g.changeColsCost(o.n, o.ix, cost); g.run(); return g.getInfo().objective_function_value, np.array(g.getSolution().row_dual)
    def solve(o, cost, start, minutes):
        v0, dual = o.lpval(cost); h = o.g; h.changeColsCost(o.n, o.ix, cost); h.changeObjectiveOffset(-v0); s = highspy.HighsSolution(); s.col_value = list(start) + [float(sum(start[c] for c in L)) for _, L in o.nm]; h.clearSolver(); h.setSolution(s)
        for k, v in dict(time_limit=h.getRunTime() + minutes * 60, mip_abs_gap=20.0, mip_rel_gap=0.0, mip_heuristic_effort=0.3).items(): h.setOptionValue(k, v)
        h.run(); i = h.getInfo(); z = np.array(h.getSolution().col_value)[:o.n]; ok = len(z) == o.n and i.primal_solution_status == 2; return v0, dual, i.objective_function_value + v0 if ok else None, i.mip_dual_bound + v0, z if ok else None, i.mip_node_count
def worker(b, e, T, X, qi, qo, B):
    try:
        o = Oracle(b, e, T, X)
        while True:
            t = qi.get()
            if t is None: return
            if t[0] == 'known': qo.put((B, o.known(*t[1:])))
            else: qo.put((B, o.solve(*t[1:])))
    except Exception: qo.put((B, traceback.format_exc()))
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--thin', type=int, default=0); a.add_argument('--dcuts', default=''); a.add_argument('--T', type=int, default=12); a.add_argument('--mu', type=float, default=0.3); a.add_argument('--each', type=float, default=2.5); a.add_argument('--grow', type=float, default=1.03); a = a.parse_args(); T0 = time.time(); os.makedirs('out', exist_ok=True)
    e = Engine(a.model, thin=a.thin, dcuts=a.dcuts or None); X = e.c.sol(); U = float(check_primal.check(e.m, X)[0]); e.start(); st, v, z, y = e.solve({}); y = e.clean(y, {}); yl = e.yl.copy(); V0 = float(e.value(y, {})[0]); print('root %.3f gap %.1f %.0fs' % (V0, U - V0, time.time() - T0), flush=True); bc, br, nb, plant, cols = partition(e); BB = [0, 1, 2, 3]; S = {B: Sub(e, B, bc, br, yl, y) for B in BB}
    lp = e.g.getLp(); off = lp.offset_; nr, nc = lp.num_row_, lp.num_col_; M_ = sp.csc_matrix((np.array(lp.a_matrix_.value_), np.array(lp.a_matrix_.index_), np.array(lp.a_matrix_.start_)), shape=(nr, nc)); rk = np.array([br[i] for i in e.A.rows] + [-5] * (e.nA - len(e.A.rows)) + list(br[e.M:])); K = np.flatnonzero(rk == -1); MK = M_.tocsr()[K].tocsc(); c0 = np.array(lp.col_cost_)
    AK = {B: MK[:, S[B].lc].tocsr() for B in BB}; cB = {B: c0[S[B].lc] for B in BB}
    # master
    n2 = highspy.HighsLp(); n2.num_col_ = nc; n2.num_row_ = nr; n2.offset_ = off; n2.col_cost_ = c0; cl = np.array(lp.col_lower_); cu = np.array(lp.col_upper_); rl = np.array(lp.row_lower_); ru = np.array(lp.row_upper_); mu = a.mu
    for B in BB: q = S[B]; cl[q.lc] *= mu; cu[q.lc] *= mu; rl[q.lr] *= mu; ru[q.lr] *= mu
    n2.col_lower_ = cl; n2.col_upper_ = cu; n2.row_lower_ = rl; n2.row_upper_ = ru; n2.a_matrix_.format_ = highspy.MatrixFormat.kColwise; n2.a_matrix_.start_ = M_.indptr; n2.a_matrix_.index_ = M_.indices; n2.a_matrix_.value_ = M_.data
    g = highspy.Highs(); g.setOptionValue('output_flag', False); g.setOptionValue('threads', 1); g.passModel(n2); g.setOptionValue('dual_feasibility_tolerance', 1e-9); conv = {}
    for B in BB: g.addRow(1.0, 1.0, 0, np.array([], dtype=np.int32), np.array([])); conv[B] = g.getNumRow() - 1
    pool = {B: [] for B in BB}
    def add(B, z, src):
        ak = AK[B] @ z; cz = float(cB[B] @ z)
        for q in pool[B]:
            if abs(q[0] - cz) < 0.5 and np.abs(q[1] - ak).max() < 1e-3: return False
        nz = np.flatnonzero(np.abs(ak) > 1e-9); g.addCol((1 - mu) * cz, 0.0, INF, len(nz) + 1, np.r_[K[nz], conv[B]].astype(np.int32), np.r_[(1 - mu) * ak[nz], 1.0]); pool[B].append((cz, ak, z.astype(np.float32), src)); return True
    cx = mp.get_context('fork'); qi = {B: cx.Queue() for B in BB}; qo = cx.Queue(); keep = e.g; e.g = None; ps = [cx.Process(target=worker, args=(S[B], e, a.T, X, qi[B], qo, B), daemon=True) for B in BB]; [p.start() for p in ps]; e.g = keep
    def ask(msg):
        for B in BB: qi[B].put(msg[B])
        r = {}
        while len(r) < len(BB): B, v = qo.get(timeout=3600); r[B] = v; assert not isinstance(v, str), v
        return r
    yK = yl[K]; cost = {B: cB[B] - AK[B].T @ yK for B in BB}
    if os.path.exists('prev/dw.pkl'):
        J = pickle.load(open('prev/dw.pkl', 'rb'))
        for B in BB: [add(B, q[2].astype(float), 'old') for q in J['pool'][B]]
        print('pool of the earlier run', {B: len(pool[B]) for B in BB})
    for full in (True, False):
        for B, s in ask({B: ('known', cost[B], full) for B in BB}).items(): add(B, s, 'known%d' % full)
    best = None; it = 0; hist = []; each = a.each; ylb = yl.copy()
    while time.time() - T0 < (a.minutes - 6) * 60 - each * 60:
        it += 1; t1 = time.time(); g.run(); obj = g.getInfo().objective_function_value; rd = np.array(g.getSolution().row_dual); yK = rd[K]; tm = time.time() - t1; cost = {B: cB[B] - AK[B].T @ yK for B in BB}; th = {B: min((q[0] - yK @ q[1], i) for i, q in enumerate(pool[B])) for B in BB}
        r = ask({B: ('mip', cost[B], pool[B][th[B][1]][2].astype(float), each) for B in BB}); LB = {B: r[B][0] for B in BB}; Sy = obj - sum(mu * LB[B] + (1 - mu) * th[B][0] for B in BB); pr = {B: min(th[B][0], r[B][2]) if r[B][2] is not None else th[B][0] for B in BB}; val = Sy + sum(pr.values()); low = Sy + sum(LB.values()); dl = Sy + sum(max(r[B][3], LB[B]) for B in BB); known = {B: pool[B][0][0] - yK @ pool[B][0][1] for B in BB}
        new = {B: add(B, r[B][4], 'it%d' % it) if r[B][4] is not None else False for B in BB}; hist.append(val)
        print('it %d master %.1f | LP at y %.1f model %.1f plans found %.1f solver bound %.1f | per block over LP: model %s found %s bound %s known %s | new %s nodes %s  lp %.0fs total %.0fs' % (it, obj, low, Sy + sum(t for t, _ in th.values()), val, dl, [round(th[B][0] - LB[B]) for B in BB], [round(pr[B] - LB[B]) for B in BB], [round(r[B][3] - LB[B]) for B in BB], [round(known[B] - LB[B]) for B in BB], [int(new[B]) for B in BB], [r[B][5] for B in BB], tm, time.time() - T0), flush=True)
        if best is None or val > best[0]:
            best = (val, yK.copy()); yl2 = yl.copy(); yl2[:] = rd[:nr]
            for B in BB: yl2[S[B].lr] = r[B][1]
            e.g.changeColsCost  # keep the engine LP untouched
            y2 = e.clean(e.lift(yl2), {}); v2, miss = e.value(y2, {}); print('  best so far %.1f (gap %.1f); exact value of the stored prices %s' % (val, U - val, v2 and float(v2)), flush=True)
            if v2 is not None: pickle.dump((y2, yl2), open('out/dual.pkl', 'wb'))
        pickle.dump(dict(pool=pool, best=best, K=K, hist=hist), open('out/tmp.pkl', 'wb')); os.replace('out/tmp.pkl', 'out/dw.pkl'); json.dump({'dw': best[0]}, open('out/out.json', 'w')); each *= a.grow
        if not any(new.values()) and all(abs(pr[B] - th[B][0]) < 1 for B in BB): each *= 1.5; print('no new plan', flush=True)
    [q.put(None) for q in qi.values()]; print('END best %.2f gap %.2f' % (best[0], U - best[0]), flush=True)
if __name__ == '__main__': main()
