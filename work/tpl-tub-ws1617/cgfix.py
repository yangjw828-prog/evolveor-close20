"""Slice with fixed tutorial counts and rooms: column generation over exact schedules of student components.
min sum of schedule costs  s.t. capacity of every course slot, minimum period sizes, one schedule per component."""
import sys, os, time, json, argparse, numpy as np, scipy.sparse as sp, highspy
import core, comps, fast, cluster
inf = float('inf')
def fixed(C, kinds='nw'): lb, ub = C.lb.copy(), C.ub.copy(); k = np.isin(C.typ, list(kinds)); lb[k] = ub[k] = C.inc[k]; q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0; return lb, ub
def rows(C):
    """capacity and minimum rows with n, w at the incumbent: matrix on x (and d), right hand sides"""
    R = [i for i, n in enumerate(C.rn) if n[0] in ('cap', 'min')]; x = np.isin(C.typ, ['x']); M = C.M[R].tocsr(); base = np.where(np.isin(C.typ, ['n', 'w', 'b']), C.inc, 0); act = M @ base; A = (M @ sp.diags(x.astype(float))).tocsr(); return R, A, C.lo[R] - act, C.hi[R] - act
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float, default=9); ap.add_argument('--resume'); ap.add_argument('--start', default='best_n.npz'); ap.add_argument('--box', type=float, default=.5); a = ap.parse_args(); t0 = time.time(); say = lambda *z: print('%6.1fs' % (time.time() - t0), *z, flush=True)
    C = core.slim(core.strengthen(core.get(a.model))); K = comps.Comps(C, 20000); lb, ub = fixed(C); f = a.start if os.path.exists(a.start) else os.path.join(comps.HERE, a.start); say('ready')
    R, A, lo, hi = rows(C); kind = [C.rn[i][0] for i in R]; m = len(R); assert all((l == -inf) != (h == inf) or 1 for l, h in zip(lo, hi)); print('row sides', [(k, sum(1 for q, l, h in zip(kind, lo, hi) if q == k and l > -inf), sum(1 for q, l, h in zip(kind, lo, hi) if q == k and h < inf)) for k in ('cap', 'min')], 'coef', np.unique(A.data))
    sg = np.array([1. if l > -inf else -1. for l in lo]); rhs = np.where(sg > 0, lo, hi); AS = sp.diags(sg) @ A; b = sg * rhs      # AS x >= b, prices p >= 0 (min rows p <= 10)
    pm = np.array([10. if k == 'min' else 1e6 for k in kind]); other = C.U - C.cost @ (C.inc * np.isin(C.typ, list('xacd')))
    y, U = cluster.load_y(C, f); rc = C.cost - C.M.T @ y
    for h, u in U.items(): rc[C.scols[h]] -= u
    p = np.zeros(m); pos = {C.rn[i]: q for q, i in enumerate(R)}
    for v in C.vs:
        F = fast.FastCourse(C, v, lb, ub); l = F.leaves[0]; F.leaf(rc[C.cols[v]], l, tol=.02)
        for t, z in zip(F.D.ts, l.mu): p[pos['cap', v, t]] = z
        for P, z in zip(F.D.P, l.nu):
            if ('min', v, P) in pos: p[pos['min', v, P]] = z
    say('start prices', p.sum(), 'other cost', other)
    ATS = AS.T.tocsr(); xa = np.isin(C.typ, list('xac')); cache = {}; cols = []; ccost = []; ckey = []
    def oracle(p): c = np.where(xa, C.cost, 0) - ATS @ p; v, pick, ex = K.ev(c, ub); return v, pick, ex, float(v.sum() + b @ p + other)
    def add(k, J, V):
        key = (k, J.tobytes())
        if key in cache: return False
        cache[key] = len(cols); cols.append((J, V)); ccost.append(float(C.cost[J] @ V)); ckey.append(k); return True
    ic = np.flatnonzero((C.inc > 0) & xa); kof = {}
    for j in ic: n = C.cn[j]; kof.setdefault(K.comp[n[1]] if n[0] in 'xa' else K.uc[np.flatnonzero(K.ug == j)[0]], []).append(j)
    for k, J in kof.items(): J = np.array(J); add(k, J, C.inc[J])
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); nr = m + K.nc
    e = np.zeros(0, np.int32); h.addRows(nr, np.r_[b, np.ones(K.nc)], np.r_[np.full(m, inf), np.ones(K.nc)], 0, np.zeros(nr, np.int32), e, np.zeros(0))
    h.addCols(2 * m, np.zeros(2 * m), np.zeros(2 * m), np.full(2 * m, inf), 2 * m, np.arange(2 * m, dtype=np.int32), np.tile(np.arange(m, dtype=np.int32), 2), np.r_[np.ones(m), -np.ones(m)]); done = 0
    def push():
        global done
        new = range(done, len(cols)); st, ix, vl = [0], [], []
        for q in new:
            J, V = cols[q]; r = ATS[J].T @ V; nz = np.flatnonzero(r); ix += nz.tolist() + [m + ckey[q]]; vl += r[nz].tolist() + [1.]; st.append(len(ix))
        q = len(new); h.addCols(q, np.array(ccost[done:]), np.zeros(q), np.full(q, inf), len(ix), np.array(st[:-1], np.int32), np.array(ix, np.int32), np.array(vl)); done = len(cols)
    best = -inf; pc = p.copy(); D = a.box; v, pick, ex, f0 = oracle(p); best = f0; say('phi', f0, 'inexact', (ex == 0).sum(), [len(K.studs[k]) for k in np.flatnonzero(ex == 0)][:20])
    for k in range(K.nc):
        if ex[k]: add(k, *K.point(k, pick))
    it = 0
    while time.time() - t0 < a.minutes * 60:
        it += 1; push(); h.changeColsCost(2 * m, np.arange(2 * m, dtype=np.int32), np.r_[np.minimum(pc + D, pm), -np.maximum(pc - D, 0)]); t = time.time(); h.run(); s = h.getSolution(); d = np.array(s.row_dual); q = np.clip(d[:m], 0, pm); z = h.getInfo().objective_function_value + other; tl = time.time() - t; art = np.array(s.col_value)[:2 * m]; t = time.time(); v, pick, ex, ph = oracle(q); n = 0
        for k in range(K.nc):
            if ex[k] and v[k] < d[m + k] - 1e-7: n += add(k, *K.point(k, pick))
        good = ph > best + 1e-9; say('it', it, 'model %.4f phi %.4f best %.4f' % (z, ph, max(ph, best)), 'D %.3g' % D, 'new', n, 'cols', len(cols), 'art %.2f' % art.sum(), 'mip', K.nbad, 'inexact', int((ex == 0).sum()), 'lp %.1fs orc %.1fs' % (tl, time.time() - t))
        if good: best = ph; pc = q; D = min(D * 1.5, 50)
        elif ph < best - .3 * (z - best): D = max(D * .7, 1e-3)
        if z - best < 1e-3 and (np.abs(q - pc) >= D - 1e-9).sum() == 0 or z - best < 1e-4 and D > 1: break
        if z - best < 1e-3: D *= 3
    x = np.array(s.col_value)[2 * m:]; X = np.zeros(C.n)
    for q in np.flatnonzero(x > 1e-9): np.add.at(X, cols[q][0], x[q] * cols[q][1])
    fr = np.flatnonzero((np.abs(x - np.rint(x)) > 1e-6)); say('RESULT', best, 'fractional columns', len(fr), 'components', len({ckey[q] for q in fr}), 'sizes', sorted((len(K.studs[k]) for k in {ckey[q] for q in fr}), reverse=True)[:30]); os.makedirs('out', exist_ok=True); np.savez_compressed('out/cg.npz', X=X, p=pc, best=best)
