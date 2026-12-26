"""Where is the gap? LPs and a MIP with all tutorial times fixed as in the incumbent."""
import sys, os, time, json, argparse, multiprocessing as mp, numpy as np, scipy.sparse as sp
import core, blocks
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--group', type=int, default=0); a = ap.parse_args(); t0 = time.time()
say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
C = core.get(a.model)
if a.group: core.strengthen(C); say('group columns', C.n, C.m)
def model(fixn, fixw):
    lb, ub = C.lb.copy(), C.ub.copy(); k = np.zeros(C.n, bool)
    if fixn: k |= C.typ == 'n'
    if fixw: k |= C.typ == 'w'
    lb[k] = ub[k] = C.inc[k]; L = C.links[C.typ[C.links[:, 0]] == 'x']; z = L[ub[L[:, 1]] == 0, 0]; ub[z] = 0
    L = L[(ub[L[:, 0]] > 0) & (lb[L[:, 1]] < 1)]; q = len(L); M = C.M; lo, hi = C.lo, C.hi
    if q: M = sp.vstack([M, sp.csr_matrix((np.r_[-np.ones(q), np.ones(q)], (np.r_[np.arange(q), np.arange(q)], np.r_[L[:, 0], L[:, 1]])), shape=(q, C.n))]).tocsr(); lo = np.r_[lo, np.zeros(q)]; hi = np.r_[hi, np.full(q, np.inf)]
    free, need, R, lo, hi, bad = blocks.reduce(M, lo, hi, lb, ub); assert not bad
    return free, need, R[need], lo[need], hi[need], lb[free], ub[free], float(C.cost @ np.where(lb < ub, 0, lb)), q
def job(name, fixn, fixw, mip):
    free, need, R, lo, hi, l, u, const, q = model(fixn, fixw); say(name, 'cols', len(free), 'rows', len(need), 'links', q); t = time.time()
    h = blocks.passlp(R, C.cost[free], lo, hi, l, u, C.isint[free] if mip else None, time_limit=max(60., a.minutes * 60 - (time.time() - t0) - 120))
    if mip: h.setOptionValue('output_flag', True); h.setOptionValue('mip_abs_gap', .99); h.setOptionValue('threads', 2); s = __import__('highspy').HighsSolution(); s.col_value = list(C.inc[free]); h.setSolution(s)
    else: h.setOptionValue('solver', 'ipm'); h.setOptionValue('run_crossover', 'off')
    h.run(); I = h.getInfo(); x = np.array(h.getSolution().col_value)
    if mip: say(name, 'MIP', I.mip_dual_bound + const, I.objective_function_value + const, h.getModelStatus()); np.savez_compressed('out/%s.npz' % name, x=x, free=free)
    else:
        f = np.abs(x - np.round(x)) > 1e-4; say(name, 'LP %.4f' % (I.objective_function_value + const), h.getModelStatus(), 'time %.0f' % (time.time() - t), 'fractional', {k: int((f & (C.typ[free] == k)).sum()) for k in 'xzawcndb'})
        y = np.zeros(C.m); d = np.array(h.getSolution().row_dual); k = need < C.m; y[need[k]] = d[k]; np.savez_compressed('out/%s.npz' % name, y=y, x=x, free=free)
ps = [mp.Process(target=job, args=z) for z in (('nw_lp', 1, 1, 0), ('n_lp', 1, 0, 0), ('full_lp', 0, 0, 0)) + ((('nw_mip', 1, 1, 1),) if not a.group else ())]
[p.start() for p in ps]; [p.join() for p in ps]
