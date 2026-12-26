"""MIP on the strengthened aggregated model with tutorial counts (n) or counts and rooms (nw) fixed as in the incumbent, run to optimality."""
import sys, os, time, json, argparse, numpy as np, scipy.sparse as sp, highspy
import core, blocks
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--fix', default='nw'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--opt', default=''); a = ap.parse_args(); t0 = time.time()
say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
C = core.slim(core.strengthen(core.get(a.model))); lb, ub = C.lb.copy(), C.ub.copy(); k = np.zeros(C.n, bool)
if 'n' in a.fix: k |= C.typ == 'n'
if 'w' in a.fix: k |= C.typ == 'w'
lb[k] = ub[k] = C.inc[k]; L = C.links[C.typ[C.links[:, 0]] == 'x']; z = L[ub[L[:, 1]] == 0, 0]; ub[z] = 0
L = L[(ub[L[:, 0]] > 0) & (lb[L[:, 1]] < 1)]; q = len(L); M = C.M; lo, hi = C.lo, C.hi
if q: M = sp.vstack([M, sp.csr_matrix((np.r_[-np.ones(q), np.ones(q)], (np.r_[np.arange(q), np.arange(q)], np.r_[L[:, 0], L[:, 1]])), shape=(q, C.n))]).tocsr(); lo = np.r_[lo, np.zeros(q)]; hi = np.r_[hi, np.full(q, np.inf)]
free, need, R, lo, hi, bad = blocks.reduce(M, lo, hi, lb, ub); assert not bad; base = np.where(lb < ub, 0, lb); const = float(C.cost @ base)
say('cols', len(free), 'rows', len(need), 'links', q, 'const', const)
h = blocks.passlp(R[need], C.cost[free], lo[need], hi[need], lb[free], ub[free], C.isint[free], time_limit=max(60., a.minutes * 60 - (time.time() - t0) - 180), mip_rel_gap=0., mip_abs_gap=.99)
h.setOptionValue('threads', a.threads); h.setOptionValue('output_flag', True)
for o in a.opt.split():
    k, v = o.split('='); h.setOptionValue(k, type(h.getOptionValue(k)[1])(float(v)) if not isinstance(h.getOptionValue(k)[1], str) else v)
s = highspy.HighsSolution(); s.col_value = [float(t) for t in C.inc[free]]; h.setSolution(s)
def cb(e):
    x = np.array(e.data_out.mip_solution); v = float(C.cost[free] @ x) + const; say('IMPROVED', v)
    if v < C.U - .5: np.savez_compressed('out/better.npz', x=x, free=free, base=base, v=v)
h.cbMipImprovingSolution.subscribe(cb); h.run(); I = h.getInfo(); say('RESULT fix', a.fix, 'dual %.4f primal %.4f nodes %d' % (I.mip_dual_bound + const, I.objective_function_value + const, I.mip_node_count), h.getModelStatus())
