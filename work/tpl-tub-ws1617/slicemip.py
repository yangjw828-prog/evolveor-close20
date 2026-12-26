"""Slice with fixed counts and rooms: reduced-cost fixing over the exact component schedules, then the remaining integer program."""
import sys, os, time, argparse, numpy as np, scipy.sparse as sp
import core, comps, cgfix, blocks
inf = float('inf')
def fixcols(C, K, A, b, sg, p, ub, other, cut, lim=None):
    """columns of x and a that occur in some point of value <= cut"""
    xa = np.isin(C.typ, list('xac')); c = np.where(xa, C.cost, 0) - (sp.diags(sg) @ A).T @ p; v, pick, ex = K.ev(c, ub); L = float(v.sum() + b @ p + other); e, ok = K.excess(c, ub, v, cut - L, lim=lim); return L, v, e, ok, c
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float, default=9); ap.add_argument('--resume'); ap.add_argument('--cg', default='out/cg.npz'); ap.add_argument('--cut', type=float, default=121063); a = ap.parse_args(); t0 = time.time(); say = lambda *z: print('%6.1fs' % (time.time() - t0), *z, flush=True)
    C = core.slim(core.strengthen(core.get(a.model))); K = comps.Comps(C, 20000); lb, ub = cgfix.fixed(C); R, A, lo, hi = cgfix.rows(C); sg = np.array([1. if l > -inf else -1. for l in lo]); b = sg * np.where(sg > 0, lo, hi); p = np.load(a.cg)['p']; other = C.U - C.cost @ (C.inc * np.isin(C.typ, list('xacd')))
    L, v, e, ok, c = fixcols(C, K, A, b, sg, p, ub, other, a.cut + 1e-6, 2000); xa = np.isin(C.typ, ['x', 'a']); say('bound', L, 'comps not exact', (ok == 0).sum(), 'x+a alive', int((np.isfinite(e) & xa).sum()), 'of', int((xa & (ub > 0)).sum())); bad = xa & (C.inc > 0) & ~np.isfinite(e); say('incumbent columns removed', bad.sum())
    alive = np.isfinite(e); q = np.array([sum(alive[j] for j in K.xcol[i]) + alive[K.ka[i]] for i in range(len(K.sv))]); say('items with one option', (q == 1).sum(), 'more', (q > 1).sum(), 'components open', len({K.comp[K.sv[i][0]] for i in np.flatnonzero(q > 1)}))
    # an option costing exactly the minimum with no priced row at all is dominated only inside its component: leave to the solver
    ub2 = ub.copy(); ub2[xa & ~alive] = 0; lb2 = lb.copy()
    for i in np.flatnonzero(q == 1): j = next((j for j in K.xcol[i] if alive[j]), K.ka[i]); lb2[j] = 1
    free, need, M, l, h, bad = blocks.reduce(C.M, C.lo, C.hi, lb2, ub2); say('reduced', len(free), 'columns', len(need), 'rows', bad); const = float(C.cost @ np.where(lb2 < ub2, 0, lb2)); H = blocks.passlp(M[need], C.cost[free], l[need], h[need], lb2[free], ub2[free], C.isint[free], time_limit=a.minutes * 60 - (time.time() - t0), mip_abs_gap=.9, mip_rel_gap=0.); H.setOptionValue('output_flag', True); H.setOptionValue('threads', os.cpu_count()); print('const', const); H.run(); I = H.getInfo(); say('slice', I.mip_dual_bound + const, I.objective_function_value + const, H.getModelStatus())
