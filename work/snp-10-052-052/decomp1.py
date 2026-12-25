"""Structure of the block decomposition: relax raw-material balance and global rows, then price every block."""
import argparse, json, os, multiprocessing as mp
from common import *
def fullLP(q, fl):
    h = highs(fl.c, fl.lb, fl.ub, fl.A, fl.lo, fl.hi); h.run(); s = h.getSolution(); q.put((np.array(s.row_dual), np.array(s.col_value), h.getInfo().objective_function_value))
def solve(q):
    name, c, lb, ub, A, lo, hi, it, xinc, tl = q; t0 = time.time()
    h = highs(c, lb, ub, A, lo, hi, None, 0, threads=1); h.run(); z = h.getInfo().objective_function_value
    h = highs(c, lb, ub, A, lo, hi, it, 0, threads=1, time_limit=tl, mip_rel_gap=1e-9, mip_abs_gap=1.0); h.run(); i = h.getInfo()
    return name, A.shape, int(sum(it)), z, i.mip_dual_bound, i.objective_function_value, float(c @ xinc), time.time() - t0, np.array(h.getSolution().col_value)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--tl', type=float, default=240); a = a.parse_args(); t0 = time.time()
    m = mps.read(a.model); fl = Fl(m); n, k = fl.n, fl.k; R = fl.R
    xi = np.array([float(v) for v in check_primal.read_sol(m, a.model.replace('.mps.gz', '.sol.gz'))])
    nn = np.diff(R.indptr); pos = [i for i in range(k)]
    lot = [j for j in range(n) if m.isint[j] and len(m.col[j]) >= 7]          # production lots
    rawrow = {i for j in lot for i, v in m.col[j] if v < 0 and m.lo[i] == m.hi[i]}
    big = {i for i in range(k) if nn[i] > 100}; vol = {i for i in range(k) if m.hi[i] == 40000 and m.lo[i] is None}
    link = rawrow | big | vol; print('lots', len(lot), 'raw rows', len(rawrow), 'big', len(big), 'vol', len(vol), 'nnz big', sorted({int(nn[i]) for i in big}))
    # rows of a few lots
    for j in lot[600:600 + 208 * 7:208]: print(m.cname[j], [(m.rname[i], float(v), float(m.hi[i]) if m.hi[i] is not None else None) for i, v in m.col[j]])
    par = np.arange(n)
    def find(q):
        while par[q] != q: par[q] = par[par[q]]; q = par[q]
        return q
    for i in range(k):
        if i in link: continue
        js = R.indices[R.indptr[i]:R.indptr[i + 1]]
        for j in js[1:]:
            p, q = find(js[0]), find(j)
            if p != q: par[q] = p
    comp = collections.defaultdict(list)
    for j in range(n): comp[find(j)].append(j)
    L = sorted(comp.values(), key=len, reverse=True); print('components', len(L), [(len(c), int(fl.int[c].sum())) for c in L[:80]])
    Q = mp.Queue(); p0 = mp.Process(target=fullLP, args=(Q, fl)); p0.start(); y, x, z = Q.get(); p0.join()
    print('LP', z, time.time() - t0, flush=True); np.savez_compressed('out/lp.npz', x=x, y=y, inc=xi)
    lk = np.array(sorted(link)); yl = np.zeros(k); yl[lk] = y[lk]
    const = sum(yl[i] * (fl.lo[i] if yl[i] > 0 else fl.hi[i]) for i in lk if yl[i]); rc = fl.c - fl.A.T @ yl; keep = np.ones(k, bool); keep[lk] = False
    print('linking constant', const, 'inc slack cost on links', float(yl @ (fl.A @ xi)) - const)
    # global rows: how tight
    act = R @ xi; actl = R @ x
    for i in sorted(big | vol)[:12]: print(m.rname[i], fl.lo[i], fl.hi[i], 'act inc', act[i], 'lp', actl[i], 'dual', y[i])
    print('duals on big rows range', min(y[i] for i in big), max(y[i] for i in big), 'vol', min(y[i] for i in vol), max(y[i] for i in vol))
    qs = []; free = 0.0
    for ci, C in enumerate(L):
        C = np.array(sorted(C)); rr = np.unique(fl.A[:, C].indices); rr = rr[keep[rr]]
        if not len(rr) or not fl.int[C].any():
            v = sum(rc[j] * (fl.lb[j] if rc[j] > 0 else fl.ub[j]) for j in C if abs(rc[j]) > 1e-7); 
            if len(rr): 
                print('unexpected rows in continuous block', len(rr))
            free += v; continue
        qs.append(('B%d:%s' % (ci, m.cname[C[0]]), rc[C], fl.lb[C], fl.ub[C], fl.A[rr][:, C], fl.lo[rr], fl.hi[rr], fl.int[C], xi[C], a.tl))
    print('blocks', len(qs), 'free part', free, flush=True); tot = np.zeros(4)
    with mp.Pool(4) as P:
        for r in P.imap_unordered(solve, qs):
            tot += np.array(r[3:7]); print('%s shape %s int %d LP %.2f | LB +%.2f UB +%.2f INC +%.2f | %.0fs' % (r[0], r[1], r[2], r[3], r[4] - r[3], r[5] - r[3], r[6] - r[3], r[7]), flush=True)
    print('TOTAL LP %.3f LB %.3f UB %.3f INC %.3f' % tuple(tot + const + free + float(m.offset)))
