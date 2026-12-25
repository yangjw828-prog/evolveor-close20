"""Cutting planes on the block decomposition.  Master = full LP; cuts = line-week hull facets and
priced block cuts  (c - lambda*A)_b x_b >= v_b(lambda), v_b from a MIP over the block.  Every master value is a (floating) lower bound."""
import argparse, json, pickle, multiprocessing as mp
from cells import *

def block_mip(q):
    b, tag, c, lb, ub, A, lo, hi, it, tl, sc = q; t0 = time.time()
    h = highs(c * sc, lb, ub, A, lo, hi, it, 0, threads=1, time_limit=tl, mip_rel_gap=0.0, mip_abs_gap=0.5 * sc, mip_feasibility_tolerance=1e-7, primal_feasibility_tolerance=1e-8)
    h.run(); i = h.getInfo(); sol = np.array(h.getSolution().col_value)
    return b, tag, i.mip_dual_bound / sc, i.objective_function_value / sc, sol, time.time() - t0

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float, default=60)
    a.add_argument('--resume'); a.add_argument('--ptl', type=float, default=120); a.add_argument('--every', type=int, default=8); a.add_argument('--final', type=float, default=0); a = a.parse_args(); t0 = time.time()
    m = mps.read(a.model); fl = Fl(m); st = S(m); n, k = fl.n, fl.k; print('cells', len(st.cells), 'raw', len(st.raw), 'big', len(st.big), time.time() - t0, flush=True)
    xi = np.array([float(v) for v in check_primal.read_sol(m, a.model.replace('.mps.gz', '.sol.gz'))])
    # blocks
    link = set(st.raw) | set(st.big) | set(st.vol); par = np.arange(n)
    def find(q):
        while par[q] != q: par[q] = par[par[q]]; q = par[q]
        return q
    for i in range(k):
        if i in link: continue
        r = st.rows[i]
        for j, _ in r[1:]:
            p, q = find(r[0][0]), find(j)
            if p != q: par[q] = p
    comp = collections.defaultdict(list)
    for j in range(n): comp[find(j)].append(j)
    keep = np.ones(k, bool); keep[list(link)] = False; lk = np.array(sorted(link)); lots = set(st.lot)
    B = []
    for C in sorted(comp.values(), key=len, reverse=True):
        C = np.array(sorted(C))
        if not fl.int[C].any(): continue
        rr = np.unique(fl.A[:, C].indices); rr = rr[keep[rr]]; pos = {j: q for q, j in enumerate(C)}
        A = fl.A[rr][:, C].tocsr(); lo, hi, lb, ub, it, nx = fl.lo[rr], fl.hi[rr], fl.lb[C], fl.ub[C], fl.int[C], 0
        prod = any(j in lots for j in C)
        if prod:                                                        # all hull facets of the block's cells
            er, ec, ev, el = [], [], [], []
            for ce in st.cells:
                if ce['js'][0] not in pos: continue
                key = st.cellkey(ce)
                for al, g in FAC(key):
                    r = len(el); el.append(float(g))
                    for j, v in zip(ce['js'], al): er.append(r); ec.append(pos[j]); ev.append(-float(v))
                    er.append(r); ec.append(pos[ce['o']]); ev.append(fl.c[ce['o']])
                    if ce['u'] is not None: er.append(r); ec.append(pos[ce['u']]); ev.append(fl.c[ce['u']])
            E = sp.csr_matrix((ev, (er, ec)), shape=(len(el), len(C))); A = sp.vstack([A, E]).tocsr(); lo = np.r_[lo, el]; hi = np.r_[hi, np.full(len(el), INF)]
        else:                                                           # cumulative integer net arrivals along each stock chain
            chain = [i for i in rr if m.lo[i] == m.hi[i] and any(not m.isint[j] and m.cost[j] == 10000 for j, _ in st.rows[i])]
            er, ec, ev = [], [], []
            for t, i in enumerate(chain):
                for t2 in range(t, len(chain)):
                    for j, v in st.rows[i]:
                        if m.isint[j]: er.append(t2); ec.append(pos[j]); ev.append(1.0 if v > 0 else -1.0)
            nx = len(chain); E = sp.csr_matrix((ev, (er, ec)), shape=(nx, len(C)))
            A = sp.bmat([[A, None], [E, -sp.identity(nx)]]).tocsr(); lo = np.r_[lo, np.zeros(nx)]; hi = np.r_[hi, np.zeros(nx)]
            lb = np.r_[lb, np.full(nx, -1e5)]; ub = np.r_[ub, np.full(nx, 1e5)]; it = np.r_[it, np.ones(nx, bool)]
        B.append(dict(C=C, A=A.tocsc(), lo=lo, hi=hi, lb=lb, ub=ub, it=it, nx=nx, prod=prod, name=m.cname[C[0]]))
    print('blocks', len(B), [(b['name'], len(b['C'])) for b in B[:3]], time.time() - t0, flush=True)
    pool = mp.get_context('spawn').Pool(4)
    cuts = []                                                           # (kind, info, cols, vals, rhs)
    if a.resume and os.path.exists('prev/cuts.pkl'): cuts = pickle.load(open('prev/cuts.pkl', 'rb')); print('resumed cuts', len(cuts))
    h = highs(fl.c, fl.lb, fl.ub, fl.A, fl.lo, fl.hi); seen = {c[1] for c in cuts if c[0] == 'cell'}
    def add(cs):
        if not cs: return
        idx = np.concatenate([c[2] for c in cs]).astype(np.int32); val = np.concatenate([c[3] for c in cs]); start = np.cumsum([0] + [len(c[2]) for c in cs])[:-1].astype(np.int32)
        h.addRows(len(cs), np.array([c[4] for c in cs]), np.full(len(cs), INF), len(idx), start, idx, val)
    add(cuts); hist = []
    def run():
        t = time.time(); h.run(); s = h.getSolution(); return np.array(s.col_value), np.array(s.row_dual), h.getInfo().objective_function_value, time.time() - t
    def cells(x):
        new = []
        for q, ce in enumerate(st.cells):
            zz = fl.c[ce['o']] * x[ce['o']] + (fl.c[ce['u']] * x[ce['u']] if ce['u'] is not None else 0)
            for f, (al, g) in enumerate(FAC(st.cellkey(ce))):
                v = float(g) + sum(float(w) * x[j] for w, j in zip(al, ce['js'])) - zz
                if v > 0.01 and (q, f) not in seen:
                    seen.add((q, f)); s = 1 / max(1.0, max(abs(float(w)) for w in al)); cols = list(ce['js']) + [ce['o']] + ([ce['u']] if ce['u'] is not None else [])
                    vals = [-float(w) for w in al] + [fl.c[ce['o']]] + ([fl.c[ce['u']]] if ce['u'] is not None else [])
                    new.append(('cell', (q, f), np.array(cols), np.array(vals) * s, float(g) * s))
        return new
    def price(y, x, sel, tl):
        yl = np.zeros(k); yl[lk] = y[lk]; rc = fl.c - fl.A.T @ yl; new = []; gain = tot = 0.0; qs = []
        for bi in sel:
            b = B[bi]; c = rc[b['C']].copy(); c[np.abs(c) < 1e-7] = 0; qs.append((bi, 0, np.r_[c, np.zeros(b['nx'])], b['lb'], b['ub'], b['A'], b['lo'], b['hi'], b['it'], tl, 0.01 if not b['prod'] else 0.1))
        out = []
        for bi, _, v, u, sol, tm in pool.imap_unordered(block_mip, qs):
            b = B[bi]; c = rc[b['C']].copy(); c[np.abs(c) < 1e-7] = 0; cur = float(c @ x[b['C']]); ic = float(c @ xi[b['C']]); out.append((v - cur, b['name'], cur, v, u, ic, tm)); tot += u - v
            if v > cur + 1: s = 1e-3; nz = np.flatnonzero(c); new.append(('block', (bi, yl[lk].copy() if False else None), b['C'][nz], c[nz] * s, (v - 0.5) * s)); gain += v - cur
        return new, gain, tot, out
    raws = [q for q, b in enumerate(B) if not b['prod']]; prods = [q for q, b in enumerate(B) if b['prod']]; big = lambda out: [(r[1], round(r[0]), round(r[4] - r[3]), round(r[5] - r[3]), round(r[6])) for r in sorted(out, reverse=True)[:8]]
    def save():
        pickle.dump(cuts, open('out/cuts.pkl', 'wb')); np.savez_compressed('out/state.npz', y=y[:k], x=x, link=lk)
    rnd = 0; x, y, z, tm = run(); last = 0
    while time.time() - t0 < (a.minutes - a.final) * 60:
        rnd += 1; new = cells(x); nc = len(new); g = tot = 0; out = []
        if nc < 300:
            nb, g, tot, out = price(y, x, raws, 60); new += nb
            if rnd - last >= a.every or g < 5000: 
                nb, g2, tot2, out2 = price(y, x, prods, a.ptl); new += nb; last = rnd; print('  PROD gain %.0f open %.0f' % (g2, tot2), big(out2), 'INC-LB all', round(sum(r[5] - r[3] for r in out2 + out)), flush=True)
                if g + g2 < 500 and not nc: save(); break
        add(new); cuts += new; x, y, z, tm = run(); hist.append(z)
        print('%5.0fs r%d LP %.1f (%.0fs) cells+%d rawgain %.0f' % (time.time() - t0, rnd, z, tm, nc, g), big(out)[:4], flush=True)
        if rnd % 5 == 0: save()
    save()
    if a.final:
        tl = a.final * 60 * 4 / max(1, len(prods)); nb, g, tot, out = price(y, x, prods, tl); print('FINAL PROD gain %.0f open %.0f' % (g, tot))
        for r in sorted(out, reverse=True): print(' ', r[1], 'gain %.1f ub-lb %.1f inc-lb %.1f t%.0f' % (r[0], r[4] - r[3], r[5] - r[3], r[6]))
        nb2, g2, tot2, out2 = price(y, x, raws, 300)
        for r in sorted(out2, reverse=True)[:12]: print('  raw', r[1], 'gain %.1f ub-lb %.1f inc-lb %.1f t%.0f' % (r[0], r[4] - r[3], r[5] - r[3], r[6]))
        print('LAGRANGIAN', z + g + g2, 'INC', float(fl.c @ xi)); cuts += nb + nb2; save()
    pool.terminate()
_f = {}
def FAC(key):
    if key not in _f: _f[key] = cell_facets(key)
    return _f[key]
if __name__ == '__main__': main()
