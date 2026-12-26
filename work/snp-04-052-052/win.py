"""One plant, a few weeks: minimum of the reduced costs of that window's columns over the original rows they touch, integers kept.
Every such minimum g is a valid inequality  sum(reduced cost * x) >= g ; windows with disjoint columns add up."""
import argparse
from blocks import *
class Win:
    def __init__(w, e, b):
        w.e = e; w.b = b; s = e.c.s; m = e.m; w.col = {}; prod = {}
        for q, k in enumerate(b.fg): prod[k] = q // 5
        dcs = [k for k in range(len(s.chains)) if s.kind[k] == 'DC']; w.chp = dict(prod)
        for k in prod:                                           # depot behind every plant product, customers behind every depot
            for i in s.chains[k]:
                for j, v in s.rows[i]:
                    for i2, _ in m.col[j]:
                        if i2 in s.chain and s.kind[s.chain[i2]] == 'DC': w.chp[s.chain[i2]] = prod[k]
        for k in dcs:
            for i in s.chains[k][:12]:
                for j, v in s.rows[i]:
                    for i2, _ in m.col[j]:
                        if i2 in s.chain and s.kind[s.chain[i2]] == 'CUST': w.chp[s.chain[i2]] = w.chp[k]
        for p in b.raw:
            for r in b.raw[p]: w.chp[r['kw']] = p; w.chp[r['kb']] = p
        print('chains per plant', collections.Counter(w.chp.values()))
        def week(j):
            c = [(s.t[i] + (2 if s.kind[s.chain[i]] == 'WH' else 0), w.chp[s.chain[i]]) for i, _ in m.col[j] if i in s.chain and s.chain[i] in w.chp]
            return min(c) if c else None
        rest = []
        for j in range(s.n):
            t = week(j)
            if t is not None: w.col[j] = t
            else: rest.append(j)
        for _ in range(4):                                       # columns of non-chain rows inherit the earliest week next to them
            new = {}
            for j in rest:
                if j in w.col: continue
                c = [w.col[q] for i, _ in m.col[j] if i not in s.chain and len(s.rows[i]) <= 8 for q, _ in s.rows[i] if q in w.col]
                if c: new[j] = min(c)
            w.col.update(new)
        w.by = collections.defaultdict(list)
        for j, (t, p) in w.col.items(): w.by[p, t].append(j)
        w.cutof = collections.defaultdict(list)
        for q in range(e.ncut):
            if e.ext[q][3] in ('H', 'V'): j = next(j for j in e.ext[q][0] if m.isint[j]); w.cutof[w.col[j]].append(q)
        w.allcut = collections.defaultdict(list)
    def model(w, p, t0, t1, d, tab, relax=False, eps=1e-7):
        e = w.e; b = w.b; s = e.c.s; m = e.m; own = [j for t in range(t0, t1) for j in w.by[p, t]]; W = set(own); rows = sorted({i for j in own for i, _ in m.col[j] if len(s.rows[i]) < 40}); cols = sorted({j for i in rows for j, _ in s.rows[i]} | W); rn = {i: q for q, i in enumerate(rows)}; cn = {j: q for q, j in enumerate(cols)}
        mm = mps.Model(); mm.rname = [m.rname[i] for i in rows]; mm.lo = [m.lo[i] for i in rows]; mm.hi = [m.hi[i] for i in rows]; mm.cname = [m.cname[j] for j in cols]; mm.lb = [m.lb[j] for j in cols]; mm.ub = [m.ub[j] for j in cols]; mm.isint = [m.isint[j] for j in cols]
        price = lambda j: F(max(0, int(d[j] * MU // (Q * e.DA))) if j not in b.blockcols else int(d[j] * MU // (Q * e.DA)), MU)
        mm.cost = [price(j) if j in W else F(0) for j in cols]; mm.col = [[(rn[i], v) for i, v in m.col[j] if i in rn] for j in cols]; mn = F(0)
        for t in range(t0, t1):
            for q in b.line[p, t]: mn += F(tab[q['ints']][0], MU)
        mm.offset = -mn; g = highs(mm, relax=relax, threads=1); g.setOptionValue('output_flag', False); cu = []
        for t in range(t0, t1):
            for q in b.line[p, t]: cu += e.c.hullcuts(q['ints'])
        e.c.add(g, [({cn[j]: v for j, v in c_[0].items()}, c_[1], c_[2]) for c_ in cu]); return g, mm, cols, cn, W
def job(a):
    p, t0, t1, tl = a; w, d, tab, X = job.ctx; g, mm, cols, cn, W = w.model(p, t0, t1, d, tab); u = float(mm.offset) + sum(float(mm.cost[q]) * float(X[j]) for q, j in enumerate(cols)); g.setOptionValue('time_limit', float(tl)); g.setOptionValue('mip_rel_gap', 1e-6); g.setOptionValue('mip_abs_gap', 0.1); t = time.time(); g.run(); i = g.getInfo()
    return p, t0, t1, u, i.objective_function_value, i.mip_dual_bound, i.mip_node_count, time.time() - t, len(cols), len(mm.rname), sum(mm.isint)
def fixbox(e, X, t0):
    own = {y: j for j, y in e.c.bin.items()}; return {int(j): (X[j], X[j]) for j in e.ints if e.c.tau.get(own.get(j, j), 99) < t0} if t0 > -5 else {}
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--fix', type=int, default=4); a.add_argument('--tl', type=float, default=150); a.add_argument('--jobs', default='24:26,24:28,24:32,34:40,10:14,14:20'); a.add_argument('--plants', default='0,1,2,3'); a = a.parse_args(); T0 = time.time()
    e = Engine(a.model); b = Blocks(e, False); X = e.c.sol(); w = Win(e, b); e.start(); box = fixbox(e, X, a.fix); st, v, z, y = e.solve(box); val, d = b.prices(y, box); tab = b.tables(d, box, 10 ** 15); base = val + F(sum(t[0] for t in tab.values()), MU); print('base', float(base), '%.0fs' % (time.time() - T0), flush=True)
    un = collections.Counter()
    for j in range(e.n):
        if j not in w.col and d[j] and X[j]: un[tuple(sorted({e.c.s.kind[e.c.s.chain[i]] if i in e.c.s.chain else 'n%d' % len(e.c.s.rows[i]) for i, _ in e.m.col[j]}))] += float(d[j] / (Q * e.DA)) * float(X[j])
    print('reduced cost outside the windows', un.most_common(8)); job.ctx = (w, d, tab, X); e.g = None
    jobs = [(p, *map(int, r.split(':')), a.tl) for r in a.jobs.split(',') for p in map(int, a.plants.split(','))]
    with mp.Pool(4) as P:
        for r in P.imap(job, jobs): print('plant %d weeks %d-%d  best solution pays %.1f  MIP %.1f  bound %.1f  nodes %d  %.0fs  (%d cols %d rows %d ints)' % (r[0], r[1], r[2] - 1, *r[3:]), flush=True)
    json.dump({'x': 1}, open('out/diag.json', 'w'))
import multiprocessing as mp
if __name__ == '__main__': main()
