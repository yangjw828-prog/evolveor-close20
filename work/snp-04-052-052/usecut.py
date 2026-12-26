"""Rounding cuts on cumulative component usage: usage of the batches started up to a week <= lot * (largest number of lots that can have arrived)."""
from core import *
def info(c):
    """per bought component: lot, usage per batch by week, largest cumulative number of arrived lots, chains"""
    s = c.s; m = c.m; out = []; sup = {}
    for d, lo, tag in c.cuts:
        k, t = map(int, tag[3:].split(',')); sup[k, t] = -lo
    for kw, ch in enumerate(s.chains):
        if s.kind[kw] != 'WH': continue
        S_ = {}; ks = None
        for t, i in enumerate(ch):
            for j, v in s.rows[i]:
                if m.isint[j]:
                    S_[t] = j; lot = v
                    for i2, v2 in m.col[j]:
                        if i2 in s.chain and s.kind[s.chain[i2]] == 'SUP': ks = s.chain[i2]; assert s.t[i2] == t and v2 == -v
        kb, lag = collections.Counter((s.chain[i2], s.t[i2] - t) for t, i in enumerate(ch) for j, v in s.rows[i] if v == -1 and not m.isint[j] for i2, _ in m.col[j] if i2 in s.chain and s.kind[s.chain[i2]] == 'BOM').most_common(1)[0][0]
        P_ = {t: j for t, i in enumerate(s.chains[ks]) for j, v in s.rows[i] if m.isint[j] and v > 0}; use = collections.defaultdict(list)
        for t, i in enumerate(s.chains[kb]):
            assert m.lo[i] == 0 == m.hi[i]
            for j, v in s.rows[i]:
                if m.isint[j]: use[t].append((j, -v))
        # cumulative shipments <= floor(opening) + purchases (supplier cut) and <= upper bounds; earliest shipping is best
        N = {}; cum = 0; first = F(0)
        for t in range(52):
            for j, v in s.rows[s.chains[ks][t]]:
                if v > 0 and not m.isint[j] and len([1 for i2, _ in m.col[j] if i2 in s.chain and s.chain[i2] == ks]) == 1: first += v * m.ub[j] / lot     # opening orders
            cum = min(cum + (m.ub[S_[t]] if t in S_ else 0), math.floor(first) + sum(m.ub[P_[q]] for q in P_ if q <= t))
            if (ks, t) in sup: assert sup[ks, t] == math.floor(first), (ks, t, sup[ks, t], first)
            else: assert first.denominator == 1, (ks, t, first)
            N[t + lag] = cum
        out.append(dict(kw=kw, kb=kb, ks=ks, lot=lot, lag=lag, use=use, N=N, sup={t: sup[k, t] for k, t in sup if k == ks}))
    return out
def cuts(c, weeks=range(2, 20), z=None, tol=1e-4):
    """Chvatal-Gomory rows  sum floor(use/g) x <= floor(lot N/g)  as '>=' rows, for divisors g built from the usages"""
    out = []
    for r in info(c):
        vals = sorted({v for q in r['use'].values() for _, v in q}); D = math.lcm(*[v.denominator for v in vals]); g0 = F(math.gcd(*[int(v * D) for v in vals]), D)
        divs = {g0} | {v / q for v in vals for q in range(1, 9)} | {(a_ - b_) for a_ in vals for b_ in vals if a_ > b_}
        for t in weeks:
            rhs = r['lot'] * r['N'].get(t, 0)
            for g in sorted(divs):
                cf = {v: math.floor(v / g) for v in vals}; b = math.floor(rhs / g)
                if all(cf[v] * rhs <= v * b for v in vals): continue               # not stronger than the sum of rows in any coefficient
                d = {j: F(-cf[v]) for w in r['use'] if w <= t for j, v in r['use'][w] if cf[v]}
                if not d: continue
                out.append((d, F(-b), 'U%d,%d,%s' % (r['kb'], t, g)))
    if z is not None: out = [q for q in out if float(q[1]) - sum(float(v) * z[j] for j, v in q[0].items()) > tol]
    return out
def separate(c, log=True):
    """add violated usage cuts and line hull facets to c.active until none is left (aggregated LP)"""
    import agg
    A = agg.build(c, all_ind=True, verbose=False); g = highs(A.m, threads=1); g.setOptionValue('output_flag', False); c.add(g, [agg.cut(A, q) for q in c.active]); g.run(); o0 = g.getInfo().objective_function_value; have = set(); P = c.mat(); used = np.zeros(len(c.pool), bool); added = []
    for it in range(15):
        z = np.zeros(c.s.n); z[A.old] = np.array(g.getSolution().col_value)[:len(A.old)]; new = [q for q in cuts(c, z=z) if q[2] not in have]; v = c.plo - P @ z; hp = np.flatnonzero((v > 1e-6 * c.psc) & ~used); used[hp] = True
        if not new and not len(hp): break
        have |= {q[2] for q in new}; add = new + [c.pool[k] for k in hp]; c.add(g, [agg.cut(A, q) for q in add]); g.run(); y = np.array(g.getSolution().row_dual)[-len(add):]; added += add
    y = np.array(g.getSolution().row_dual)[-len(added):] if added else []; keep = [q for q, v in zip(added, y) if abs(v) > 1e-9]; c.active = c.active + keep
    if log: print('usage cuts: LP %.2f -> %.2f, kept %d of %d' % (o0, g.getInfo().objective_function_value, len(keep), len(added)), [q[2] for q in keep if q[2][0] == 'U'], flush=True)
