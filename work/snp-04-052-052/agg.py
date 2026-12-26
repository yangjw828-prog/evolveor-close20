"""Aggregate the customer side: exact relaxation of the original model with a few thousand continuous columns.

For one product, a demand d of one customer may be served in up to 4 weeks (delay cost 0/100/200/300) with at most
`cap` units sold per week, the rest is lost (10000). Shipping and selling cost the same for all customers. Customers whose
demands never share a sales week are summed; the sum of the polymatroids {x(S) <= min(d, cap*|S|)} is the polymatroid
with the summed rank function, so the aggregation loses nothing for them. The others keep their own sales caps.
"""
from core import *
class Agg: pass
def build(c, keep_overlap=True, verbose=True, all_ind=False, fixed=None):
    s, m = c.s, c.m; dropr = set(); dropc = set(); groups = {}; ind = []; opt = {}; cm = []; stat = collections.Counter()
    for k, ch in enumerate(s.chains):
        if s.kind[k] != 'CUST': continue
        ship = {}; dc = None
        for t, i in enumerate(ch):
            for j, v in s.rows[i]:
                for i2, _ in m.col[j]:
                    if i2 != i and i2 in s.chain and s.kind[s.chain[i2]] == 'DC': ship[t] = (j, i2); dc = s.chain[i2]
        if dc is None: continue                               # component warehouses stay
        lags = {t - s.t[i2] for t, (j, i2) in ship.items()}; assert len(lags) == 1; lag = lags.pop(); stat['lag%d' % lag] += 1
        demands = collections.defaultdict(list); caps = {}
        for t, i in enumerate(ch):
            dropr.add(i)
            for j, v in s.rows[i]:
                dropc.add(j)
                for i2, a2 in m.col[j]:
                    if i2 in s.chain: continue
                    dropr.add(i2); caps[t] = (m.ub[j], m.cost[j])      # sales column
                    for p, v2 in s.rows[i2]:
                        if p == j: continue
                        dropc.add(p)
                        for i3, _ in m.col[p]:
                            if i3 != i2: demands[i3].append((t, m.cost[p], p))
        used = collections.Counter(t for d in demands.values() for t, _, _ in d); over = any(v > 1 and caps[t][0] is not None for t, v in used.items())
        zero = []; split = {}
        for t, i in enumerate(ch):
            for j, v in s.rows[i]:
                for i2, a2 in m.col[j]:
                    if i2 not in s.chain: split[t] = i2
        cm.append(dict(k=k, rows=ch, ship={t: q[1] for t, q in ship.items()}, lag=lag, split=split, zero=zero, dem=list(demands)))
        for i3, parts in demands.items():
            dropr.add(i3); d = m.lo[i3]; assert m.hi[i3] == d
            pset = {p for _, _, p in parts}; lost = []
            for j, _ in s.rows[i3]:
                if j in pset: continue
                dropc.add(j); oth = [i for i, _ in m.col[j] if i != i3]
                if not oth: lost.append(j)
                else:                                  # served in a week without a sales column: the split row forces it to zero
                    assert len(oth) == 1 and all(v < 0 for _, v in s.rows[oth[0]]) and m.lo[oth[0]] == m.hi[oth[0]] == 0; dropr.add(oth[0]); zero.append(oth[0])
            lc = m.cost[lost[0]]
            reach = tuple(sorted((s.t[ship[t][1]], cp + caps[t][1] + m.cost[ship[t][0]]) for t, cp, _ in parts if t in ship)); capv = {caps[t][0] for t, _, _ in parts}
            assert len(lost) == 1 and len(capv) == 1; capv = capv.pop(); stat['demands'] += 1; stat['d>cap'] += d > capv; stat['d>2cap'] += d > 2 * capv
            opt[i3] = (k, lag, [p for _, _, p in sorted((s.t[ship[t][1]], cp + caps[t][1] + m.cost[ship[t][0]], p) for t, cp, p in parts if t in ship)] if False else [p for (_, _), p in sorted(((s.t[ship[t][1]], cp + caps[t][1] + m.cost[ship[t][0]]), p) for t, cp, p in parts if t in ship)], lost[0], [(t, p) for t, _, p in parts])
            if all_ind or (over and keep_overlap): ind.append((dc, k, reach, d, lc, capv, i3)); stat['overlap demands'] += 1
            else: groups.setdefault((dc, reach, lc), []).append((d, capv))
    A_fix = []
    if fixed is not None:
        A_fix = [(ind[g], al) for g, al in sorted(fixed.items())]; ind = [x for g, x in enumerate(ind) if g not in fixed]
    # any other rows/cols that only see dropped columns
    volume = [i for i in range(s.M) if i not in dropr and i not in s.chain and len(s.rows[i]) > 10 and not any(m.isint[j] for j, _ in s.rows[i])]
    dropr |= set(volume)
    A = Agg(); mm = mps.Model(); A.m = mm; A.old = [j for j in range(s.n) if j not in dropc and (any(i not in dropr for i, _ in m.col[j]) or m.cost[j])]; A.new = {j: q for q, j in enumerate(A.old)}
    A.rows = [i for i in range(s.M) if i not in dropr]; rn = {i: q for q, i in enumerate(A.rows)}
    mm.rname = [m.rname[i] for i in A.rows]; mm.lo = [m.lo[i] for i in A.rows]; mm.hi = [m.hi[i] for i in A.rows]; mm.offset = m.offset
    for j in A.old: mm.cname.append(m.cname[j]); mm.lb.append(m.lb[j]); mm.ub.append(m.ub[j]); mm.isint.append(m.isint[j]); mm.cost.append(m.cost[j]); mm.col.append([(rn[i], v) for i, v in m.col[j] if i in rn])
    def col(name, cost, ent, ub=None): mm.cname.append(name); mm.lb.append(F(0)); mm.ub.append(ub); mm.isint.append(False); mm.cost.append(cost); mm.col.append(ent); return len(mm.cname) - 1
    def row(name, lo, hi): mm.rname.append(name); mm.lo.append(lo); mm.hi.append(hi); return len(mm.rname) - 1
    A.groups = groups; A.ind = ind; A.opt = opt; A.ocol = {}; A.const = {}; A.cm = cm; A.capr = {}
    for g, ((dc, reach, lc), ds) in enumerate(sorted(groups.items())):
        tot = sum(d for d, _ in ds); r = row('G%d' % g, tot, tot); ents = [[(rn[s.chains[dc][t]], F(-1)), (r, F(1))] for t, _ in reach]
        for size in range(1, len(reach)):
            rk = sum(min(d, cp * size) for d, cp in ds)
            if rk < tot:
                for S_ in itertools.combinations(range(len(reach)), size):
                    if size == 1: continue
                    q = row('G%dS%s' % (g, ''.join(map(str, S_))), None, rk)
                    for z in S_: ents[z].append((q, F(1)))
        cap1 = sum(min(d, cp) for d, cp in ds)
        for z, (t, cst) in enumerate(reach): col('g%d_%d' % (g, z), cst, ents[z], cap1)
        col('l%d' % g, lc, [(r, F(1))], tot)
    capr = A.capr; A.fix = A_fix
    for (dc, k, reach, d, lc, cp, i3), al in A_fix:           # demand served as in the root solution: constants in the depot rows
        for z, amt in al: q = rn[s.chains[dc][reach[z][0]]]; mm.lo[q] += amt; mm.hi[q] += amt; mm.offset += amt * reach[z][1]; A.const[opt[i3][2][z]] = amt
    for g, (dc, k, reach, d, lc, cp, i3) in enumerate(ind):
        r = row('I%d' % g, d, d)
        for z, (t, cst) in enumerate(reach):
            if (k, t) not in capr: capr[k, t] = row('Q%d_%d' % (k, t), None, cp)
            A.ocol[opt[i3][2][z]] = col('i%d_%d' % (g, z), cst, [(rn[s.chains[dc][t]], F(-1)), (r, F(1)), (capr[k, t], F(1))], d)
        A.ocol[opt[i3][3]] = col('j%d' % g, lc, [(r, F(1))], d)
    mm.cid = {v: q for q, v in enumerate(mm.cname)}; mm.rid = {v: q for q, v in enumerate(mm.rname)}
    if verbose: print('agg stats', dict(stat), 'groups', len(groups), 'individual', len(ind), 'dropped volume rows', len(volume), 'model', len(mm.cname), 'cols', len(mm.rname), 'rows', sum(map(len, mm.col)), 'nnz', flush=True)
    return A
def cut(A, c):
    """row over original columns -> row over the aggregated columns (options without shipping are zero, fixed demands are constants)"""
    d = {}; lo = c[1]
    for j, v in c[0].items():
        q = A.new.get(j, A.ocol.get(j))
        if q is not None: d[q] = d.get(q, 0) + v
        elif j in A.const: lo -= v * A.const[j]
    return d, lo, c[2]
if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
    c = Core(a.model); t0 = time.time(); h = c.root(); print('full root', h.getInfo().objective_function_value, '%.1fs' % (time.time() - t0), flush=True)
    for keep in (True, False):
        A = build(c, keep); cs = [cut(A, q) for q in c.active]; g = highs(A.m); g.setOptionValue('output_flag', False); c.add(g, cs); t0 = time.time(); g.run()
        print('aggregated LP keep=%s' % keep, g.getInfo().objective_function_value, '%.2fs' % (time.time() - t0), g.getInfo().simplex_iteration_count, flush=True)
    X = np.array([float(v) for v in c.sol()])
    A = build(c, True); g = highs(A.m, relax=False); c.add(g, [cut(A, q) for q in c.active])
    ints = [q for q, j in enumerate(A.old) if A.m.isint[q]]; v = np.array([X[A.old[q]] for q in ints]); g.setOptionValue('output_flag', False); g.changeColsBounds(len(ints), np.array(ints, dtype=np.int32), v, v); g.run(); print('aggregated value at incumbent integers', g.getInfo().objective_function_value)
    g = highs(A.m, relax=False); c.add(g, [cut(A, q) for q in c.active]); g.setOptionValue('time_limit', 60 * (a.minutes - 1)); g.setOptionValue('mip_rel_gap', 1e-7); g.run(); print('agg MIP dual', g.getInfo().mip_dual_bound, 'primal', g.getInfo().objective_function_value)
    z = np.array(g.getSolution().col_value); x = np.zeros(c.s.n); x[A.old] = z[:len(A.old)]; r = c.exact(x)
    if r: import exactfix; exactfix.write(c, r[1], 'out/best.sol')
