"""Improve the best solution: whole-horizon dynamic programme over one plant's cumulative batches, the other plants fixed.
Cost of a path = line costs + price of the lot remainders of every component (also the shared ones) + separable cost of finishing
products early or late, measured by perturbing the customer LP of that product one week at a time. The result is then evaluated exactly."""
import argparse, multiprocessing as mp
from blocks import *
import exactfix
GRID = [1, 2, 4, 8, 16]
class Demand:
    def __init__(q, e, b, p, k):
        m = e.m; s = e.c.s; ch = s.chains[b.fg[p * 5 + k]]; rows = set(ch); cols = set(); todo = list(ch)
        while todo:
            i = todo.pop()
            for j, _ in s.rows[i]:
                if m.isint[j] or j in cols: continue
                cols.add(j)
                for i2, _ in m.col[j]:
                    if i2 not in rows and (i2 in s.chain or len(s.rows[i2]) <= 10): rows.add(i2); todo.append(i2)
        q.rows = sorted(rows); q.cols = sorted(cols); rn = {i: z for z, i in enumerate(q.rows)}; mm = mps.Model(); mm.rname = [m.rname[i] for i in q.rows]; mm.lo = [m.lo[i] for i in q.rows]; mm.hi = [m.hi[i] for i in q.rows]; mm.offset = F(0)
        mm.cname = [m.cname[j] for j in q.cols]; mm.lb = [m.lb[j] for j in q.cols]; mm.ub = [m.ub[j] for j in q.cols]; mm.isint = [False] * len(q.cols); mm.cost = [m.cost[j] for j in q.cols]; mm.col = [[(rn[i], v) for i, v in m.col[j] if i in rn] for j in q.cols]
        q.g = highs(mm, threads=1); q.g.setOptionValue('output_flag', False); q.fr = [rn[i] for i in ch]; q.base = np.array([float(m.lo[i]) for i in ch]); q.size = float(next(v for j, v in s.rows[ch[5]] if m.isint[j]))
    def curve(q, prod):
        """prod: batches finished per week. V0, V(delta at week t only) - V0"""
        T = len(q.fr); r0 = q.base - q.size * prod
        for t in range(T): q.g.changeRowBounds(q.fr[t], r0[t], r0[t])
        q.g.run(); V0 = q.g.getInfo().objective_function_value; bas = q.g.getBasis(); out = np.zeros((T, 2 * len(GRID)))
        for t in range(T):
            for z, dl in enumerate([-x for x in GRID[::-1]] + GRID):
                q.g.changeRowBounds(q.fr[t], r0[t] - q.size * dl, r0[t] - q.size * dl)
                if t + 1 < T: q.g.changeRowBounds(q.fr[t + 1], r0[t + 1] + q.size * dl, r0[t + 1] + q.size * dl)
                q.g.setBasis(bas); q.g.run(); out[t, z] = q.g.getInfo().objective_function_value - V0 if q.g.getModelStatus() == MS.kOptimal else 1e9
            q.g.changeRowBounds(q.fr[t], r0[t], r0[t])
            if t + 1 < T: q.g.changeRowBounds(q.fr[t + 1], r0[t + 1], r0[t + 1])
        return V0, out
def curves(a):
    p, k, prod = a; c = curves.ctx; key = (p, k)
    if key not in c[2]: c[2][key] = Demand(c[0], c[1], p, k)
    return key, c[2][key].curve(prod)
class Prop:
    def __init__(z, e, b, X):
        z.e = e; z.b = b; m = e.m; s = e.c.s; z.raws = [(r, p) for p in b.raw for r in b.raw[p]] + [(r, -1) for r in b.shared]; z.lots = {}
        for r, p in z.raws:
            S_ = {}; B_ = {}
            for t, i in enumerate(s.chains[r['kw']]):
                for j, v in s.rows[i]:
                    if m.isint[j]:
                        S_[t] = j; i2 = next(i2 for i2, _ in m.col[j] if i2 in s.chain and s.kind[s.chain[i2]] == 'SUP'); B_[t] = next((q for q, v2 in s.rows[i2] if v2 > 0 and m.isint[q]), None)
            z.lots[r['kw']] = (S_, B_)
        print('minimum shipment', collections.Counter((e.c.minlot(j) or (0, 0))[1] for S_, _ in z.lots.values() for j in S_.values()), 'minimum purchase', collections.Counter((e.c.minlot(j) or (0, 0))[1] for _, B_ in z.lots.values() for j in B_.values() if j is not None))
        z.batch = collections.defaultdict(list)
        for j, (p, k) in b.pk.items(): z.batch[p, k, b.bw[j]].append(j)
    def cum(z, X):
        a = np.zeros((4, 5, 52), np.int64)
        for (p, k, w), js in z.batch.items(): a[p, k, w] = sum(int(X[j]) for j in js)
        return a
    def complete(z, X, new):
        """new batches -> all component decisions from a small integer model with the batches fixed"""
        e = z.e; m = e.m; s = e.c.s
        if not hasattr(z, 'sub'):
            rows = {i for k, ch in enumerate(s.chains) if s.kind[k] in ('SUP', 'WH', 'BOM') for i in ch}; cols = {j for i in rows for j, _ in s.rows[i] if j not in z.b.pk}
            for _ in range(2):
                for j in list(cols):
                    for i, _ in m.col[j]:
                        if i not in s.chain and len(s.rows[i]) <= 10: rows.add(i); cols |= {q for q, _ in s.rows[i] if q not in z.b.pk}
            rl = sorted(rows); cl = sorted(cols); rn = {i: q for q, i in enumerate(rl)}; mm = mps.Model(); mm.rname = [m.rname[i] for i in rl]; mm.lo = [m.lo[i] for i in rl]; mm.hi = [m.hi[i] for i in rl]; mm.offset = F(0); mm.cname = [m.cname[j] for j in cl]; mm.lb = [m.lb[j] for j in cl]; mm.ub = [m.ub[j] for j in cl]; mm.isint = [m.isint[j] for j in cl]; mm.cost = [m.cost[j] for j in cl]; mm.col = [[(rn[i], v) for i, v in m.col[j] if i in rn] for j in cl]
            g = highs(mm, relax=False, threads=1); g.setOptionValue('output_flag', False); g.setOptionValue('mip_rel_gap', 1e-9); g.setOptionValue('mip_abs_gap', 1.0); g.setOptionValue('time_limit', 40.0); z.sub = (g, rl, cl, rn, mm); print('component model', len(rl), 'rows', len(cl), 'cols', sum(mm.isint), 'ints', flush=True)
        g, rl, cl, rn, mm = z.sub; x = list(X); sh = np.zeros(len(rl))
        for j, v in new.items(): x[j] = F(v)
        for j in z.b.pk:
            if x[j]:
                for i, v in m.col[j]:
                    if i in rn: sh[rn[i]] += float(v * x[j])
        lo = np.array([-INF if v is None else float(v) for v in mm.lo]) - sh; hi = np.array([INF if v is None else float(v) for v in mm.hi]) - sh
        for i in range(len(rl)): g.changeRowBounds(i, lo[i], hi[i])
        t = time.time(); g.run(); inf_ = g.getInfo(); z.why = (str(g.getModelStatus()), round(inf_.objective_function_value, 2), round(inf_.mip_dual_bound, 2), round(time.time() - t, 1))
        if inf_.primal_solution_status != 2: return None
        v = np.array(g.getSolution().col_value)
        for q, j in enumerate(cl):
            if m.isint[j]: x[j] = F(int(round(v[q])))
        return x
    def complete_late(z, X, new):
        """keep every early lot; from the first changed week on, cumulative shipped lots = smallest cover of the cumulative usage"""
        x = list(X); w0 = 99
        for j, v in new.items():
            if x[j] != v: x[j] = F(v); w0 = min(w0, z.b.bw[j])
        cu = np.cumsum(z.cum(x), 2); co = np.cumsum(z.cum(X), 2)
        for r, _ in z.raws:
            S_, B_ = z.lots[r['kw']]; N = No = 0; ts = sorted(S_)
            for t in ts:
                so = int(X[S_[t]]); No += so; w = min(51, t + 2)
                if w < w0: N = No; continue
                u = sum(a * int(cu[p, k, w]) for (p, k), a in r['use'].items()); uo = sum(a * int(co[p, k, w]) for (p, k), a in r['use'].items()); J = r['weeks'][w]['J0']
                need = math.ceil((u - J) / r['lot']); old = math.ceil((uo - J) / r['lot']); goal = No if u == uo else need + (No - old if N == No and No - so > old else 0)
                q = max(0, goal - N); arr = so - (int(X[B_[t]]) if B_[t] is not None else 0)
                if B_[t] is None and q != so: z.why = ('no purchase', r['kw'], t); return None
                if B_[t] is not None:
                    while not ((q == 0 or q >= 2) and (q - arr == 0 or q - arr >= 2)): q += 1
                    x[S_[t]] = F(q); x[B_[t]] = F(q - arr)
                N += q
                if N < need: z.why = ('short', r['kw'], t); return None
        z.why = 'late'; return x
    def complete_rule(z, X, new):
        """new batches -> component lots by the smallest cumulative number of lots, purchases follow"""
        x = list(X)
        for j, v in new.items(): x[j] = F(v)
        old = np.cumsum(z.cum(X), 2); cu = np.cumsum(z.cum(x), 2)
        for r, _ in z.raws:
            S_, B_ = z.lots[r['kw']]; N = 0; need = {}
            for t in S_: w = min(51, t + 2); u = sum(a * int(cu[p, k, w]) for (p, k), a in r['use'].items()); need[t] = math.ceil((u - r['weeks'][w]['J0']) / r['lot'])
            ts = sorted(S_)
            for n_, t in enumerate(ts):
                so = int(X[S_[t]])
                if B_[t] is None:                                  # only opening orders can be shipped: keep them
                    N += so
                    if N < need[t]: z.why = ('opening', r['kw'], t, N, need[t], [(q, int(X[S_[q]]), B_[q] is not None, need[q]) for q in ts[:6]]); return None
                    continue
                target = need[t]; later = 0
                for t2 in ts[n_ + 1:]:                             # weeks without a purchase must be covered in advance
                    if B_[t2] is not None: break
                    later += int(X[S_[t2]]); target = max(target, need[t2] - later)
                arr = so - int(X[B_[t]]); q = max(target - N, 0, arr); ok = lambda v: v == 0 or v >= 2
                while not (ok(q) and ok(q - arr)): q += 1
                x[S_[t]] = F(q); x[B_[t]] = F(q - arr); N += q
        return x
    def dp(z, p, dims, X, y, d, tab, V, t0, R, cap):
        """dims: product indices of the three state directions (None = unused)"""
        e = z.e; b = z.b; T = b.T; c = z.cum(X); cu = np.cumsum(c, 2); wk = [0]; kind = []; off = [0]; da = []; db = []; cost = []; st = []; inc = 0
        for w in range(T):
            for q in b.line[p, w]:
                if q['prods'][0] not in dims: continue
                _, pts, cs = tab[q['ints']]; x0 = [int(X[j]) for j in q['ints']]; at = np.ones(len(cs), bool)
                for u, v in zip(pts, x0): at &= u == v
                i0 = np.flatnonzero(at); assert len(i0); i0 = int(i0[0]); inc += int(cs[i0]); keep = np.array([i0]) if w < t0 else np.flatnonzero((cs <= cap * MU) | at); st.append((q, [u[keep] for u in pts], w)); kind.append(0 if len(pts) == 2 else 1); da.append(pts[0][keep] - x0[0]); db.append(pts[1][keep] - x0[1] if len(pts) == 2 else 0 * keep); cost.append(cs[keep]); off.append(off[-1] + len(keep))
            wk.append(len(kind))
        raws = [r for r, pp in z.raws if pp in (p, -1) and any(r['use'].get((p, k)) for k in dims if k is not None)]; nr = len(raws); s = np.zeros((T, nr), np.int64); base = np.zeros((T, nr), np.int64); phi = np.zeros((T, nr), np.int64); room = np.full((T, nr), BIG, np.int64); lots = []; coef = []
        for i, r in enumerate(raws):
            sc = math.lcm(*[v.denominator for v in r['use'].values()], *[x['J0'].denominator for x in r['weeks']]); assert sc < 1000; lots.append(int(r['lot'] * sc)); coef.append([int(r['use'].get((p, k), F(0)) * sc) if k is not None else 0 for k in dims])
            for w in range(T):
                x = r['weeks'][w]; us = sum(a * int(cu[pp, k, w]) for (pp, k), a in r['use'].items()); base[w, i] = int((x['J0'] - us) * sc); s[w, i] = max(0, min(int(d[j] * MU // (Q * e.DA)) for j in x['st'])) // sc if x['st'] else 0
                if x['nmax'] is not None: room[w, i] = int((x['J0'] + r['lot'] * x['nmax'] - us) * sc)
                inc += int(s[w, i]) * int(base[w, i] % lots[i])
        n = [2 * r_ + 1 for r_ in R]; dc = np.zeros((T, sum(n)), np.int64); o = 0
        for z_, k in enumerate(dims):
            if k is not None:
                _, out = V[p, k]; xs = np.array([-x for x in GRID[::-1]] + [0] + GRID, float); yy = [int(y[i]) / Q for i in e.c.s.chains[b.fg[p * 5 + k]]] + [0.0]; sz = float(next(v for j, v in e.c.s.rows[e.c.s.chains[b.fg[p * 5 + k]][5]] if e.m.isint[j]))
                for w in range(T):
                    f = np.insert(out[w], len(GRID), 0.0) + sz * xs * (yy[w] - yy[w + 1]); dv = np.arange(-R[z_], R[z_] + 1); v = np.interp(dv, xs, f); lo_ = dv < xs[0]; hi_ = dv > xs[-1]; v[lo_] = f[0] + (dv[lo_] - xs[0]) * (f[1] - f[0]) / (xs[1] - xs[0]); v[hi_] = f[-1] + (dv[hi_] - xs[-1]) * (f[-1] - f[-2]) / (xs[-1] - xs[-2]); dc[w, o:o + n[z_]] = np.clip(v, -1e8, 1e8) * MU
            o += n[z_]
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p); I32 = lambda x: np.ascontiguousarray(np.array(x, np.int32)); I64 = lambda x: np.ascontiguousarray(np.array(x, np.int64)); lo = np.full((T, 3), -BIG, np.int64); hi = np.full((T, 3), BIG, np.int64)
        arr = [I32(R), I32(wk), I32(kind), I32(off), I32(np.concatenate(da)), I32(np.concatenate(db)), I64(np.concatenate(cost))]; rest = [I64(s), I64(lots), I64(base), I64(coef), I64(phi), I64(room), lo, hi]; path = np.zeros(len(kind), np.int32); leave = np.zeros(1, np.int64); wm = np.zeros(T, np.int64); fd = np.zeros(3, np.int64)
        g = lib().solve(T, *map(P, arr), nr, *map(P, rest), ctypes.c_int64(10 ** 17), 1, P(path), P(leave), P(wm), P(fd), P(I64(dc))); new = {}
        if g < BIG:
            for (q, pts, w), i in zip(st, path):
                for j, u in zip(q['ints'], pts): new[j] = int(u[i])
        return g / MU, inc / MU, new, sum(map(len, cost))
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--t0', default='12,8,6,20'); a.add_argument('--cap', default='300,1500'); a.add_argument('--box', default='24,24,10,40,40'); a = a.parse_args(); T0 = time.time(); B = list(map(int, a.box.split(',')))
    e = Engine(a.model); m = e.m; c = e.c; b = Blocks(e, False); st = 'prev/best.sol'; X = c.sol(st if os.path.exists(st) else None); U = check_primal.check(m, X)[0]; U0 = U; exactfix.write(c, X, 'out/best.sol'); e.start(); z = Prop(e, b, X); own = {y: j for j, y in c.bin.items()}
    def prices(t): box = {int(j): (X[j], X[j]) for j in e.ints if c.tau.get(own.get(j, j), 99) < t}; _, v, _, y = e.solve(box); val, d = b.prices(y, box); return y, d, b.tables(d, box, 10 ** 15)
    curves.ctx = (e, b, {}); y, d, tab = prices(4); keepg = e.g; e.g = None; PL = mp.Pool(4); e.g = keepg; bins = {j: y_ for j, y_ in c.bin.items()}
    def evalV(keys): cu = z.cum(X); return dict(PL.map(curves, [(p, k, cu[p, k].astype(float)) for p, k in keys], 1))
    x2 = z.complete_late(X, {}); same = sum(x2[j] != X[j] for j in range(len(X))) if x2 else None; r = c.exact(np.array([float(v) for v in x2])) if x2 else None; print('smallest lots: changed', same, getattr(z, 'why', None), 'value', r and float(r[0] - U), flush=True)
    if r and r[0] < U: U, X = r; exactfix.write(c, X, 'out/best.sol'); print('NEW U %.6f' % float(U))
    V = evalV([(p, k) for p in range(4) for k in range(5)]); print('customer curves %.0fs' % (time.time() - T0), 'V0', round(sum(v[0] for v in V.values()), 1), flush=True); fails = 0; it = 0; combos = [(p, dims, int(t0), float(cp)) for cp in a.cap.split(',') for t0 in a.t0.split(',') for p in range(4) for dims in ((0, 1, 4), (2, 3, None))]
    while time.time() - T0 < a.minutes * 60 - 200 and fails < len(combos):
        p, dims, t0, cp = combos[it % len(combos)]; it += 1; R = tuple(B[:3]) if dims[2] is not None else (B[3], B[4], 0); g, inc, new, npt = z.dp(p, dims, X, y, d, tab, V, t0, R, cp); fails += 1
        if g > inc - 1: print('it %d plant %d dims %s t0 %d cap %g no predicted gain (%.1f vs %.1f)' % (it, p, dims, t0, cp, g, inc), flush=True); continue
        x = z.complete_late(X, new); r = None
        if x is not None:
            r = c.exact(np.array([float(v) for v in x]))
        if x is None: print('   lots', z.why)
        print('it %d plant %d dims %s t0 %d cap %g pts %d predicted %.1f real %s changed %d %.0fs' % (it, p, dims, t0, cp, npt, inc - g, None if not r else round(float(U - r[0]), 2), sum(int(X[j]) != v for j, v in new.items()), time.time() - T0), flush=True)
        if r and r[0] < U: U, X = r; fails = 0; exactfix.write(c, X, 'out/best.sol'); print('NEW U %.6f  total gain %.2f' % (float(U), float(U0 - U)), flush=True); V.update(evalV([(p, k) for k in dims if k is not None])); it -= 1
    print('END U %.6f total gain %.2f' % (float(U), float(U0 - U)))
if __name__ == '__main__': main()
