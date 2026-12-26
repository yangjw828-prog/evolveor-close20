"""Better solutions: late weeks rebuilt plant by plant with exact dynamic programmes, then the shared components and the weekly load
repaired with products 3 and 2 of all plants. A surrogate identical to the true cost (reduced-cost accounting) guides, exact LP decides."""
from rdp import *
import dpu, mircut
class Prim:
    def __init__(z, b, y, X, t0, zcX):
        z.b = b; z.e = e = b.e; z.t0 = t0; z.L = L = Late(b, t0); z.T = L.T; z.d, z.lam, _ = L.prices(y); z.y = y; z.tab = b.tables(z.d, {}, 10 ** 13); z.den = Q * e.DA; m = e.m; s = e.c.s; z.sz = [12, 15, 8, F(9, 2), 11]; z.prop = dpu.Prop(e, b, X)
        # weekly load rows
        z.lo = {}
        for i in range(s.M):
            if i in s.chain or len(s.rows[i]) != 61 or m.lo[i] is None: continue
            js = [j for j, _ in s.rows[i] if m.isint[j]]; t = b.bw[js[0]]; z.lo[t] = (F(int(y[i]), Q), m.lo[i], {b.pk[j][1]: v for j, v in s.rows[i] if m.isint[j]})
        z.sh = [(r, int(r['lot'] * 2), [int(2 * r['use'].get((0, k), 0)) for k in range(5)], {t: max(0.0, min(float(z.d[j] / z.den) for j in r['weeks'][t]['st'])) for t in range(t0, 52) if r['weeks'][t]['st']}) for r in b.shared]
        z.old = {q: sum((zcX[p] for n in L.old[q] for _, p in L.mir[q]['dem'][n][3]), F(0)) for q in L.old}
        for p in range(4): z.sh and None
    def counts(z, X):
        a = np.zeros((4, 5, 52), int)
        for j, (p, k) in z.b.pk.items(): a[p, k, z.b.bw[j]] += int(X[j])
        return a
    def fg(z, q, t, C):
        """cost of cumulative batches C at the end of week t"""
        size = z.L.mir[q]['size']; x = float(size * C - z.old[q] - z.L.R[q, t]); l = float(z.lam[q, t]); return l * x if x > 0 else (l - float(z.L.vc[q, t])) * x
    def cost(z, X, parts=False):
        """surrogate for weeks >= t0"""
        a = np.cumsum(z.counts(X), 2); t0, T = z.t0, z.T; D = collections.Counter()
        for (p, t), ls in z.b.line.items():
            if not t0 <= t < T: continue
            for q in ls:
                mn, pts, cs = z.tab[q['ints']]; ok = np.ones(len(cs), bool)
                for x, j in zip(pts, q['ints']): ok &= x == int(X[j])
                D['line%d%s' % (p, q['prods'])] += int(cs[np.flatnonzero(ok)[0]]) / MU if ok.any() else 1e9
        for t in range(t0, T):
            for p in range(4):
                for k in (0, 1, 3): D['fg%d%d' % (p, k)] += z.fg(p * 5 + k, t, int(a[p, k, t]))
                for r in z.b.raw[p]:
                    u = sum(int(r['use'].get((p, k), 0)) * int(a[p, k, t]) for k in (0, 1, 4)); s = max(0.0, min(float(z.d[j] / z.den) for j in r['weeks'][t]['st'])); D['raw%d_%d' % (p, r['lot'])] += s * (-u % int(r['lot']))
            for r, lot2, use, s in z.sh: D['shared%d' % (lot2 // 2)] += s[t] * ((-sum(use[k] * int(a[p, k, t]) for p in range(4) for k in range(5))) % lot2) / 2
            yl, lo, w = z.lo[t]; g = sum(w[k] * int(a[p, k, t] - a[p, k, t - 1]) for p in range(4) for k in range(5)) - lo; D['load'] += float(yl * g if g >= 0 else (yl - 1000) * g)
        return (sum(D.values()), D) if parts else sum(D.values())
    def cells(z, p, t, prods, tot):
        """cheapest split of the week totals over the three shifts -> dict of integer values, cost"""
        ls = [l for l in z.b.line[p, t] if l['prods'] == prods]; best = None; tb = []
        for l in ls:
            mn, pts, cs = z.tab[l['ints']]; a = pts[0].astype(np.int64) * 1000 + (pts[1] if len(pts) == 2 else 0); o = np.argsort(cs, kind='stable')[:6000]; tb.append((a[o], cs[o]))
        goal = tot[0] * 1000 + (tot[1] if len(tot) == 2 else 0); (a0, c0), (a1, c1), (a2, c2) = tb; dic = {int(v): (int(c), i) for i, (v, c) in reversed(list(enumerate(zip(a2, c2))))}; lim = [500, 6000]
        for n in lim:
            s = a0[:n, None] + a1[None, :n]; w = c0[:n, None] + c1[None, :n]; r = goal - s; keys = np.array(sorted(dic)); ix = np.searchsorted(keys, r.ravel()); ix[ix == len(keys)] = 0; hit = keys[ix] == r.ravel()
            if not hit.any(): continue
            vals = np.array([dic[int(k)][0] for k in keys]); tt = np.where(hit, w.ravel() + vals[ix], 1 << 60); i = int(tt.argmin())
            if best is None or tt[i] < best[0]: u, v = divmod(i, s.shape[1]); best = (int(tt[i]), int(a0[u]), int(a1[v]), int(r.ravel()[i]))
            break
        if best is None: return None
        out = {}
        for l, a in zip(ls, best[1:]):
            out[l['ints'][0]] = a // 1000
            if len(l['ints']) == 2: out[l['ints'][1]] = a % 1000
        return out, best[0] / MU
    def phaseA(z, X, p, **kw):
        """rebuild products 0, 1, 4 of plant p from week t0 on; shared components at linear prices"""
        a = np.cumsum(z.counts(X), 2)[p, :, z.t0 - 1]; f = [z.old[p * 5 + k] / z.L.mir[p * 5 + k]['size'] for k in (0, 1)]
        r = z.L.solve(p, z.d, z.lam, z.tab, phi=((f[0], f[0]), (f[1], f[1])), s5=0, start=tuple(int(a[k]) for k in (0, 1, 4)), **kw)
        if r is None: return None
        X = list(X)
        for t, (x0, x1, x4) in r[1].items():
            for prods, tot in (((0, 1), (x0, x1)), ((4,), (x4,))):
                o, _ = z.cells(p, t, prods, tot)
                for j, v in o.items(): X[j] = F(v)
        return X
    def grid23(z, p, t, cap):
        """cost[X2][X3] of the week totals of products 2 and 3"""
        key = (p, t)
        if key in z.g23: return z.g23[key]
        G_ = None
        for l in z.b.line[p, t]:
            if l['prods'] != (2, 3): continue
            mn, pts, cs = z.tab[l['ints']]; ok = cs <= cap * MU; u, v, c = pts[0][ok].astype(int), pts[1][ok].astype(int), cs[ok] / MU; M = np.full((u.max() + 1, v.max() + 1), np.inf)
            np.minimum.at(M, (u, v), c)
            if G_ is None: G_ = M; continue
            N = np.full((G_.shape[0] + u.max(), G_.shape[1] + v.max()), np.inf)
            for a, b_, c_ in zip(u, v, c): w = N[a:a + G_.shape[0], b_:b_ + G_.shape[1]]; np.minimum(w, G_ + c_, out=w)
            G_ = np.where(N <= cap, N, np.inf)
        z.g23[key] = G_; return G_
    g23 = {}
    def phaseB(z, X, p, cap=60, W=160):
        """products 2 and 3 of plant p from week t0 on, everything else fixed: state = cumulative batches of product 3"""
        t0, T = z.t0, z.T; a = z.counts(X); cu = np.cumsum(a, 2); c0 = int(cu[p, 3, t0 - 1]); q = p * 5 + 3; val = {0: 0.0}; V = np.full(1, 0.0); lo = c0; back = []
        for t in range(t0, T):
            G_ = z.grid23(p, t, cap); yl, req, w = z.lo[t]; oth = sum(w[k] * int(a[r, k, t]) for r in range(4) for k in range(5) if (r, k) not in ((p, 2), (p, 3))); n2, n3 = G_.shape; g = np.add.outer(np.arange(n2) * float(w[2]), np.arange(n3) * float(w[3])) + float(oth - req); pen = np.where(g >= -1e-9, float(yl) * g, (float(yl) - 1000) * g); M = G_ + pen; best2 = M.argmin(0); c3 = M.min(0); ok = np.flatnonzero(np.isfinite(c3))
            need = math.ceil((z.L.R[q, t] + z.old[q]) / z.sz[3]); lo2 = max(lo + int(ok[0]), min(need, int(cu[p, 3, t])) - 40); hi2 = min(lo + len(V) - 1 + int(ok[-1]), lo2 + W); N = np.full(hi2 - lo2 + 1, np.inf); arg = np.zeros(hi2 - lo2 + 1, int)
            for x in ok:                                          # x batches this week
                s = lo + x - lo2; i0 = max(0, -s); i1 = min(len(V), hi2 - lo2 + 1 - s)
                if i1 <= i0: continue
                cand = V[i0:i1] + c3[x]; sl = slice(i0 + s, i1 + s); b_ = cand < N[sl]; N[sl][b_] = cand[b_]; arg[sl][b_] = x
            C = np.arange(lo2, hi2 + 1); add = np.array([z.fg(q, t, int(c)) for c in C])
            for r, lot2, use, s in z.sh: u = sum(use[k] * int(cu[r_, k, t]) for r_ in range(4) for k in range(5) if (r_, k) != (p, 3)); add = add + s[t] * ((-(u + use[3] * C)) % lot2) / 2
            V = N + add; back.append((lo2, arg, best2)); lo = lo2
        i = int(V.argmin()); tot = V[i]; C = lo + i; X = list(X); plan = []
        for t in range(T - 1, t0 - 1, -1): lo2, arg, best2 = back[t - t0]; x = int(arg[C - lo2]); plan.append((t, int(best2[x]), x)); C -= x
        assert C == c0
        for t, x2, x3 in plan:
            o, _ = z.cells(p, t, (2, 3), (x2, x3))
            for j, v in o.items(): X[j] = F(v)
        return X
    def exact(z, X0, X):
        """component lots completed, everything continuous re-optimised, exact check"""
        ref = z.prop; new = {j: int(X[j]) for j in z.b.pk if X[j] != X0[j]}; x = ref.complete_late(X0, new)
        if x is None: return None, ref.why
        return z.e.c.exact(np.array([float(v) for v in x])), 'ok'
