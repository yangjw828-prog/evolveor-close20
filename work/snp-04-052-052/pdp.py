"""Better solutions near the best known one: one plant's products 0, 1, 4 over many weeks by dynamic programming, everything else fixed.
Remainders of all five components (also the shared ones), weekly load and the demand side (curves from the customer LP) are included; exact LP decides."""
import dpu, exactfix
from fdp import *
class Near:
    def __init__(z, b, X, y, t0, cap=20000):
        z.b = b; z.e = e = b.e; z.t0 = t0; z.X = list(X); m = e.m; s = e.c.s; z.f = Full(b); yy = y.copy(); yy[b.zero] = 0; yy[b.hullrows] = 0; yo = yy.astype(object); d = e.cost.copy(); d[e.pos] = d[e.pos] - np.add.reduceat(e.av * yo[e.ri], e.st); z.d = d; z.den = Q * e.DA; z.yf = np.zeros((20, 53))      # finished goods prices including the credits of the demand rounding rows
        for q_, k_ in enumerate(b.fg): z.yf[q_, :52] = [int(y[i]) / Q for i in s.chains[k_]]
        for i, (q_, t_, U_, a_, kk_, r_) in z.f.M.items():
            if y[i] > 0: z.yf[q_, :t_ + 1] += float(r_ / a_) * int(y[i]) / Q
        z.dem = {}; z.cur = {}; z.prop = dpu.Prop(e, b, X); z.tab = b.tables(d, {}, 10 ** 12); z.G = {}
        for p in range(4): z.G[p] = z.f.weekly(p, d, z.tab, cap * UN)
        z.lo = {}
        for i in range(s.M):
            if i in s.chain or len(s.rows[i]) != 61 or m.lo[i] is None: continue
            js = [j for j, _ in s.rows[i] if m.isint[j]]; z.lo[b.bw[js[0]]] = (int(y[i]) / Q, float(m.lo[i]), {b.pk[j][1]: float(v) for j, v in s.rows[i] if m.isint[j]})
        print('weeks with a total load row', len(z.lo), min(z.lo), max(z.lo)); w0 = z.lo[max(z.lo)][2]
        for t in range(52): z.lo.setdefault(t, (0.0, -1e6, w0))
        z.val = float(e.c.exact(np.array([float(v) for v in z.X]))[0])
    def counts(z):
        a = np.zeros((4, 5, 52), np.int64)
        for j, (p, k) in z.b.pk.items(): a[p, k, z.b.bw[j]] += int(z.X[j])
        return a
    def curve(z, p, k, half):
        """reduced cost of finishing delta batches more up to week t, linear between the evaluated points"""
        a = z.counts()[p, k]; key = (p, k)
        if key not in z.dem: z.dem[key] = dpu.Demand(z.e, z.b, p, k)
        if key not in z.cur or not np.array_equal(z.cur[key][0], a): z.cur[key] = (a, z.dem[key].curve(a)[1])
        D = z.dem[key]; out = z.cur[key][1]; g = [-v for v in dpu.GRID[::-1]] + [0] + dpu.GRID; yf = z.yf[p * 5 + k]; xs = np.arange(-half, half + 1); r = np.zeros((52, len(xs)))
        for t in range(52): v = np.r_[out[t][:len(dpu.GRID)], 0, out[t][len(dpu.GRID):]]; r[t] = np.where(xs < g[0], 1e18, np.interp(xs, g, v)) - D.size * xs * (yf[t] - yf[t + 1])
        return r
    def cells(z, p, t, prods, tot):
        ls = [l for l in z.b.line[p, t] if l['prods'] == prods]; tb = []
        for l in ls:
            mn, pts, cs = z.tab[l['ints']]; a = pts[0].astype(np.int64) * 1000 + (pts[1] if len(pts) == 2 else 0); o = np.argsort(cs, kind='stable')[:7000]; tb.append((a[o], cs[o]))
        goal = tot[0] * 1000 + (tot[1] if len(tot) == 2 else 0); (a0, c0), (a1, c1), (a2, c2) = tb; best = None; keys = np.sort(a2); vals = dict(zip(a2.tolist(), c2.tolist())); kv = np.array([vals[int(k)] for k in keys])
        for i in range(len(a0)):
            if best is not None and c0[i] >= best[0]: break
            r = goal - a0[i] - a1; ix = np.searchsorted(keys, r); ix[ix == len(keys)] = 0; hit = np.flatnonzero(keys[ix] == r)
            if len(hit): w = c0[i] + c1[hit] + kv[ix[hit]]; q = int(w.argmin()); best = (int(w[q]), int(a0[i]), int(a1[hit[q]]), int(r[hit[q]])) if best is None or w[q] < best[0] else best
        out = {}
        for l, a in zip(ls, best[1:]):
            if len(l['ints']) == 2: out[l['ints'][0]] = a // 1000; out[l['ints'][1]] = a % 1000
            else: out[l['ints'][0]] = a // 1000
        return out
    def plan(z, p, a=(8, 8, 250), endfix=False, q4=None, t1=52):
        t0 = z.t0; T = t1 - t0; cnt = z.counts(); cu = np.cumsum(cnt, 2); wk = range(t0, t1); P, Q4, _ = z.G[p]; f = lambda x: np.ascontiguousarray(np.array(x, np.float32)); i64_ = lambda x: np.ascontiguousarray(np.array(x, np.int64)); fl = lambda g: np.where(g >= IB, 1e18, g / UN); n4 = max(len(Q4[t]) for t in wk); q = np.full((T, n4), 1e18)
        for i, t in enumerate(wk): q[i, :len(Q4[t])] = fl(Q4[t].astype(float)); q[i][q[i] > max(1500, q[i][min(int(cnt[p, 4, t]), n4 - 1)] + 1)] = 1e18
        C = i64_([[cu[p, k, t] for k in (0, 1, 4)] for t in wk]); X_ = i32([[cnt[p, k, t] for k in (0, 1, 4)] for t in wk]); w = [z.lo[t0][2][k] for k in (0, 1, 4)]; need = np.array([z.lo[t][1] - sum(z.lo[t][2][k] * cnt[r, k, t] for r in range(4) for k in range(5) if (r, k) not in ((p, 0), (p, 1), (p, 4))) for t in wk]); yl = np.array([z.lo[t][0] for t in wk]); rs = [(r, True) for r in z.b.raw[p]] + [(r, False) for r in z.b.shared]; lot2 = i32([int(2 * r['lot']) for r, _ in rs]); use2 = i64_([[int(2 * r['use'].get((p, k), 0)) for k in (0, 1, 4)] for r, _ in rs]); rest = i64_([[sum(int(2 * v) * cu[r_, k, t] for (r_, k), v in r['use'].items() if (r_, k) not in ((p, 0), (p, 1), (p, 4))) - int(2 * r['weeks'][t]['J0']) for r, _ in rs] for t in wk]); sp_ = f([[max(0.0, min(float(z.d[j] / z.den) for j in r['weeks'][t]['st'])) if r['weeks'][t]['st'] else 0.0 for r, _ in rs] for t in wk])
        if not hasattr(z, 'L'): src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pdp.cpp'); so = os.path.join(tempfile.mkdtemp(), 'pdp.so'); subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', so, src]); z.L = ctypes.CDLL(so); z.L.pdp.restype = ctypes.c_double
        G = [z.curve(p, k, h)[t0:t1] for k, h in ((0, a[0]), (1, a[1]))]; G4 = z.curve(p, 4, 16)[t0:t1]; g4 = np.zeros((T, 2 * a[2] + 1)); g4[:, :] = np.array([[G4[i][int(np.clip(x, -16, 16)) + 16] for x in range(-a[2], a[2] + 1)] for i in range(T)])
        path = np.zeros((T, 3), np.int32); Pf = f(np.concatenate([fl(P[t].ravel().astype(float)) for t in wk])); po = i64_(np.r_[0, np.cumsum([P[t].size for t in wk])]); args = [C, X_, Pf, po, i32([P[t].shape[0] for t in wk]), i32([P[t].shape[1] for t in wk]), f(q)]
        def go(a_, G_, endf): return z.L.pdp(T, *a_, *map(P_, args), n4, P_(np.array(w)), P_(need), P_(yl), ctypes.c_double(1000.0), P_(f(G_[0])), P_(f(G_[1])), P_(f(G_[2])), len(rs), P_(lot2), P_(use2), P_(rest), P_(sp_), int(endf), P_(path))
        base = go((0, 0, 0), (np.zeros((T, 1)), np.zeros((T, 1)), np.zeros((T, 1))), False); t2 = time.time(); v = go(a, (G[0], G[1], g4), endfix); return base, v, path.copy(), time.time() - t2
    def apply(z, p, path, t0=None):
        t0 = z.t0 if t0 is None else t0; cnt = z.counts(); new = {}
        for i, (x0, x1, x4) in enumerate(path):
            t = t0 + i
            if (x0, x1) != (cnt[p, 0, t], cnt[p, 1, t]): new.update(z.cells(p, t, (0, 1), (int(x0), int(x1))))
            if x4 != cnt[p, 4, t]: new.update(z.cells(p, t, (4,), (int(x4),)))
        return new
    def exact(z, new):
        x = z.prop.complete_late(z.X, new)
        if x is None: return None, None
        r = z.e.c.exact(np.array([float(v) for v in x])); z.last = r and r[1]; return (float(r[0]), r[1]) if r else (None, None)
    def account(z, xn):
        """change of the reduced cost by family between the current solution and xn"""
        e = z.e; m = e.m; s = e.c.s; D = collections.defaultdict(float); 
        if not hasattr(z, 'red'): z.red = np.array([float(F(int(v), z.den)) for v in z.d])
        for j in range(e.n):
            dx = float(xn[j] - z.X0[j])
            if dx and abs(z.red[j] * dx) > 1e-9:
                k = [(s.kind[s.chain[i]], s.chain[i], s.t[i]) for i, _ in m.col[j] if i in s.chain]; nm = 'batch' if j in z.b.pk else (k[0][0] + str(k[0][1]) if k[0][0] not in ('CUST', 'DC') else k[0][0]) if k else 'row'; D[nm] += z.red[j] * dx
        return {k: round(v, 1) for k, v in sorted(D.items(), key=lambda q: -abs(q[1])) if abs(v) > 5}
