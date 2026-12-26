"""Path cuts for one plant. Decisions: batches of products 0 and 1 in the weeks 0..H-1. For any prices d on the line columns and weights w >= 0 on the
demand rounding rows m (r*C + v >= r*k, C cumulative batches up to week t_m < H, a*C + v >= U):
   sum d_j x_j + sum_m w_m (r C + v - r k)  >=  min over integer paths of  sum_t line cost_t(x_t) + sum_m w_m ((U - aC)^+ + rC - rk)  =: g      (exact programme)
The left side minus g is a valid row ('D'), scaled by 1024 so that sales columns have integer coefficients."""
from blk import *
from fdp import *
SCL = 1024
class Path:
    def __init__(z, e, H, b=None):
        z.e = e; z.H = H; z.b = b or Blocks(e, False); z.f = Full(z.b); z.den = Q * e.DA; z.W = {}
        z.rows = [{i: q for i, q in z.f.M.items() if q[0] // 5 == p and q[0] % 5 in (0, 1) and q[1] < H} for p in range(4)]; z.cols = [[j for t in range(H) for l in z.b.line[p, t] if l['prods'] == (0, 1) for j in l['ints'] + (l['o'],) + ((l['u'],) if l['u'] is not None else ())] for p in range(4)]
        z.line = {(p, t): [l for l in z.b.line[p, t] if l['prods'] == (0, 1)] for p in range(4) for t in range(H)}
    def reduced(z, y):
        """reduced costs without line rows"""
        e = z.e; y = y.copy(); y[z.b.zero] = 0; y[z.b.hullrows] = 0; yo = y.astype(object); d = e.cost.copy(); d[e.pos] = d[e.pos] - np.add.reduceat(e.av * yo[e.ri], e.st); return d
    def run(z, p, d, w, TT, top=1500):
        """w: {row index: weight as integer / SCL}. Returns (g, exact value below TT?, table offset sum, path)"""
        H = z.H; T0 = int(TT * UN); keep = z.b.line; z.b.line = {(p, t): z.line[p, t] for t in range(H)}
        try: tab = z.b.tables(d, {}, int(TT) * MU)
        finally: z.b.line = keep
        P = []; mn = F(0)
        for t in range(H):
            H_ = None
            for l in z.line[p, t]:
                m0, pts, cs = tab[l['ints']]; mn += F(m0, MU); c = np.minimum(cs // (MU // UN), IB).astype(np.int32); g = np.full(tuple(int(x.max()) + 1 for x in pts), IB, np.int32); g[pts[0], pts[1]] = c; g = np.ascontiguousarray(g)
                if H_ is not None: C = np.zeros((H_.shape[0] + g.shape[0] - 1, H_.shape[1] + g.shape[1] - 1), np.int32); flib().conv2(P_(H_), *H_.shape, P_(g), *g.shape, P_(C), T0); g = C
                H_ = g
            q = np.argwhere(H_ < T0); P.append(np.ascontiguousarray(H_[:q[:, 0].max() + 1, :q[:, 1].max() + 1]))
        lo = []; n = []; Gs = []
        for k in (0, 1):
            G = np.zeros((H + 1, top + 1), object); C = np.arange(top + 1).astype(object)
            for i, (q, t, U, a, kk, r) in z.rows[p].items():
                if q % 5 == k and w.get(i, 0) > 0: v = np.maximum(int(U * 65536) - int(a * 65536) * C, 0) + int(r * 65536) * C - int(r * 65536) * kk; assert (v >= 0).all() and (r * 65536).denominator == 1; G[t + 1] = G[t + 1] + w[i] * v * UN
            G = np.minimum(G // (SCL * 65536), IB).astype(np.int64); F_, B = lineH([g.min(1 - k) for g in P], G, top, T0); u = [np.flatnonzero(F_[t] + B[t] < T0) for t in range(H + 1)]
            if any(len(x) == 0 for x in u): return F(T0, UN), False, tab, None
            assert max(x.max() for x in u) < top - 5; lo.append(i64([x.min() for x in u])); n.append(i32([x.max() - x.min() + 1 for x in u])); Gs.append([G[t][x.min():x.max() + 1] for t, x in enumerate(u)])
        o = i64(np.r_[0, np.cumsum(n[0].astype(np.int64) * n[1])]); B2 = np.zeros(o[-1], np.int32); p0 = i32([q.shape[0] for q in P]); p1 = i32([q.shape[1] for q in P]); po = i64(np.r_[0, np.cumsum([q.size for q in P])]); go = [i64(np.r_[0, np.cumsum(x)]) for x in n]; Gf = [i32(np.concatenate(x)) for x in Gs]
        flib().back2(H, P_(lo[0]), P_(n[0]), P_(lo[1]), P_(n[1]), P_(i32(np.concatenate([q.ravel() for q in P]))), P_(po), P_(p0), P_(p1), P_(Gf[0]), P_(go[0]), P_(Gf[1]), P_(go[1]), P_(o), P_(B2)); v = int(B2[0]); z.cells = int(o[-1])
        if v >= T0: return F(T0, UN), False, tab, None
        path = []; c0 = c1 = 0; left = v
        for t in range(H):
            V = B2[o[t + 1]:o[t + 2]].reshape(n[0][t + 1], n[1][t + 1]).astype(np.int64) + Gs[0][t + 1][:, None] + Gs[1][t + 1][None, :]; g = P[t]; a0 = max(0, c0 - lo[0][t + 1]); b0 = min(n[0][t + 1], c0 + g.shape[0] - lo[0][t + 1]); a1 = max(0, c1 - lo[1][t + 1]); b1 = min(n[1][t + 1], c1 + g.shape[1] - lo[1][t + 1]); s0 = a0 + lo[0][t + 1] - c0; s1 = a1 + lo[1][t + 1] - c1; M = V[a0:b0, a1:b1] + g[s0:s0 + b0 - a0, s1:s1 + b1 - a1]; i, j = divmod(int(M.argmin()), M.shape[1]); assert M[i, j] == left, (t, M[i, j], left); path.append((int(s0 + i), int(s1 + j))); c0 += path[-1][0]; c1 += path[-1][1]; left = int(B2[o[t + 1] + (a0 + i) * n[1][t + 1] + a1 + j])
        return F(v, UN), True, tab, path
    def cut(z, p, d, w, g, tab, tag):
        """valid row over the original columns, scaled by SCL"""
        e = z.e; co = collections.defaultdict(F); rhs = g
        for t in range(z.H):
            for l in z.line[p, t]:
                rhs += F(tab[l['ints']][0], MU)
                for j in l['ints'] + (l['o'],) + ((l['u'],) if l['u'] is not None else ()): co[j] += F(int(d[j] * MU // z.den), MU)
        for i, x in w.items():
            if x:
                q = i - e.M; rhs += F(x, SCL) * e.ext[q][1]
                for j, v in e.ext[q][0].items(): co[j] += F(x, SCL) * v
        z.W[tag] = dict(w); return {j: v * SCL for j, v in co.items() if v}, F(math.floor(rhs * SCL * 1024), 1024), tag
def lineH(P, G, top, T0):
    T = len(P); F_ = [np.full(top + 1, IB, np.int64)]; F_[0][0] = 0
    for t in range(T):
        a = F_[-1]; n = np.full(top + 1, IB, np.int64); hi = int(np.flatnonzero(a < T0).max(initial=0))
        for x, c in enumerate(P[t]):
            if c < T0: u = min(hi + 1, top + 1 - x); np.minimum(n[x:x + u], a[:u] + c, out=n[x:x + u])
        F_.append(np.minimum(n + G[t + 1], IB))
    B = [None] * (T + 1); B[T] = np.zeros(top + 1, np.int64)
    for t in range(T - 1, -1, -1):
        v = np.minimum(B[t + 1] + G[t + 1], IB); n = np.full(top + 1, IB, np.int64)
        for x, c in enumerate(P[t]):
            if c < T0: np.minimum(n[:top + 1 - x], v[x:] + c, out=n[:top + 1 - x])
        B[t] = n
    return F_, B
def kelley(z, bk, p, minutes, X=None, log=True, smooth=0.5, TT=4000, every=10):
    """cutting planes in the block LP bk (a started Sub): returns the active rows, the LP value and history"""
    e = z.e; g = bk.g; cx = {int(q): x for x, q in enumerate(bk.lc)}; nR = bk.lp.num_row_; D = []; T1 = time.time(); g.run(); o0 = g.getInfo().objective_function_value; rx = {int(r): q for q, r in enumerate(bk.lr)}; mr = {i: rx[e.nA + i - e.M] for i in z.rows[p] if e.nA + i - e.M in rx}; best = o0; it = 0; av = None; hist = []; sm = smooth
    while time.time() - T1 < minutes * 60:
        it += 1; yb = np.array(g.getSolution().row_dual); y = bk.full_y(yb[:nR]); w = {i: max(0.0, yb[x]) for i, x in mr.items()}
        for q, D_ in enumerate(D):
            v = yb[nR + q] * D_[3]
            if v > 0:
                for i, x in z.W[D_[2]].items(): w[i] = w.get(i, 0.0) + v * x / SCL
        cur = np.array([w.get(i, 0.0) for i in mr]); d = z.reduced(np.where(np.isin(np.arange(e.R), list(mr)), 0, y))        # prices without the demand rows of the programme
        if av is None or sm == 0: av = (cur, d)
        else: av = (sm * av[0] + (1 - sm) * cur, np.array([int(sm * 1024) * int(a) + (1024 - int(sm * 1024)) * int(b_) for a, b_ in zip(av[1], d)], dtype=object) // 1024)
        wi = {i: int(round(x * SCL)) for i, x in zip(mr, av[0]) if round(x * SCL) > 0}; dd = av[1].copy()
        for i, x in wi.items():
            for j, v in e.ext[i - e.M][0].items():
                if e.m.isint[j]: dd[j] -= int(F(x, SCL) * v * z.den)
        while True:
            t2 = time.time(); val, ok, tab, path = z.run(p, dd, wi, TT)
            if ok: break
            TT *= 2
        tdp = time.time() - t2; q = z.cut(p, dd, wi, val, tab, 'D%d,%d' % (p, len(z.W) + 1)); TT = max(1500, 1.5 * float(val) + 500)
        if X is not None:
            s = float(sum(v * X[j] for j, v in q[0].items()) - q[1]) / SCL
            if s < -1e-6: raise RuntimeError('cut violates the known solution by %g' % -s)
        d2, lo2, _ = agg.cut(e.A, q); sc = 1.0 / (SCL * 1000); sol = np.array(g.getSolution().col_value); lhs = sum(float(v) * sol[cx[j]] for j, v in d2.items()); viol = (float(lo2) - lhs) / SCL; idx = sorted((cx[j], float(v) * sc) for j, v in d2.items())
        if viol > 0.05: g.addRow(float(lo2) * sc, INF, len(idx), np.array([i for i, _ in idx], dtype=np.int32), np.array([v for _, v in idx])); D.append((q[0], q[1], q[2], sc * SCL)); 
        elif sm == 0: print('  converged', it); break
        else: sm = 0; continue
        sm = smooth; t3 = time.time(); g.run(); o = g.getInfo().objective_function_value; hist.append(o)
        if log and it % every == 0 or it < 4: print('  plant %d it %d LP +%.2f programme %.2f violation %.1f cells %.2fM cuts %d (dp %.1fs lp %.1fs) %.0fs' % (p, it, o - o0, float(val), viol, z.cells / 1e6, len(D), tdp, time.time() - t3, time.time() - T1), flush=True)
    yb = np.array(g.getSolution().row_dual)[nR:]; act = [D[q][:3] for q in range(len(D)) if yb[q] > 1e-9]; return act, g.getInfo().objective_function_value - o0, hist
