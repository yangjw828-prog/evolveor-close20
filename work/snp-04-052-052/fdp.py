"""Whole-horizon dynamic programme of one plant (products 0, 1, 4 with their three private components) at given row prices.
Everything except the line rows, the component lots and the integer cumulative batches is priced; the demand side enters through the
rounding rows M (weight w >= 0):  a*C + v >= U, v >= 0  gives  v >= (U - a*C)^+, a function of the cumulative batches C only."""
import ctypes, subprocess, tempfile
from blocks import *
import mircut
NC = 8680; UN = 1000; IB = 10 ** 9
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); i32 = lambda x: np.ascontiguousarray(np.array(x, np.int32)); i64 = lambda x: np.ascontiguousarray(np.array(x, np.int64))
def flib():
    if not hasattr(flib, 'L'):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fdp.cpp'); so = os.path.join(tempfile.mkdtemp(), 'fdp.so'); subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', so, src]); flib.L = ctypes.CDLL(so)
    return flib.L
class Full:
    def __init__(f, b):
        f.b = b; f.e = e = b.e; m = e.m; f.mir = mircut.setup(e.c, e.A); f.M = {}
        for q in range(e.ncut):
            t = e.ext[q][3]
            if t[0] != 'M': continue
            r, w, S1, W1, W2, ss = mircut.INFO[t]; R = f.mir[r]; dem = R['dem']; U = sum((dem[n][1] for n in S1), F(0)) + sum((dem[R['cust'][k][0]][5] for k, _ in W1), F(0)) - sum((dem[R['cust'][k][0]][5] for k, _ in W2), F(0)) + (R['safe'][w + R['lag']][2] if ss else 0); U = F(math.floor(U * 65536), 65536); k = math.ceil(U / R['size']); f.M[e.M + q] = (r, w, U, R['size'], k, U - R['size'] * (k - 1))
    def prices(f, y, extra=None):
        """extra: {row of an M cut: additional weight (integer over Q)} taken over from programme cuts whose own multipliers are removed"""
        e = f.e; y = y.copy()
        for q in range(e.ncut):
            if e.ext[q][3][0] == 'D': y[e.M + q] = 0
        for i, w in (extra or {}).items(): y[i] += w
        val, d = f.b.prices(y, {}); f.y = y; return val, d
    def weekly(f, p, d, tab, cap):
        """dense weekly cost grids of the totals over the shifts: P[t][x0][x1], Q4[t][x4]; sum of the line minima"""
        b = f.b; P = []; Q4 = []; mn = F(0)
        for t in range(52):
            G2 = None; G1 = None
            for l in b.line[p, t]:
                if l['prods'] == (2, 3): continue
                m0, pts, cs = tab[l['ints']]; mn += F(m0, MU); c = np.minimum(cs // (MU // UN), IB).astype(np.int32); shape = tuple(int(x.max()) + 1 for x in pts) + ((1,) if len(pts) == 1 else ()); g = np.full(shape, IB, np.int32); g[(pts[0], pts[1] if len(pts) == 2 else 0)] = c; g = np.ascontiguousarray(g)
                H = G2 if len(pts) == 2 else G1
                if H is not None: C = np.zeros((H.shape[0] + shape[0] - 1, H.shape[1] + shape[1] - 1), np.int32); flib().conv2(P_(H), *H.shape, P_(g), *shape, P_(C), int(cap)); g = C
                if len(pts) == 2: G2 = g
                else: G1 = g
            z = np.argwhere(G2 < cap); P.append(np.ascontiguousarray(G2[:z[:, 0].max() + 1, :z[:, 1].max() + 1])); G1 = G1.ravel(); Q4.append(G1[:np.flatnonzero(G1 < cap).max() + 1])
        return P, Q4, mn
    def state(f, p, k, y, top):
        """G[t+1][C] for C = 0..top at the end of week t: sum of w*((U - aC)^+ + rC - rk) >= 0"""
        G = np.zeros((53, top + 1), object); C = np.arange(top + 1)
        for i, (q, t, U, a, kk, r) in f.M.items():
            if q != p * 5 + k or y[i] <= 0: continue
            w = F(int(y[i]), Q); den = math.lcm(w.denominator, 65536) * 65536 * 4; A = [int(U * 65536 * 4), int(a * 65536 * 4), int(r * 65536 * 4)]; wi = int(w * math.lcm(w.denominator, 65536)); C_ = C.astype(object); v = np.maximum(A[0] - A[1] * C_, 0) + A[2] * C_ - A[2] * kk; assert (v >= 0).all(); G[t + 1] = G[t + 1] + wi * v * UN * ((den // (65536 * 4)) // math.lcm(w.denominator, 65536)) if False else G[t + 1] + (wi * v * UN * F(1, math.lcm(w.denominator, 65536) * 65536 * 4)).__class__(0) if False else G[t + 1] + wi * v * UN * (Q * 65536 // math.lcm(w.denominator, 65536))
        den = Q * 65536 * 65536 * 4; return np.minimum(G // den, IB).astype(np.int64)
def line1(P, G, top, T0):
    """one product alone: windows of cumulative batches with best value < T0"""
    T = 52; F_ = [np.full(top + 1, IB, np.int64)]; F_[0][0] = 0
    for t in range(T):
        a = F_[-1]; n = np.full(top + 1, IB, np.int64); hi = int(np.flatnonzero(a < T0).max())
        for x, c in enumerate(P[t]):
            if c < T0: u = min(hi + 1, top + 1 - x); s = a[:u] + c; np.minimum(n[x:x + u], s, out=n[x:x + u])
        F_.append(np.minimum(n + G[t + 1], IB))
    B = [None] * (T + 1); B[T] = np.zeros(top + 1, np.int64)
    for t in range(T - 1, -1, -1):
        v = np.minimum(B[t + 1] + G[t + 1], IB); n = np.full(top + 1, IB, np.int64)
        for x, c in enumerate(P[t]):
            if c < T0: np.minimum(n[:top + 1 - x], v[x:] + c, out=n[:top + 1 - x])
        B[t] = n
    return F_, B
class Prog:
    """data of one plant at prices d (from Full.prices), bound target TT (cost units): result is exact below TT"""
    def __init__(g, f, p, y, d, tab, TT, TW=None, verbose=True, top=7000):
        g.f = f; g.p = p; g.T = T = 52; t1 = time.time(); g.T0 = int(TT * UN); P, Q4, g.mn = f.weekly(p, d, tab, g.T0); g.P = P; g.Q4 = Q4; lo = []; n = []; Gs = []
        for k in (0, 1):
            G = f.state(p, k, y, top); F_, B = line1([z.min(1 - k) for z in P], G, top, g.T0); w = [np.flatnonzero(F_[t] + B[t] < g.T0) for t in range(T + 1)]
            if any(len(x) == 0 for x in w): g.z2 = g.T0; g.empty = True; return
            assert max(x.max() for x in w) < top - 5; lo.append(i64([x.min() for x in w])); n.append(i32([x.max() - x.min() + 1 for x in w])); Gs.append([G[t][x.min():x.max() + 1] for t, x in enumerate(w)])
        g.empty = False; g.lo = lo; g.n = n; g.o = o = i64(np.r_[0, np.cumsum(n[0].astype(np.int64) * n[1])]); F2 = np.zeros(o[-1], np.int32); B2 = np.zeros(o[-1], np.int32); g.p0 = i32([z.shape[0] for z in P]); g.p1 = i32([z.shape[1] for z in P]); g.po = i64(np.r_[0, np.cumsum([z.size for z in P])]); g.Pf = i32(np.concatenate([z.ravel() for z in P])); go = [i64(np.r_[0, np.cumsum(x)]) for x in n]; g.Gf = [i32(np.concatenate(x)) for x in Gs]
        flib().wide2(T, P_(lo[0]), P_(n[0]), P_(lo[1]), P_(n[1]), P_(g.Pf), P_(g.po), P_(g.p0), P_(g.p1), P_(g.Gf[0]), P_(go[0]), P_(g.Gf[1]), P_(go[1]), P_(o), P_(F2), P_(B2)); g.F2 = F2; g.B2 = B2; g.go = go; g.z2 = int(B2[0]); g.t2 = time.time() - t1
        if verbose: print('plant %d without remainders %.2f  cells %.1fM  %.1fs' % (p, g.z2 / UN, o[-1] / 1e6, g.t2), flush=True)
    def raws(g, y, d):
        """weekly price tables of the component remainders"""
        f = g.f; b = f.b; e = f.e; p = g.p; den = Q * e.DA; raws = sorted(b.raw[p], key=lambda r: -r['lot']); assert [int(r['lot']) for r in raws] == [620, 56, 30]; use = [int(r['use'].get((p, k), 0)) for k in (0, 1, 4) for r in raws]; assert use[8] == 0; tab_ = np.zeros((52, 706), np.int64); g.s = {}
        for t in range(52):
            o = 0
            for r in raws:
                x = r['weeks'][t]; lot = int(r['lot']); assert x['J0'] == 0; s = max(0, min(int(d[j] * UN // den) for j in x['st'])); g.s[r['kw'], t] = s; tab_[t, o:o + lot] = s * np.arange(lot); o += lot
        return i32(use), i32([620, 56, 30]), i32(np.minimum(tab_, IB))
    def region(g, T1):
        """states with best remainder-free value < T1"""
        r0 = [0]; c0 = []; c1 = []; rb = []; rf = []; rg = []
        for t in range(53):
            sl = slice(g.o[t], g.o[t + 1]); s = g.F2[sl].astype(np.int64) + g.B2[sl]; w = np.flatnonzero(s < T1); i, j = np.divmod(w, g.n[1][t]); c0.append(g.lo[0][t] + i); c1.append(g.lo[1][t] + j); rb.append(g.B2[sl][w]); rf.append(g.F2[sl][w]); rg.append(g.Gf[0][g.go[0][t] + i] + g.Gf[1][g.go[1][t] + j]); r0.append(r0[-1] + len(w))
        return i64(r0), i64(np.concatenate(c0)), i64(np.concatenate(c1)), i32(np.concatenate(rb)), i32(np.concatenate(rf)), i32(np.concatenate(rg))
    def solve(g, y, d, extra, back=False, verbose=True):
        """exact value with remainders, searching values below z2 + extra. Returns (bound in cost units, exact?, plan)"""
        if g.empty: return F(g.T0, UN), False, None
        t1 = time.time(); T1 = min(g.T0, g.z2 + int(extra * UN)); R = g.region(T1); sz = np.diff(R[0]); use, lot, tb = g.raws(y, d); out = np.zeros(1, np.int32); qo = i64(np.r_[0, np.cumsum([len(q) for q in g.Q4])]); Q4 = i32(np.concatenate(g.Q4)); keep = np.zeros(int(sz.sum()) * NC, np.int32) if back else None; ko = i64(R[0] * NC)
        flib().full(52, NC, *map(P_, R), P_(g.Pf), P_(g.po), P_(g.p0), P_(g.p1), P_(Q4), P_(qo), P_(use), P_(lot), P_(tb), 706, P_(i32([0, 620, 676])), T1, P_(out), P_(keep) if back else None, P_(ko)); ex = int(out[0]) < IB; v = g.z2 + int(out[0]) if ex else T1
        if verbose: print('plant %d with remainders %s %.2f (without %.2f)  states per week max %d mean %d  %.1fs' % (g.p, 'value' if ex else 'at least', v / UN, g.z2 / UN, sz.max(), sz.mean(), time.time() - t1), flush=True)
        plan = None
        if back and ex:
            plan = []; s = 0; c = 0; V = keep; r0, c0, c1, rb, rf, rg = R; left = int(out[0])
            for t in range(52):
                a, z = r0[t + 1], r0[t + 2]; x0 = c0[a:z] - c0[r0[t] + s]; x1 = c1[a:z] - c1[r0[t] + s]; ok = np.flatnonzero((x0 >= 0) & (x1 >= 0) & (x0 < g.p0[t]) & (x1 < g.p1[t])); pc = g.P[t][x0[ok], x1[ok]].astype(np.int64); q = g.Q4[t]; best = None
                for i, w in zip(ok, pc):
                    if w >= IB: continue
                    h = w + int(rg[a + i]) + int(rb[a + i]) - int(rb[r0[t] + s]); v_ = V[(a + i) * NC + (c + np.arange(len(q))) % NC].astype(np.int64) + q + h; u = int(v_.argmin())
                    if best is None or v_[u] < best[0]: best = (int(v_[u]), int(i), u)
                assert best and best[0] == left, (t, best, left); i, u = best[1:]; plan.append((int(x0[i]), int(x1[i]), u)); s = i; c = (c + u) % NC; left = int(V[(a + i) * NC + c])
        return F(v, UN), ex, plan
