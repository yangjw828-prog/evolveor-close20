"""Late weeks of one plant (products 0, 1, 4 and their three private components) by exact dynamic programming, turned into one valid inequality:
  sum_{t>=t0} [ line costs at prices + s_rt * stock_rt ] + size*P_t0*(earlier batches) + 100 * sum_{t>=t0} v_kt  >=  g + constants
where  size*C_t + v_t >= R_t (v: lost or late sales, unused weekly limits, stock shortage as in mircut.py, W2 empty)."""
import ctypes, subprocess, tempfile
from blocks import *
import mircut
NC = 8680; FOLD = 240; UN = 1000; IB = 10 ** 9; SCL = 1024; LAM = {}
def rlib():
    if not hasattr(rlib, 'L'):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rdp.cpp'); so = os.path.join(tempfile.mkdtemp(), 'rdp.so'); subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', so, src]); rlib.L = ctypes.CDLL(so)
    return rlib.L
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); i32 = lambda x: np.ascontiguousarray(np.array(x, np.int32)); i64 = lambda x: np.ascontiguousarray(np.array(x, np.int64))
def reach(r, last, skip=frozenset()):
    """groups (S1, W1) of smallest total bound that contain every sale shipped up to week last; returns (bound, S1, W1)"""
    dem = r['dem']; S1 = set(); W1 = set(); U = F(0)
    for k, ns in r['cust'].items():
        ns = [n for n in ns if n not in skip and dem[n][3] and dem[n][3][0][0] <= last]; cl = []; end = -9
        for n in ns:
            if dem[n][3][0][0] <= end: cl[-1].append(n)
            else: cl.append([n])
            end = max(end, dem[n][3][-1][0])
        for q in cl:
            cp = dem[q[0]][5]; wk = {n: frozenset(w for w, _ in dem[n][3] if w <= last) for n in q}
            if all(dem[n][1] <= cp for n in q) and len(q) == 1: S1.add(q[0]); U += dem[q[0]][1]; continue
            def val(o): return sum((dem[n][1] for n in q if n not in o), F(0)) + cp * len(frozenset().union(*[wk[n] for n in o]) if o else ())
            if len(q) <= 7: best = min((val(o), i, o) for i, o in enumerate(frozenset(x for b_, x in enumerate(q) if a >> b_ & 1) for a in range(1 << len(q))))
            else:
                best = None
                for o in (frozenset(), frozenset(n for n in q if dem[n][1] > cp * len(wk[n])), frozenset(q)):
                    cur = val(o)
                    while True:
                        nx = min(((val(o ^ set(h)), i, o ^ frozenset(h)) for g_ in (1, 2) for i, h in enumerate(itertools.combinations(q, g_))), key=lambda x: x[:2])
                        if nx[0] >= cur: break
                        cur, _, o = nx
                    if best is None or cur < best[0]: best = (cur, 0, o)
            U += best[0]; S1 |= set(q) - best[2]; W1 |= {(k, w) for n in best[2] for w in wk[n]}
    return U, S1, W1
class Late:
    def __init__(L, b, t0, T=51):
        L.b = b; L.t0 = t0; L.T = T; e = b.e; L.mir = mircut.setup(e.c, e.A); s = e.c.s; m = e.m; L.R = {}; L.V = {}; L.stock = {}; L.old = {}; L.vc = {}
        for q, k in enumerate(b.fg):
            if q % 5 not in (0, 1, 3): continue
            r = L.mir[q]; assert r['k'] == k; L.old[q] = frozenset(n for n, x in enumerate(r['dem']) if not x[3] or x[3][-1][0] <= t0 - 1 + r['lag'])
            for t in range(t0, T):
                last = t + r['lag']; U, S1, W1 = reach(r, last, L.old[q]); sf = r['safe'].get(last); U += sf[2] if sf else 0; L.R[q, t] = F(math.floor(U * 65536), 65536); L.V[q, t] = (S1, W1, sf[1] if sf else None)
            for t, i in enumerate(s.chains[k]):
                for j, v in s.rows[i]:
                    if not m.isint[j] and v == -1 and m.cost[j] == 0: L.stock[q, t] = j
    def prices(L, y, extra=()):
        """reduced prices with every line row removed; FG price path P per product rebuilt with slopes in [0,100]"""
        b = L.b; e = b.e; y1 = y.copy()
        for q in range(e.ncut):
            if e.ext[q][3][0] == 'D': y1[e.M + q] = 0
        val, d = b.prices(y1, {}); mu = collections.defaultdict(F); dl = collections.defaultdict(F)
        for q in range(e.ncut):
            t = e.ext[q][3]
            if t[0] == 'M' and y[e.M + q] > 0: a, w = map(int, t[1:].split(',')[:2]); mu[a, w] += next(v for j, v in e.ext[q][0].items() if e.m.isint[j]) * F(int(y[e.M + q]), Q)
            if t[0] == 'D' and y[e.M + q] > 0:
                w = F(int(y[e.M + q]), Q) * SCL
                for k_, l_ in LAM[t].items(): dl[k_] += w * l_
        for tag, w in extra:                                     # late cuts that are in the LP but not in the engine: (tag, dual of the row in cost units)
            for k_, l_ in LAM[tag].items(): dl[k_] += F(w) * l_
        lam = {}; d = d.copy(); den = Q * e.DA; adj = {}
        for q in range(20):
            if q % 5 not in (0, 1, 3): continue
            size = L.mir[q]['size']; raw = [F(int(d[L.stock[q, t]]), den) + mu[q, t] / size if t < 51 and (q, t) in L.stock else F(0) for t in range(52)]; P = F(0); Pr = F(0)
            for t in range(51, L.t0 - 1, -1):
                Pr += raw[t]; lam[q, t] = F(round(max(raw[t] + dl[q, t], F(0)) * SCL), SCL) if t < L.T else F(0); P += lam[q, t]; L.vc[q, t] = max(F(100), F(math.ceil(lam[q, t])))
                for j in L.mir[q]['x'].get(t, []): d[j] += int(size * (Pr - P) * den) if (size * (Pr - P) * den).denominator == 1 else math.floor(size * (Pr - P) * den)
                adj[q, t] = P
        return d, lam, adj
    def points(L, p, t, tab, prods, cap):
        T_ = None
        for l in L.b.line[p, t]:
            if l['prods'] != prods: continue
            mn, pts, cs = tab[l['ints']]; a = pts[0].astype(np.int64) * 1000 + (pts[1] if len(pts) == 2 else 0); c = np.minimum(cs // (MU // UN), IB).astype(np.int64); ok = c <= cap; a = a[ok]; c = c[ok]
            if T_ is None: T_ = (a, c); continue
            k = (T_[0][:, None] + a[None, :]).ravel(); w = (T_[1][:, None] + c[None, :]).ravel(); ok = w <= cap; k = k[ok]; w = w[ok]; o = np.lexsort((w, k)); k = k[o]; w = w[o]; f = np.r_[True, k[1:] != k[:-1]]; T_ = (k[f], w[f])
        o = np.argsort(T_[1], kind='stable'); return T_[0][o] // 1000, T_[0][o] % 1000, T_[1][o]
    def solve(L, p, d, lam, tab, cap=400, cap4=400, W=(48, 40), up=(330, 200), down=30, z=None, zc=None, phi=((F(0), F(1)), (F(0), F(1))), s5=None, verbose=True, start=None):
        """phi: range of the fractional part of (sales of demands that expired before week t0)/size, per product; s5: its integer part mod 5 (None: the 30-lot component is dropped)"""
        b = L.b; e = b.e; t0, T = L.t0, L.T; n = T - t0; lib_ = rlib(); den = Q * e.DA; tt = time.time(); mic = lambda j: int(d[j] * UN // den); filler = all(lam[p * 5 + 1, t] == 0 for t in range(t0, T)); off = [0]; x0 = []; x1 = []; pc = []; off4 = [0]; x4 = []; pc4 = []
        for t in range(t0, T):
            a, b_, c = L.points(p, t, tab, (0, 1), cap * UN); x0.append(a); x1.append(b_); pc.append(c); off.append(off[-1] + len(c)); a, _, c = L.points(p, t, tab, (4,), cap4 * UN); x4.append(a); pc4.append(c); off4.append(off4[-1] + len(c))
        size = [L.mir[p * 5 + k]['size'] for k in (0, 1)]; R = [[L.R[p * 5 + k, t] / size[k] for t in range(t0, T)] for k in (0, 1)]
        def cen(k, t): return math.ceil(R[k][t])
        # week-end windows: a few batches below the requirement (or below the LP path when it is behind), the rest above
        lo = []
        for k in (0, 1):
            C = 0.0; path = {}
            if z is not None:
                old = sum(zc.get(q_, 0.0) for n_ in L.old[p * 5 + k] for _, q_ in L.mir[p * 5 + k]['dem'][n_][3]) / float(size[k])
                for t in range(52): C += sum(z[j] for j in L.mir[p * 5 + k]['x'].get(t, [])); path[t] = C - old
            q = [min(cen(k, t - t0), math.floor(path[t]) if z is not None else 10 ** 9) - 3 for t in range(t0, T)]; q = [min(q[i:]) + math.floor(phi[k][0]) for i in range(n)]; lo.append([q[0]] + q)
        n0, n1 = W[0], (2 if filler else W[1]); lo0, lo1 = lo
        lo0[0] = lo0[1] - int(x0[0].max()); lo1[0] = lo1[1] - int(x1[0].max()); s0 = lo0[1] + n0 - int(x0[0].min()) - lo0[0] + 1; s1 = lo1[1] + n1 - int(x1[0].min()) - lo1[0] + 1
        if start: lo0[0] = start[0]; lo1[0] = start[1]
        h0 = [v - down for v in lo0]; h1 = [v - down for v in lo1]; m0 = up[0] + down; m1 = 1 if filler else up[1] + down
        def G(k, base, cnt):
            out = np.zeros((n, cnt), np.int64)
            for i in range(n):
                l = lam[p * 5 + k, t0 + i]; vc = L.vc[p * 5 + k, t0 + i]; r = R[k][i] * size[k]
                for a in range(cnt):                              # net batches = base + a - phi, phi in [f0, f1]: smallest cost over the range
                    x0_, x1_ = (size[k] * (base[i + 1] + a - f_) - r for f_ in (phi[k][1], phi[k][0])); out[i, a] = min(IB // 2, math.floor((l * x0_ if x0_ > 0 else (l - vc) * x1_ if x1_ < 0 else 0) * UN))
            return i32(out)
        G0 = G(0, lo0, n0); G1 = G(1, lo1, n1 if not filler else 1); H0 = G(0, h0, m0); H1 = G(1, h1, m1)
        def top(k, h, mm): return i32([min(IB // 2, sum(math.floor(lam[p * 5 + k, t0 + j] * size[k] * max(F(0), h[i + 1] + mm - phi[k][1] - R[k][j]) * UN) for j in range(i, n))) for i in range(n)])
        top0 = top(0, h0, m0); top1 = top(1, h1, m1) if not filler else i32(np.full(n, IB)); bot0 = i32(H0[:, 0]); bot1 = i32(H1[:, 0]) if not filler else i32(np.full(n, IB))
        clip = i32(np.full(n, cap * UN)); clip4 = i32(np.full(n, cap4 * UN)); HE = np.zeros((n, m0, m1), np.int32); SM = np.zeros_like(HE); HS = np.zeros((m0, m1), np.int32); a_ = [i32(off), i32(np.concatenate(x0)), i32(np.concatenate(x1)), i32(np.concatenate(pc))]
        lib_.wide(n, m0, m1, int(filler), *map(P_, a_), P_(i64(h0)), P_(i64(h1)), P_(H0), P_(H1), P_(top0), P_(top1), P_(bot0), P_(bot1), P_(clip), P_(HE), P_(SM), P_(HS)); tw = time.time() - tt
        raws = sorted(b.raw[p], key=lambda r: -r['lot']); assert [int(r['lot']) for r in raws] == [620, 56, 30]; use = [int(r['use'].get((p, k), 0)) for k in (0, 1, 4) for r in raws]; assert use[8] == 0; TL = 706; tab_ = np.zeros((n, TL), np.int64); pr = {}
        for i in range(n):
            o = 0
            for r in raws:
                x = r['weeks'][t0 + i]; assert x['J0'] == 0 and x['st']; s = max(0, min(mic(j) for j in x['st'])); lot = int(r['lot']); s = 0 if lot == 30 and s5 is None else s; pr[r['kw'], t0 + i] = s; tab_[i, o:o + lot] = s * (np.roll(np.arange(lot), 24 * s5 % 30) if lot == 30 and s5 else np.arange(lot)); o += lot
        keep = np.zeros((n, n0, n1, NC), np.int32) if start else None; first = np.zeros((n0, n1, NC), np.int32) if start else None; out = np.zeros(1, np.int32); vm = np.zeros(2 * n, np.int32); sh = i32([6810 * k % NC for k in range(2000)]); assert (22 * 6810 - 6600) % 620 == 0 and (33 * 6810 - 450) % 56 == 0 and (22 * FOLD - 9000) % 620 == 0 and (33 * FOLD - 1200) % 56 == 0
        lib_.solve(n, n0, n1, int(filler), NC, *map(P_, a_), P_(i32(off4)), P_(i32(np.concatenate(x4))), P_(i32(np.concatenate(pc4))), P_(i64(lo0)), P_(i64(lo1)), P_(G0), P_(G1), P_(HE), P_(i64(h0)), P_(i64(h1)), m0, m1, P_(SM), P_(top0), P_(top1), P_(bot0), P_(bot1), P_(i32(use)), P_(i32([620, 56, 30])), P_(i32(tab_)), TL, P_(i32([0, 620, 676])), P_(clip), P_(clip4), P_(sh), FOLD, P_(out), P_(vm), P_(keep) if start else None, P_(first) if start else None, s0, s1)
        if start:                                                 # follow the best path from a given state (C0, C1, C4)
            C0, C1, C4 = start[:3]; c = (C4 + (6810 * (C1 // 2) if filler else 0)) % NC; i = 0; j = C1 % 2 if filler else 0; tot = first[i, j, c] / UN; plan = {}
            for w in range(n):
                a, b_, cc = x0[w], x1[w], pc[w]; a4, c4 = x4[w], pc4[w]; i2 = C0 + a - lo0[w + 1]
                if filler: j2 = (C1 + b_) % 2; sh_ = 6810 * ((C1 + b_) // 2)
                else: j2 = C1 + b_ - lo1[w + 1]; sh_ = 0 * b_
                f0 = np.maximum(0, (i2 - n0 + 5) // 5); i2 = i2 - 5 * f0; f1 = np.maximum(0, (j2 - n1 + 2) // 2); j2 = j2 - 2 * f1; sh_ = sh_ + FOLD * f0 + 6810 * f1; ok = (i2 >= 0) & (j2 >= 0)
                if not ok.any(): return None
                a, b_, cc, i2, j2, sh_ = a[ok], b_[ok], cc[ok], i2[ok], j2[ok], sh_[ok]; val = cc[:, None].astype(np.int64) + c4[None, :] + keep[w][i2[:, None], j2[:, None], (sh_[:, None] + C4 + a4[None, :]) % NC]; u, v = divmod(int(val.argmin()), len(a4)); plan[t0 + w] = (int(a[u]), int(b_[u]), int(a4[v])); C0 += int(a[u]); C1 += int(b_[u]); C4 += int(a4[v])
            if verbose: print('plant %d path from given state: value %.2f, free start %.2f  %.0fs' % (p, tot, out[0] / UN, time.time() - tt), flush=True)
            return tot, plan
        # starts outside the window use the wide grid, starts outside the wide grid its edges
        hs = HS.copy(); a0 = lo0[0] - h0[0]; b0 = 0 if filler else lo1[0] - h1[0]; hs[a0:, b0:] = IB; far = min(int(hs.min()), int(bot0[0]), int(bot1[0]), cap * UN + int(vm[n])); g = min(int(out[0]), far)
        if verbose: print('plant %d weeks %d-%d filler %s points %d/%d  DP %.2f  outside %.2f  without remainders %.2f  -> %.2f   (%.0fs, wide %.0fs)' % (p, t0, T - 1, filler, off[-1], off4[-1], out[0] / UN, far / UN, HS.min() / UN, g / UN, time.time() - tt, tw), 'week values', [int(v / UN) for v in vm[:n:6]], flush=True)
        return F(g, UN), pr
    def cut(L, p, d, lam, tab, g, pr, tag):
        """the inequality over the original columns"""
        b = L.b; e = b.e; den = Q * e.DA; t0, T = L.t0, L.T; co = collections.defaultdict(F); rhs = g; mic = lambda j: F(int(d[j] * MU // den), MU)
        for t in range(t0, T):
            for q in b.line[p, t]:
                if q['prods'] == (2, 3): continue
                rhs += F(tab[q['ints']][0], MU)
                for j in q['ints'] + (q['o'],) + ((q['u'],) if q['u'] is not None else ()): co[j] += mic(j)
            for x in b.raw[p]:
                for j in x['weeks'][t]['st']: co[j] += F(pr[x['kw'], t], UN)
        for k in (0, 1):
            r = L.mir[p * 5 + k]; S = F(0); suf = {}; old = L.old[p * 5 + k]
            for t in range(T - 1, t0 - 1, -1): S += lam[p * 5 + k, t]; suf[t] = S
            for n in old:
                for _, q in r['dem'][n][3]: co[q] -= S
            for t, js in r['x'].items():
                if t < T:
                    for j in js: co[j] += r['size'] * suf[max(t, t0)]
            for t in range(t0, T):
                rhs += lam[p * 5 + k, t] * L.R[p * 5 + k, t]; vc = L.vc[p * 5 + k, t]; S1, W1, sh = L.V[p * 5 + k, t]; last = t + r['lag']; dem = r['dem']; co[sh] += vc if sh is not None else 0
                for c_, w in W1:
                    rhs -= vc * dem[r['cust'][c_][0]][5]
                    for n in r['cust'][c_]:
                        if n not in S1 and n not in old:
                            for sw, q in dem[n][3]:
                                if sw == w: co[q] -= vc
                for n in S1:
                    co[dem[n][2]] += vc
                    for sw, q in dem[n][3]:
                        if sw > last: co[q] += vc
        LAM[tag] = {(p * 5 + k, t): lam[p * 5 + k, t] for k in (0, 1) for t in range(t0, T)}; return {j: v * SCL for j, v in co.items() if v and j is not None}, F(math.floor(rhs * SCL)), tag      # row scaled by SCL: integer coefficients on the sales columns
