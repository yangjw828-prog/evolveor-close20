"""Lagrangian bound with exact plant blocks.

All rows except the line load rows (and the 0/minimum-lot rows of the batches) are priced with a dual vector y. What is left splits into
  * one small lattice problem per line, shift and week (batches of one or two products, overtime, underload), solved by enumeration;
  * per plant: warehouse + plant stock of a component bought in lots satisfies  stock = J0 + lot*N - usage(cumulative batches), N integer,
    hence stock >= (J0 - usage) mod lot. A dynamic programme over the cumulative batches of products 1, 2, 5 pays the reduced price of
    that stock in every week on top of the line costs.
Everything is evaluated in integers (micro cost units, rounded down)."""
import ctypes, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from strong import *
MU = 10 ** 6; SC = 2 * 10 ** 7; BIG = 4 * 10 ** 18
def lib():
    if not hasattr(lib, 'L'):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dp.cpp'); so = os.path.join(tempfile.mkdtemp(), 'dp.so')
        subprocess.check_call(['g++', '-O3', '-march=native', '-shared', '-fPIC', '-o', so, src]); lib.L = ctypes.CDLL(so); lib.L.solve.restype = ctypes.c_int64
    return lib.L
class Blocks:
    def __init__(b, e, verbose=True):
        b.pool = ThreadPoolExecutor(4); lib(); b.e = e; c = e.c; s = c.s; m = c.m; b.fg = [k for k in range(len(s.chains)) if s.kind[k] == 'FG']; fi = {k: q for q, k in enumerate(b.fg)}; b.T = 52
        b.pk = {}; b.bw = {}; b.fw = {}
        for j in c.kindof:
            if c.kindof[j] != 'P' and not any(i in s.chain and s.kind[s.chain[i]] == 'FG' for i, _ in m.col[j]): continue
            for i, v in m.col[j]:
                if i not in s.chain: continue
                k = s.chain[i]
                if s.kind[k] == 'FG': b.pk[j] = divmod(fi[k], 5); b.fw[j] = s.t[i]
                if s.kind[k] == 'BOM': b.bw[j] = s.t[i]
        shift = collections.Counter(b.fw[j] - b.bw[j] for j in b.pk if j in b.bw); print('batches', len(b.pk), 'finished week - component week', dict(shift), 'without component row', sum(j not in b.bw for j in b.pk))
        b.lag2 = max(shift, key=shift.get)
        for j in b.pk: b.bw.setdefault(j, b.fw[j] - b.lag2)
        b.line = collections.defaultdict(list); b.blockcols = set(); b.zero = set()
        for ints, d in c.lines.items():
            assert all(j in b.pk for j in ints); p = {b.pk[j][0] for j in ints}; assert len(p) == 1; pr = tuple(b.pk[j][1] for j in ints); w = {b.bw[j] for j in ints}; assert len(w) == 1
            L = d['L']; G = d.get('G'); o = next(j for j, _ in s.rows[L] if not m.isint[j]); u = next(j for j, _ in s.rows[G] if not m.isint[j]) if G is not None else None; b.zero.add(L)
            if G is not None: b.zero.add(G)
            r = dict(s.rows[L]); g = dict(s.rows[G]) if G is not None else {}; assert r[o] == -1 and (u is None or g[u] == 1) and all(m.lb[z] == 0 for z in (o, u) if z is not None); assert len(m.col[o]) == 1 and (u is None or len(m.col[u]) == 1)
            if G is not None: assert all(g[j] == r[j] for j in ints)
            bins = [c.minlot(j) for j in ints]; b.line[p.copy().pop(), min(w)].append(dict(ints=ints, prods=pr, a=[r[j] for j in ints], cap=m.hi[L], low=m.lo[G] if G is not None else None, o=o, u=u, bins=bins)); b.blockcols |= set(ints) | {o} | ({u} if u is not None else set())
            for j, (y, _) in zip(ints, bins):
                b.blockcols.add(y); assert not m.cost[y]
                for i, _ in m.col[y]: assert len(s.rows[i]) == 2; b.zero.add(i)
                for i, _ in m.col[j]:
                    if len(s.rows[i]) == 2 and i not in s.chain and i not in (L, G): assert {q for q, _ in s.rows[i]} == {j, y}
        for key in b.line: b.line[key].sort(key=lambda q: (len(q['ints']), q['prods'], float(m.cost[q['ints'][0]])))
        print('line blocks', len(c.lines), 'per plant week', collections.Counter(len(v) for v in b.line.values()), [q['prods'] for q in b.line[0, 5]])
        # component balances
        fixed = {}
        for i in range(s.M):
            if len(s.rows[i]) == 1 and m.lo[i] is not None and m.lo[i] == m.hi[i]: j, v = s.rows[i][0]; fixed[j] = m.lo[i] / v
        for j in range(s.n):
            if m.ub[j] is not None and m.lb[j] == m.ub[j]: fixed[j] = m.lb[j]
        supcap = {}                                              # chain -> list of (set of shipped lots, set of purchases, floor)
        for d, lo, tag in c.cuts: supcap.setdefault(int(tag[3:].split(',')[0]), []).append(({j for j, v in d.items() if v < 0}, {j for j, v in d.items() if v > 0}, -lo, all(v == -1 for v in d.values() if v < 0)))
        b.raw = collections.defaultdict(list); b.shared = []
        for kw, ch in enumerate(s.chains):
            if s.kind[kw] != 'WH': continue
            nxt = [(s.chain[i2], s.t[i2] - t) for t, i in enumerate(ch) for j, v in s.rows[i] if v == -1 and not m.isint[j] for i2, v2 in m.col[j] if i2 in s.chain and s.kind[s.chain[i2]] == 'BOM']; kb, lag = collections.Counter(nxt).most_common(1)[0][0]; cb = s.chains[kb]
            use = {}
            for i in cb:
                for j, v in s.rows[i]:
                    if m.isint[j]: use[b.pk[j]] = -v
            plants = {p for p, _ in use}; agg = collections.defaultdict(F); rhs = F(0); lots = {abs(v) for i in ch for j, v in s.rows[i] if m.isint[j]}; assert len(lots) == 1; lot, = lots; weeks = []; nmax = None
            for t in range(len(cb)):
                add = [cb[t]] + ([ch[t - lag]] if 0 <= t - lag < len(ch) else [])
                for i in add:
                    rhs += m.lo[i]
                    for j, v in s.rows[i]: agg[j] += v
                oth = {j: v for j, v in agg.items() if v and not m.isint[j]}; st = [j for j in oth if oth[j] == -1 and j not in fixed]; J0 = -rhs + sum((v * fixed[j] for j, v in oth.items() if j in fixed), F(0)); bad = [j for j in oth if j not in fixed and oth[j] != -1]
                S_ = {j for j, v in agg.items() if v == lot and m.isint[j]}; cap = None
                for ships, buys, fl, ok in sum(supcap.values(), []):
                    if ok and S_ and S_ <= ships and not buys: cap = fl if cap is None else min(cap, fl)
                if not S_: cap = 0
                if bad or len(st) > 2: print('component', kw, 'week', t, 'unexpected', [(m.cname[j], float(v)) for j, v in oth.items() if j not in fixed][:6])
                weeks.append(dict(J0=J0, st=st, nmax=cap, S=S_))
            q = dict(kw=kw, kb=kb, lot=lot, use=use, weeks=weeks); (b.raw[min(plants)] if len(plants) == 1 else b.shared).append(q)
            if verbose: print('component', kw, 'lot', lot, 'plants', sorted(plants), 'lag', lag, 'use', {k: float(v) for k, v in use.items()}, 'J0', [round(float(x['J0']), 3) for x in weeks[:8]], 'nmax', [x['nmax'] and int(x['nmax']) for x in weeks[:12]], 'stock cols', [len(x['st']) for x in weeks[:4]])
        b.zero = np.array(sorted(b.zero)); b.hullrows = np.array([e.M + q for q in range(e.ncut) if e.ext[q][3] in ('H', 'V')], dtype=int); b.ctag = {}
        for q in range(e.ncut, len(e.ext)):
            t = e.ext[q][3]; k, w = t[1:].split(',')
            if t[0] == 'C': b.ctag[e.n + q] = (int(k), int(w))
        b.bc = np.array(sorted(b.blockcols)); print('blocks ready', len(b.bc), 'block columns', flush=True)
    def prices(b, y, box):
        """dual value of the priced rows, reduced prices of all columns (exact), contribution of the columns outside the blocks"""
        e = b.e; y = y.copy(); y[b.zero] = 0; y[b.hullrows] = 0; lo, hi, nlo, nhi, L, U = e.LO, e.HI, e.nlo, e.nhi, e.L, e.Uu
        lo, hi, nlo, nhi, L, U = (x.copy() for x in (lo, hi, nlo, nhi, L, U))
        for k, (l, u) in box.items():
            if k >= e.n: r = e.M + k - e.n; nlo[r] = l is None; nhi[r] = u is None; lo[r] = 0 if l is None else int(l) * e.DB; hi[r] = 0 if u is None else int(u) * e.DB
            else: L[k] = int(l) * e.DB; U[k] = int(u) * e.DB
        y = np.where(((y > 0) & nlo) | ((y < 0) & nhi), 0, y); yo = y.astype(object); nz = np.flatnonzero(y); val = int(np.sum(yo[nz] * np.where(y[nz] > 0, lo[nz], hi[nz]))) * e.DA
        d = e.cost.copy(); d[e.pos] = d[e.pos] - np.add.reduceat(e.av * yo[e.ri], e.st); neg = d < 0; pos = d > 0; neg[b.bc] = False; pos[b.bc] = False
        if ((neg & e.bad_u) | (pos & e.bad_l)).any(): return None
        val += int(np.sum(d[neg] * U[neg])) + int(np.sum(d[pos] * L[pos])); return F(val, Q * e.DA * e.DB) + e.m.offset, d
    def tables(b, d, box, cap):
        e = b.e; m = e.m; mic = lambda j: int(d[j] * MU // (Q * e.DA)); out = {}
        for key, ls in b.line.items():
            for q in ls:
                rg = []
                for j, (y, w) in zip(q['ints'], q['bins']):
                    l, u = box.get(j, (m.lb[j], m.ub[j])); yl, yu = box.get(y, (0, 1)); v = np.arange(int(l), int(u) + 1); v = v[((v == 0) & (yl == 0)) | ((v >= w) & (yu == 1))]; rg.append(v)
                # loads in units of 1/SC hours: rounded down where overtime is paid, rounded up where underload is paid
                g = np.meshgrid(*rg, indexing='ij'); pts = [x.ravel() for x in g]; alo = sum(math.floor(k * SC) * x for k, x in zip(q['a'], pts)); ahi = sum(math.ceil(k * SC) * x for k, x in zip(q['a'], pts)); cost = sum(mic(j) * x for j, x in zip(q['ints'], pts)); ok = np.ones(len(alo), bool)
                over = np.maximum(0, alo - math.ceil(SC * q['cap'])); co = mic(q['o']); assert 0 <= co < 10 ** 8; cost = cost + over * co // SC; ok &= over <= math.ceil(SC * m.ub[q['o']]) if m.ub[q['o']] is not None else True
                if q['low'] is not None: und = np.maximum(0, math.floor(SC * q['low']) - ahi); cu = mic(q['u']) // 1000; assert 0 <= cu < 10 ** 8; cost = cost + und * cu // (SC // 1000); ok &= und <= math.ceil(SC * m.ub[q['u']]) if m.ub[q['u']] is not None else True
                if not ok.any(): return None
                pts = [x[ok] for x in pts]; cost = cost[ok]; mn = int(cost.min()); keep = np.flatnonzero(cost - mn <= cap); keep = keep[np.argsort(cost[keep], kind='stable')]; out[q['ints']] = (mn, [x[keep] for x in pts], cost[keep] - mn)
        return out
    def plant(b, p, tab, d, box, cap, R, back=False):
        e = b.e; m = e.m; wk = [0]; kind = []; off = [0]; da = []; db = []; cost = []; ref = np.zeros(3, dtype=np.int64); refs = []; stages = []; T = b.T
        for w in range(T):
            for q in b.line[p, w]:
                if q['prods'] == (2, 3): continue
                _, pts, cs = tab[q['ints']]; stages.append((q, pts))
                if len(pts) == 2: kind.append(0); da.append(pts[0] - pts[0][0]); db.append(pts[1] - pts[1][0]); ref[0] += pts[0][0]; ref[1] += pts[1][0]
                else: kind.append(1); da.append(pts[0] - pts[0][0]); db.append(0 * pts[0]); ref[2] += pts[0][0]
                cost.append(cs); off.append(off[-1] + len(cs))
            wk.append(len(kind)); refs.append(ref.copy())
        raws = b.raw[p]; nr = len(raws); s = np.zeros((T, nr), np.int64); base = np.zeros((T, nr), np.int64); phi = np.zeros((T, nr), np.int64); room = np.full((T, nr), BIG, np.int64); coef = np.array([[int(r['use'].get((p, k), 0)) for k in (0, 1, 4)] for r in raws], np.int64); assert all(r['use'].get((p, k), F(0)).denominator == 1 for r in raws for k in (0, 1, 4))
        lo = np.full((T, 3), -BIG, np.int64); hi = np.full((T, 3), BIG, np.int64); ncap = {}
        for k, (l, u) in box.items():
            if k in b.ctag:
                kc, w = b.ctag[k]
                if kc in b.fg:
                    pp, pr = divmod(b.fg.index(kc), 5); w -= b.lag2
                    if pp == p and pr in (0, 1, 4) and 0 <= w < T:
                        z = (0, 1, 4).index(pr)
                        if l is not None: lo[w, z] = max(lo[w, z], int(l) - refs[w][z])
                        if u is not None: hi[w, z] = min(hi[w, z], int(u) - refs[w][z])
        for w in range(T):
            for z, r in enumerate(raws):
                x = r['weeks'][w]; n0 = math.floor(x['J0']); us = int(coef[z] @ refs[w]); base[w, z] = n0 - us; phi[w, z] = int((x['J0'] - n0) * MU)
                s[w, z] = max(0, min(int(d[j] * MU // (Q * e.DA)) for j in x['st'])) if x['st'] else 0
                if x['nmax'] is not None: room[w, z] = math.floor(x['J0'] + r['lot'] * x['nmax']) - us
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p); I32 = lambda x: np.ascontiguousarray(np.array(x, np.int32)); I64 = lambda x: np.ascontiguousarray(np.array(x, np.int64)); arr = [I32(R), I32(wk), I32(kind), I32(off), I32(np.concatenate(da)), I32(np.concatenate(db)), I64(np.concatenate(cost))]
        rest = [I64(s), I64([int(r['lot']) for r in raws]), I64(base), I64(coef), I64(phi), I64(room), I64(lo), I64(hi)]; path = np.zeros(len(kind), np.int32); leave = np.zeros(1, np.int64); wm = np.zeros(T, np.int64); fd = np.zeros(3, np.int64)
        g = lib().solve(T, *map(P, arr), nr, *map(P, rest), ctypes.c_int64(int(cap)), int(back), P(path), P(leave), P(wm), P(fd), None); X = {}
        if back and g < BIG:
            for (q, pts), i in zip(stages, path):
                for j, x in zip(q['ints'], pts): X[j] = int(x[i])
        return int(g), int(leave[0]), wm, X, s, refs
    def bound(b, y, box, cap=20000, R=(40, 40, 14), back=False):
        r = b.prices(y, box)
        if r is None: return None
        val, d = r; tab = b.tables(d, box, cap * MU)
        if tab is None: return 'empty'
        base = val + F(sum(t[0] for t in tab.values()), MU); res = []
        for g, lv, wm, X, s, refs in b.pool.map(lambda p: b.plant(p, tab, d, box, cap * MU, R, back), range(4)): res.append(dict(gain=min(g, lv) / MU, dp=g / MU, leave=lv / MU, X=X, s=s, wm=wm, refs=refs, g=min(g, lv)))
        return base, base + F(sum(q['g'] for q in res), MU), res, d, tab
    def cut(b, p, d, tab, r):
        """valid inequality over the original columns of plant p: priced lines + priced component stock >= DP value"""
        e = b.e; m = e.m; mic = lambda j: int(d[j] * MU // (Q * e.DA)); co = {}; rhs = r['g']
        for w in range(b.T):
            for q in b.line[p, w]:
                if q['prods'] == (2, 3): continue
                rhs += tab[q['ints']][0]
                for j in q['ints'] + (q['o'],) + ((q['u'],) if q['u'] is not None else ()): co[j] = F(mic(j), MU)
            for z, x in enumerate(b.raw[p]):
                for j in x['weeks'][w]['st']:
                    if r['s'][w, z]: co[j] = F(int(r['s'][w, z]), MU)
        return co, F(rhs, MU)
