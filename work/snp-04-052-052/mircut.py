"""Mixed-integer rounding on the demand side. Everything sold from the shipments up to week t+1 was finished up to week t:
    size*C_t >= sum of the chosen sales p.   The chosen sales are split into groups with an upper bound: all sales of one demand (<= d_n),
or all remaining sales to one customer in one week (<= weekly sales limit). With U = sum of the group bounds, k = ceil(U/size), r = U - size*(k-1):
    r*C_t + (U - chosen sales) >= r*k."""
from core import *
def setup(c, A):
    if hasattr(c, 'mir'): return c.mir
    s = c.s; m = c.m; fg = [k for k in range(len(s.chains)) if s.kind[k] == 'FG']; out = []; bydc = collections.defaultdict(list)
    for (dc, k, reach, d, lc, cp, i3) in list(A.ind) + [x for x, _ in A.fix]:
        k_, lag, ps, lost, parts = A.opt[i3]; assert k_ == k; bydc[dc].append((i3, d, lost, sorted((t - lag, p) for t, p in parts), k, cp))
    for q, k in enumerate(fg):
        ch = s.chains[k]; x = {}; dcs = set(); lags = set(); safe = {}
        for t, i in enumerate(ch):
            assert m.lo[i] == m.hi[i] == 0
            for j, v in s.rows[i]:
                if m.isint[j]: x.setdefault(t, []).append(j); size = v
                for i2, v2 in m.col[j]:
                    if i2 in s.chain and s.kind[s.chain[i2]] == 'DC': dcs.add(s.chain[i2]); lags.add(s.t[i2] - t); assert v2 == 1 and v == -1
        assert len(dcs) == 1 and len(lags) == 1; dem = sorted(bydc[min(dcs)], key=lambda q_: (q_[4], q_[3])); cust = collections.defaultdict(list)
        for n, q_ in enumerate(dem): cust[q_[4]].append(n)
        for t, i in enumerate(s.chains[min(dcs)]):                 # depot stock + shortage - excess = target
            for j, v in s.rows[i]:
                if v != -1: continue
                for i2, v2 in m.col[j]:
                    r2 = s.rows[i2]
                    if i2 in s.chain or len(r2) != 3 or m.lo[i2] != m.hi[i2] or not m.lo[i2]: continue
                    sh = [q_ for q_, v3 in r2 if v3 == 1 and q_ != j]; ex = [q_ for q_, v3 in r2 if v3 == -1]
                    if v2 == 1 and len(sh) == len(ex) == 1 and len(m.col[sh[0]]) == len(m.col[ex[0]]) == 1: safe[t] = (j, sh[0], m.lo[i2])
        out.append(dict(safe=safe, q=q, k=k, size=size, x=x, lag=lags.pop(), dem=dem, cust=cust))
    c.mir = out; return out
def make(r, t, S1, W1, W2=(), ss=False):
    """S1: demands bounded by their quantity, W1: (customer, ship week <= last) bounded by the weekly limit, W2: (customer, later ship week):
    late sales of the demands in S1 are at most the weekly limit;  ss: depot stock target included.
    size*C_t + v >= U,  v = lost + late sales outside W2 + unused weekly limits of W1 + stock shortage"""
    last = t + r['lag']; S1 = set(S1); W1 = set(W1); W2 = set(W2); dem = r['dem']; U = sum((dem[n][1] for n in S1), F(0)); d = {}
    if ss: U += r['safe'][last][2]; d[r['safe'][last][1]] = F(1)
    for k, sw in W1 | W2:
        cp = {dem[n][5] for n in r['cust'][k]}; assert len(cp) == 1 and (sw <= last) == ((k, sw) in W1)
        U += min(cp) if (k, sw) in W1 else -min(cp)
    U = F(math.floor(U * 65536), 65536); k_ = math.ceil(U / r['size']); rr = U - r['size'] * (k_ - 1); lo = rr * k_
    if rr == r['size'] or rr < F(1, 20) or k_ <= 0: return None
    for k, sw in W1:
        lo -= dem[r['cust'][k][0]][5]
        for n in r['cust'][k]:
            if n in S1: continue
            for w, p in dem[n][3]:
                if w == sw: d[p] = F(-1)
    for n in S1:
        d[dem[n][2]] = F(1)
        for w, p in dem[n][3]:
            if w > last and (dem[n][4], w) not in W2: d[p] = F(1)
    for w in r['x']:
        if w <= t:
            for j in r['x'][w]: d[j] = rr
    tag = 'M%d,%d,%d' % (r['q'], t, zlib.crc32(repr((sorted(S1), sorted(W1), sorted(W2), ss)).encode())); INFO[tag] = (r['q'], t, sorted(S1), sorted(W1), sorted(W2), ss); return d, lo, tag
import zlib
INFO = {}
def choose(r, last, f, zc):
    """best groups for fractional part f: maximise (1-f)*U - v. For a fixed S1 every week group is decided on its own; S1 is enumerated per
    cluster of demands with common sales weeks (local search for clusters of more than 8)."""
    dem = r['dem']; S1 = set(); W1 = set(); W2 = set(); e = 1 - f
    for k, ns in r['cust'].items():
        ns = [n for n in ns if dem[n][3] and dem[n][3][0][0] <= last]; cl = []; end = -9
        for n in ns:                                             # sorted by first ship week
            w0, w1_ = dem[n][3][0][0], dem[n][3][-1][0]
            if w0 <= end: cl[-1].append(n)
            else: cl.append([n])
            end = max(end, w1_)
        for q in cl:
            cp = float(dem[q[0]][5]); fl = {n: [(w, zc.get(p, 0.0)) for w, p in dem[n][3]] for n in q}; base = {n: e * float(dem[n][1]) - zc.get(dem[n][2], 0.0) - sum(v for w, v in fl[n] if w > last) for n in q}
            if len(q) == 1 and base[q[0]] > e * float(dem[q[0]][1]) - 1e-9: S1.add(q[0]); continue
            wk = sorted({w for n in q for w, _ in fl[n]})
            def val(s1):
                g = sum(base[n] for n in s1); w1 = []; w2 = []
                for w in wk:
                    if w > last:
                        h = sum(v for n in s1 for w_, v in fl[n] if w_ == w) - e * cp
                        if h > 1e-9: g += h; w2.append(w)
                    else:
                        h = sum(v for n in q if n not in s1 for w_, v in fl[n] if w_ == w) - f * cp
                        if h > 1e-9: g += h; w1.append(w)
                return g, w1, w2
            if len(q) <= 8: best = max((val({q[i] for i in range(len(q)) if b >> i & 1}) + ({q[i] for i in range(len(q)) if b >> i & 1},) for b in range(1 << len(q))), key=lambda x: x[0])
            else:
                best = None
                for s1 in ({n for n in q if base[n] > 0}, set(), set(q)):
                    cur = val(s1) + (s1,)
                    while True:
                        nx = max((val(cur[3] ^ set(h)) + (cur[3] ^ set(h),) for g_ in (1, 2) for h in itertools.combinations(q, g_)), key=lambda x: x[0])
                        if nx[0] <= cur[0] + 1e-7: break
                        cur = nx
                    if best is None or cur[0] > best[0]: best = cur
            S1 |= best[3]; W1 |= {(k, w) for w in best[1]}; W2 |= {(k, w) for w in best[2]}
    return S1, W1, W2
def separate(c, A, z, zc, weeks=range(1, 51), tol=1e-3):
    out = []
    for r in setup(c, A):
        C = 0.0; sz = float(r['size'])
        for t in range(52):
            C += sum(z[j] for j in r['x'].get(t, []))
            if t not in weeks: continue
            f = C - math.floor(C + 1e-7); last = t + r['lag']
            if f < 1e-3 or f > 1 - 1e-3 or C > 1.2 * sum(float(q[1]) for q in r['dem'] if q[3] and q[3][0][0] <= last) / sz + 20: continue
            S1, W1, W2 = choose(r, last, f, zc); ss = last in r['safe'] and float(r['safe'][last][2]) * (1 - f) > z[r['safe'][last][1]]; q = make(r, t, S1, W1, W2, ss)
            if q is None: continue
            v = float(q[1]) - sum(float(w) * (zc[j] if j in zc else z[j]) for j, w in q[0].items())
            if v > tol * sz: out.append((v, q))
    return out
def values(A, sol):
    v = {j: sol[q] for j, q in A.ocol.items()}; v.update({j: float(x) for j, x in A.const.items()}); return v
def loop(c, rounds=25, log=True, tight=1e-9):
    """add violated usage cuts, demand cuts and hull facets to c.active until none is left"""
    import agg, usecut
    A = agg.build(c, all_ind=True, verbose=False); g = highs(A.m, threads=1); g.setOptionValue('output_flag', False); c.add(g, [agg.cut(A, q) for q in c.active]); g.run(); o0 = g.getInfo().objective_function_value; have = {q[2] for q in c.active}; P = c.mat(); used = np.zeros(len(c.pool), bool); added = []; n0 = len(c.active)
    for it in range(rounds):
        sol = np.array(g.getSolution().col_value); z = np.zeros(c.s.n); z[A.old] = sol[:len(A.old)]; zc = values(A, sol); M = [q for v, q in separate(c, A, z, zc) if q[2] not in have]; new = M + [q for q in usecut.cuts(c, z=z) if q[2] not in have]; have |= {q[2] for q in new}; v = c.plo - P @ z; hp = np.flatnonzero((v > 1e-6 * c.psc) & ~used); used[hp] = True
        if not new and not len(hp): break
        add = new + [c.pool[k] for k in hp]; added += add; c.add(g, [agg.cut(A, q) for q in add]); g.run()
        if log: print('cut round %d: demand %d usage %d hull %d LP %.4f' % (it, len(M), len(new) - len(M), len(hp), g.getInfo().objective_function_value), flush=True)
    sl = np.array(g.getSolution().row_value)[-len(added):] if added else []; keep = []
    for q, a in zip(added, sl):
        lo = float(agg.cut(A, q)[1])
        if a - lo < 1e-6 * max(1, abs(lo)) + 0.02 * (q[2][0] == 'M'): keep.append(q)
    c.active = c.active + keep; c.mirA = A
    if log: print('cut loop: LP %.2f -> %.2f, kept %d of %d' % (o0, g.getInfo().objective_function_value, len(keep), len(added)), dict(collections.Counter(q[2][0] for q in keep)), flush=True)
