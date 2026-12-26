"""LP engine: aggregated strengthened LP -> dual vector on the ORIGINAL rows (plus proved cuts and integer expressions),
and an exact integer-arithmetic evaluation of the resulting Lagrangian bound."""
import agg, usecut, mircut
from core import *
THREADS[0] = 1                       # single-threaded HiGHS so that worker processes can be forked safely
INF = highspy.kHighsInf; Q = 10 * 2 ** 32
MS = highspy.HighsModelStatus
def lemmas(c):
    """Supplier chains with several opening orders: minimum of stock + shortage cost over the chain's own rows, proved by a small tree."""
    s, m = c.s, c.m; out = []
    for k, ch in enumerate(s.chains):
        if s.kind[k] != 'SUP': continue
        rows = set(ch); cols = {j for i in ch for j, _ in s.rows[i]}
        for j in list(cols):
            for i, _ in m.col[j]:
                r = s.rows[i]
                if i not in s.chain and len(r) == 2 and all(q == j or len(m.col[q]) <= 2 for q, _ in r): rows.add(i); cols |= {q for q, _ in r}
        obj = {j: m.cost[j] for j in cols if not m.isint[j] and (m.cost[j] == 10000 or m.cost[j] > 100000)}
        rl = sorted(rows); cl = sorted(cols); rn = {i: q for q, i in enumerate(rl)}; cn = {j: q for q, j in enumerate(cl)}; mm = mps.Model()
        mm.rname = [m.rname[i] for i in rl]; mm.lo = [m.lo[i] for i in rl]; mm.hi = [m.hi[i] for i in rl]; mm.offset = F(0); mm.cname = [m.cname[j] for j in cl]
        mm.lb = [m.lb[j] for j in cl]; mm.ub = [m.ub[j] for j in cl]; mm.isint = [m.isint[j] for j in cl]; mm.cost = [obj.get(j, F(0)) for j in cl]; mm.col = [[(rn[i], v) for i, v in m.col[j] if i in rn] for j in cl]
        sup = [q for q in c.cuts if q[2].startswith('SUP%d,' % k)]; tr = [({cn[j]: v for j, v in q[0].items()}, q[1], q[2]) for q in sup]
        g = highs(mm, relax=False); g.setOptionValue('output_flag', False); c.add(g, tr); g.setOptionValue('mip_rel_gap', 1e-9); g.setOptionValue('time_limit', 60); g.run(); best = g.getInfo().objective_function_value; low = g.getInfo().mip_dual_bound
        g = highs(mm); g.setOptionValue('output_flag', False); g.setOptionValue('dual_feasibility_tolerance', 1e-9); c.add(g, tr); g.run(); lp = g.getInfo().objective_function_value
        if low < lp + 100 or best - low > 1: print('chain', k, 'lp', lp, 'mip', best, low); continue
        goal = math.floor(low * 10) / 10 - 0.1; cnt = [0]; biny = {cn[j]: cn[c.bin[j]] for j in cl if j in c.bin and c.bin[j] in cn}
        def rec(box, dep):
            cnt[0] += 1
            if cnt[0] > 3000: raise RuntimeError('lemma tree too large')
            for j in cn.values(): l, u = box.get(j, (mm.lb[j], mm.ub[j])); g.changeColBounds(j, float(l), inf if u is None else float(u))
            g.run(); st = g.getModelStatus(); nmr = lambda i: mm.rname[i] if i < len(rl) else sup[i - len(rl)][2]
            side = lambda i, v: (mm.lo[i] if v > 0 else mm.hi[i]) is not None if i < len(rl) else v > 0
            if st == highspy.HighsModelStatus.kInfeasible:
                ray = np.array(g.getDualRay()[2]); ray /= np.abs(ray).max(); return {'farkas': {nmr(i): str(F(round(v * 2 ** 30), 2 ** 30)) for i, v in enumerate(ray) if abs(v) > 1e-9 and side(i, v)}}
            z = np.array(g.getSolution().col_value)
            if g.getInfo().objective_function_value > goal + 1e-3: return {'mult': {nmr(i): str(F(round(v * 2 ** 30), 2 ** 30)) for i, v in enumerate(g.getSolution().row_dual) if abs(v) > 1e-9 and side(i, v)}}
            cand = [y for x, y in biny.items() if 1e-6 < z[x] < 2 - 1e-6 and box.get(y, (0, 1))[0] != 1]
            if cand: j, f = cand[0], 0
            else: fr = [(abs(z[q] - round(z[q])), q) for q in range(len(cl)) if mm.isint[q] and q not in biny.values()]; mx, j = max(fr); f = math.floor(z[j])
            l, u = box.get(j, (mm.lb[j], mm.ub[j])); return {'expr': {mm.cname[j]: 1}, 'floor': int(f), 'left': rec({**box, j: (l, F(f))}, dep + 1), 'right': rec({**box, j: (F(f + 1), u)}, dep + 1)}
        try: tree = rec({}, 0)
        except Exception as x: print('chain', k, 'lemma failed', repr(x)); continue
        print('chain lemma', k, 'lp %.3f value %.3f tree nodes %d' % (lp, goal, cnt[0]), flush=True)
        out.append(((obj, F(str(round(goal, 1))), 'LEM%d' % k), {'obj': {m.cname[j]: str(v) for j, v in obj.items()}, 'tree': tree}))
    return out
class Engine:
    def __init__(e, path, eps=2e-8, thin=0, dcuts=None):
        e.c = c = Core(path); e.m = m = c.m; s = c.s; e.eps = eps; c.root(); c.lemmas = lemmas(c); c.active = c.cuts + [q[0] for q in c.lemmas] + c.active[len(c.cuts):]; usecut.separate(c); mircut.loop(c); e.dload(c, dcuts); e.A = A = agg.build(c, all_ind=True) if not thin else e.thin(c, thin); e.n = s.n; e.M = s.M
        # extended rows: cuts (sup, hull) then integer expressions
        e.ext = [(d, lo, None, tag) for d, lo, tag in c.active]; e.ncut = len(e.ext)
        for k, ch in enumerate(s.chains):
            if s.kind[k] not in ('FG', 'WH'): continue
            cum = {}
            for t, i in enumerate(ch):
                wk = {j: F(1) for j, v in s.rows[i] if m.isint[j] and v > 0}
                if not wk: continue
                if s.kind[k] == 'FG': e.ext.append((wk, None, None, 'W%d,%d' % (k, t)))
                cum.update(wk)
                if t: e.ext.append((dict(cum), None, None, 'C%d,%d' % (k, t)))
        e.ints = np.array([j for j in range(s.n) if m.isint[j]])
        # exact integer data
        lcm = lambda it: math.lcm(*set(it))
        e.DA = lcm([v.denominator for c_ in m.col for _, v in c_] + [v.denominator for v in m.cost] + [v.denominator for d, *_ in e.ext for v in d.values()])
        cols = [list(c_) for c_ in m.col]
        for q, (d, *_ ) in enumerate(e.ext):
            for j, v in d.items(): cols[j].append((e.M + q, v))
        e.pos = np.flatnonzero([len(q) > 0 for q in cols]); e.st = np.cumsum([0] + [len(cols[j]) for j in e.pos])[:-1]
        e.ri = np.array([i for j in e.pos for i, _ in cols[j]]); e.av = np.array([int(v * e.DA) for j in e.pos for _, v in cols[j]], dtype=object)
        e.cost = np.array([int(v * e.DA) * Q for v in m.cost], dtype=object)
        ck = check_ck(m); e.lb = list(m.lb); e.ub = list(m.ub); e.il = ck.il; e.iu = ck.iu
        e.lo = list(m.lo) + [x[1] for x in e.ext]; e.hi = list(m.hi) + [x[2] for x in e.ext]; e.R = len(e.lo)
        allb = [v for L in (e.lb, e.ub, e.il, e.iu, e.lo, e.hi) for v in L if v is not None]; e.DB = lcm([v.denominator for v in allb])
        I = lambda L: np.array([0 if v is None else int(v * e.DB) for v in L], dtype=object)
        e.nl = np.array([v is None for v in e.lb]); e.nu = np.array([v is None for v in e.ub]); e.bad_u = np.array([v is None for v in e.iu]); e.bad_l = np.array([v is None for v in e.il])
        e.L = I([a if a is not None else b for a, b in zip(e.lb, e.il)]); e.Uu = I([a if a is not None else b for a, b in zip(e.ub, e.iu)]); e.LO = I(e.lo); e.HI = I(e.hi)
        e.nlo = np.array([v is None for v in e.lo]); e.nhi = np.array([v is None for v in e.hi])
        e.open_ = np.array([q for q in range(len(A.m.cname)) if A.m.ub[q] is None], dtype=np.int32)
        # lifting tables
        e.cshipc = {}; T = 52; cm = A.cm; e.K = len(cm); K = e.K
        e.rowk = np.array([q['rows'] for q in cm]); e.shipr = np.full((K, T), -1); e.spl = np.full((K, T), -1); e.capr = np.full((K, T), -1)
        e.csh = np.zeros((K, T), dtype=np.int64); e.csa = np.zeros((K, T), dtype=np.int64)
        for q, r in enumerate(cm):
            for t, i in r['ship'].items():
                e.shipr[q, t] = i; j = next(j for j, v in s.rows[r['rows'][t]] if any(i2 == i for i2, _ in m.col[j])); e.csh[q, t] = int(m.cost[j] * Q)
                if (r['k'], s.t[i]) in A.capr: e.capr[q, t] = A.capr[r['k'], s.t[i]]
            for t, i in r['split'].items():
                e.spl[q, t] = i; j = next(j for j, v in s.rows[r['rows'][t]] if any(i2 == i for i2, _ in m.col[j])); e.csa[q, t] = int(m.cost[j] * Q)
        e.zero = np.array([i for r in cm for i in r['zero']]); e.demo = np.array([x[6] for x in A.ind]); e.demr = np.array([A.m.rid['I%d' % g] for g in range(len(A.ind))])
        kix = {q['k']: x for x, q in enumerate(cm)}; nf = len(A.fix); e.fk = np.zeros((nf, 4), dtype=np.int64); e.ft = np.zeros((nf, 4), dtype=np.int64); e.fdc = np.zeros((nf, 4), dtype=np.int64); e.fc = np.zeros((nf, 4), dtype=np.int64); e.fhas = np.zeros((nf, 4), bool)
        e.fbig = np.array([x[3] > x[5] for x, _ in A.fix], dtype=bool); e.fl = np.array([int(x[4] * Q) for x, _ in A.fix], dtype=np.int64); e.fi = np.array([x[6] for x, _ in A.fix], dtype=np.int64)
        for q, ((dc, k, reach, d, lc, cp, i3), _) in enumerate(A.fix):
            for z, (t, cs) in enumerate(reach): e.fk[q, z] = kix[k]; e.ft[q, z] = t + cm[kix[k]]['lag']; e.fdc[q, z] = s.chains[dc][t]; e.fc[q, z] = int(cs * Q); e.fhas[q, z] = True
        e.fp = np.full((nf, 4), -1); e.fL = np.full(nf, -1)               # sales columns and lost column of the fixed demands (demand cuts touch them)
        for q, (x, _) in enumerate(A.fix):
            _, _, ps, lost, _ = A.opt[x[6]]; e.fL[q] = lost
            for z, p in enumerate(ps): e.fp[q, z] = p
        e.kept = np.array(A.rows); e.nk = len(A.rows)
        e.dcrows = np.array([i for k, ch in enumerate(s.chains) if s.kind[k] == 'DC' for i in ch])
        e.newcol = np.full(s.n, -1); e.newcol[A.old] = np.arange(len(A.old))
        import scipy.sparse as sp
        r = [q for q, x in enumerate(e.ext) for _ in x[0]]; cc = [j for x in e.ext for j in x[0]]; v = [float(z) for x in e.ext for z in x[0].values()]
        e.E = sp.csr_matrix((v, (r, cc)), shape=(len(e.ext), s.n)); e.nA = len(A.m.rname)
        sale = {p for _, _, ps, lost, pt in A.opt.values() for p in [lost] + [q for _, q in pt]}; tr = [(q, j, int(v_)) for q, x in enumerate(e.ext) for j, v_ in x[0].items() if j in sale]; assert all(x[0][j].denominator == 1 for x in e.ext for j in x[0] if j in sale)
        e.cc = np.array(sorted({j for _, j, _ in tr}), dtype=int); ix = {j: q for q, j in enumerate(e.cc)}; e.CT = sp.csr_matrix(([v_ for *_, v_ in tr], ([ix[j] for _, j, _ in tr], [q for q, *_ in tr])), shape=(len(e.cc), len(e.ext)), dtype=np.int64)
        print('engine ready: ext rows', len(e.ext), 'exprs', len(e.ext) - e.ncut, 'DA digits', len(str(e.DA)), 'DB digits', len(str(e.DB)), 'open columns', len(e.open_), flush=True)
    def dload(e, c, f):
        """late week cuts produced by dcut.py: (coefficients, right side, tag) scaled by rdp.SCL"""
        if not f: return
        import pickle, rdp
        D, lam = pickle.load(open(f, 'rb')); rdp.LAM.update(lam); c.active = c.active + D; print('late cuts loaded', len(D), flush=True)
    def thin(e, c, first, marg=40.0):
        """Fix late demands whose service pattern is optimal with a clear price margin; only the search LP shrinks, bounds stay exact."""
        A = agg.build(c, all_ind=True, verbose=False); g = highs(A.m); g.setOptionValue('output_flag', False); act = [q if q[2][0] != 'D' else ({j: v / 1024000 for j, v in q[0].items()}, q[1] / 1024000, q[2]) for q in c.active]; c.add(g, [agg.cut(A, q) for q in act]); g.run(); y = np.array(g.getSolution().row_dual); s = c.s
        rn = {i: q for q, i in enumerate(A.rows)}; load = collections.Counter(); plan = {}; w = collections.Counter(); nA = len(A.m.rname)
        for q, x in enumerate(act):
            if abs(y[nA + q]) > 1e-9:
                for j, v in x[0].items(): w[j] += float(v) * y[nA + q]
        for g_, (dc, k, reach, d, lc, cp, i3) in enumerate(A.ind):
            if not reach or reach[0][0] < first: continue
            _, _, ps, lost, _ = A.opt[i3]; o = sorted([(float(cs) + y[rn[s.chains[dc][t]]] - w[ps[z]], z) for z, (t, cs) in enumerate(reach)] + [(float(lc) - w[lost], -1)]); big = d > cp
            if d > 2 * cp or (big and len(o) < 3) or o[1][0] - o[0][0] < marg or (big and o[2][0] - o[1][0] < marg) or o[0][1] < 0 or (big and o[1][1] < 0): continue
            plan[g_] = [(o[0][1], min(d, cp))] + ([(o[1][1], d - cp)] if big else [])
        while True:                                            # until no fixed demand shares a sales week with any other demand
            load.clear()
            for g_, (dc, k, reach, d, lc, cp, i3) in enumerate(A.ind):
                for z in ([z for z, _ in plan[g_]] if g_ in plan else range(len(reach))): load[k, reach[z][0]] += 1
            keep = {g_: al for g_, al in plan.items() if all(load[A.ind[g_][1], A.ind[g_][2][z][0]] == 1 for z, _ in al)}
            if len(keep) == len(plan): break
            plan = keep
        print('fixed demands', len(plan), 'of', len(A.ind), 'root', g.getInfo().objective_function_value, flush=True); return agg.build(c, all_ind=True, fixed=plan)
    def start(e):
        g = highs(e.A.m, threads=1); g.setOptionValue('output_flag', False); f = lambda v, d: d if v is None else float(v)
        ptr = [0]; idx = []; val = []
        e.shiftlo = np.zeros(len(e.ext)); e.rs = np.array([1024e3 if x[3][0] == 'D' else 1.0 for x in e.ext])
        for q, (d, lo, hi, tag) in enumerate(e.ext):
            d2, lo2, _ = agg.cut(e.A, (d, F(0), tag)); e.shiftlo[q] = float(lo2) / e.rs[q]
            for j in sorted(d2): idx.append(j); val.append(float(d2[j]) / e.rs[q])
            ptr.append(len(idx))
        g.addRows(len(e.ext), np.array([f(x[1], -INF) for x in e.ext]) / e.rs + e.shiftlo, np.array([f(x[2], INF) for x in e.ext]), len(idx), np.array(ptr[:-1], dtype=np.int32), np.array(idx, dtype=np.int32), np.array(val))
        g.setOptionValue('dual_feasibility_tolerance', 1e-9); g.setOptionValue('primal_feasibility_tolerance', 1e-7); e.g = g; e.cur = {}; e.sh = 0; e.shift(e.eps); return g
    def shift(e, eps):
        e.sh = eps; e.g.changeColsCost(len(e.open_), e.open_, np.array([float(e.A.m.cost[q]) - eps for q in e.open_]))
    def setbox(e, box):
        """box: key j < n column, key n+q extended row q."""
        for k in set(e.cur) | set(box):
            if e.cur.get(k) != box.get(k): e.one(k, box.get(k))
        e.cur = dict(box)
    def one(e, k, b):
        f = lambda v, d: d if v is None else float(v)
        if k < e.n:
            l, u = b or (e.lb[k], e.ub[k]); e.g.changeColBounds(int(e.newcol[k]), f(l, -INF), f(u, INF))
        else:
            q = k - e.n; l, u = b or (e.ext[q][1], e.ext[q][2]); e.g.changeRowBounds(e.nA + q, f(l, -INF), f(u, INF))
    def lift(e, yl, fac=1):
        """float duals of the aggregated LP -> integer duals (units 1/Q) on original + extended rows."""
        yi = np.rint(np.clip(yl, -1.5e8, 1.5e8) * Q / 4).astype(np.int64) * 4
        y = np.zeros(e.R, dtype=np.int64); y[e.kept] = yi[:e.nk]; y[e.M:] = np.rint(np.clip(yl[e.nA:], -1.5e8, 1.5e8) / e.rs * Q).astype(np.int64); u = yi[e.demr]; y[e.demo] = u
        if len(e.fi):
            w = np.zeros(e.n, dtype=np.int64); w[e.cc] = (e.CT @ y[e.M:]); fl = fac * e.fl - w[e.fL]
            fcst = np.where(e.fhas, y[e.fdc] + fac * e.fc - np.where(e.fhas, w[e.fp], 0), 2 ** 62); o = np.sort(np.concatenate([fcst, fl[:, None]], axis=1), axis=1); fu = np.where(e.fbig, o[:, 1], o[:, 0]); y[e.fi] = fu; u = np.concatenate([u, fu])
        big = int(max(0, u.max())) + Q; y[e.zero] = big
        T = e.rowk.shape[1]; mu = np.zeros(e.rowk.shape, dtype=np.int64); prev = np.full(e.K, big, dtype=np.int64)
        for t in range(T):
            cand = np.where(e.shipr[:, t] >= 0, y[e.shipr[:, t]] + fac * e.csh[:, t], prev + fac * Q)
            prev = np.minimum(cand, prev + fac * Q) if t else np.where(e.shipr[:, t] >= 0, cand, big); mu[:, t] = prev
        y[e.rowk.ravel()] = mu.ravel()
        v = np.where(e.capr >= 0, np.minimum(yi[e.capr], 0), 0)
        if len(e.fi): h_ = e.fhas; np.minimum.at(v, (e.fk[h_], e.ft[h_]), np.minimum((fcst - fu[:, None])[h_], 0))
        ok = e.spl >= 0; y[e.spl[ok]] = (mu + fac * e.csa - v)[ok]
        return y
    def clean(e, y, box):
        """drop rounding noise: multipliers whose sign points at a side that does not exist in this node"""
        if y is None: return y
        nlo, nhi = e.nlo.copy(), e.nhi.copy()
        for k in box:
            if k >= e.n: r = e.M + k - e.n; nlo[r] = box[k][0] is None; nhi[r] = box[k][1] is None
        return np.where(((y > 0) & nlo) | ((y < 0) & nhi), 0, y)
    def value(e, y, box, fac=1):
        """Exact lower bound over the box; (None, columns) if a needed bound is missing."""
        yo = y.astype(object); lo, hi, nlo, nhi, L, U = e.LO, e.HI, e.nlo, e.nhi, e.L, e.Uu; bu, bl = e.bad_u, e.bad_l
        rk = [k for k in box if k >= e.n]; ckk = [k for k in box if k < e.n]
        if rk:
            lo, hi, nlo, nhi = lo.copy(), hi.copy(), nlo.copy(), nhi.copy()
            for k in rk:
                l, u = box[k]; r = e.M + k - e.n; nlo[r] = l is None; nhi[r] = u is None; lo[r] = 0 if l is None else int(l) * e.DB; hi[r] = 0 if u is None else int(u) * e.DB
        if ckk:
            L, U = L.copy(), U.copy()
            for k in ckk: l, u = box[k]; L[k] = int(l) * e.DB; U[k] = int(u) * e.DB      # integer columns always have finite bounds
        kill = ((y > 0) & nlo) | ((y < 0) & nhi)
        if kill.any(): y = np.where(kill, 0, y); yo = y.astype(object)
        nz = np.flatnonzero(y); val = int(np.sum(yo[nz] * np.where(y[nz] > 0, lo[nz], hi[nz]))) * e.DA
        d = e.cost * fac; d[e.pos] = d[e.pos] - np.add.reduceat(e.av * yo[e.ri], e.st)
        neg = d < 0; pos = d > 0; miss = (neg & bu) | (pos & bl)
        if miss.any(): return None, np.flatnonzero(miss)
        val += int(np.sum(d[neg] * U[neg])) + int(np.sum(d[pos] * L[pos]))
        return F(val, Q * e.DA * e.DB) + (e.m.offset if fac else 0), None
    def solve(e, box, basis=None):
        st, v, z, y = e.solve_(box, basis); return st, v, z, e.clean(y, box)
    def solve_(e, box, basis=None):
        """-> (status, exact bound or None, z (original columns) or None, y)"""
        e.setbox(box)
        if basis is not None: e.g.setBasis(basis)
        for a in range(4):
            e.g.run(); st = e.g.getModelStatus()
            if st == MS.kInfeasible:
                r = e.g.getDualRay()
                if r[1]:
                    ray = np.array(r[2]); ray = ray / max(1e-300, np.abs(ray).max())
                    for sg in (1, -1):
                        for sc in (1e3, 1.0, 1e6):
                            y = e.lift(sg * sc * ray, 0); v, miss = e.value(y, box, 0)
                            if v is not None and v > 0: return 'inf', None, None, y
                    if getattr(e, 'yl', None) is not None:     # move from a dual feasible vector along the ray
                        best = None
                        for sg in (1, -1):
                            for sc in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
                                y = e.lift(e.yl + sg * sc * ray); v, miss = e.value(y, box)
                                if v is not None and (best is None or v > best[0]): best = (v, y)
                        if best: return 'ok', best[0], None, best[1]
                return 'inf?', None, None, None
            if st != MS.kOptimal: return str(st), None, None, None
            sol = e.g.getSolution(); yl = np.array(sol.row_dual); y = e.lift(yl); v, miss = e.value(y, box)
            if v is not None: e.yl = yl; break
            if a == 3: return 'open', None, None, None
            e.shift(e.sh * 8 if e.sh else 1e-8)
        z = np.zeros(e.n); z[e.A.old] = np.array(sol.col_value)[:len(e.A.old)]; o = e.g.getInfo().objective_function_value
        if e.sh != e.eps: e.shift(e.eps)
        e.lpobj = o; return 'ok', v, z, y
    def names(e, y):
        m = e.m; return {(m.rname[i] if i < e.M else e.ext[i - e.M][3]): str(F(int(y[i]), Q)) for i in np.flatnonzero(y)}
    def cutjson(e):
        out = []
        for d, lo, _, tag in e.ext[:e.ncut]:
            pass
        return out
def check_ck(m):
    import check_bound; return check_bound.Checker(m)
