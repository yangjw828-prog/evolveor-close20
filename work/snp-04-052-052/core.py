"""Strengthened root formulation: supplier rounding cuts + exact line hulls. Shared by all experiments."""
import sys, os, collections, time, math, json, itertools
from snp import *
import check_primal, numpy as np, highspy
from scipy.spatial import ConvexHull
inf = highspy.kHighsInf
class Core:
    def __init__(self, path, verbose=True):
        T0 = time.time(); self.s = s = S(path); self.m = m = s.m; self.cost = np.array([float(v) for v in m.cost]); self.path = path
        self.name = os.path.basename(path)[:-7]
        # ---- supplier chains: sum of the first t rows / lot:  first + ints - s_t/lot = 0, first <= r non integer
        cuts = []; self.mult = {}
        for k, ch in enumerate(s.chains):
            if s.kind[k] != 'SUP': continue
            lot = next(abs(v) for i in ch for j, v in s.rows[i] if m.isint[j]); agg = collections.defaultdict(F)
            allc = {j for i in ch for j, v in s.rows[i]}
            cont = [(j, v, m.ub[j], float(m.cost[j])) for i in ch for j, v in s.rows[i] if not m.isint[j] and m.cost[j] != 10000]
            print('SUP', k, 'lot', lot, 'cont', [(m.cname[j], float(v), m.ub[j] and float(m.ub[j]), c, [(m.rname[i], float(m.lo[i] or 0)) for i, _ in m.col[j]]) for j, v, _, c in cont])
            for t, i in enumerate(ch):
                for j, v in s.rows[i]: agg[j] += v / lot
                base = {j: v for j, v in agg.items() if v and m.isint[j]}
                rhs = sum((v * m.ub[j] for j, v in agg.items() if v > 0 and not m.isint[j]), F(0))   # ints + rhs >= 0
                if any(v.denominator != 1 for v in base.values()): print('nonint', k, t); continue
                lo = -math.floor(rhs)
                if lo > -rhs:
                    cuts.append((base, F(lo), 'SUP%d,%d' % (k, t)))
                    self.mult['SUP%d,%d' % (k, t)] = ({m.rname[q]: str(1 / lot) for q in ch[:t + 1]}, [m.cname[j] for j, v in agg.items() if v > 0 and not m.isint[j]])
        print('supplier cuts', len(cuts))
        # ---- line sets: rows  a.x - o <= cap,  a.x + u >= low  with same ints
        lines = collections.defaultdict(dict)
        for i in range(s.M):
            if i in s.chain: continue
            ints = tuple(j for j, _ in s.rows[i] if m.isint[j])
            if not ints or len(ints) > 2: continue
            if len(s.rows[i]) == 2 and any(m.ub[j] == 1 for j, _ in s.rows[i]): continue
            lines[ints]['L' if m.lo[i] is None else 'G'] = i
        print('line sets', len(lines), collections.Counter(tuple(sorted(v)) for v in lines.values()))
        big = [i for i in range(s.M) if i not in s.chain and sum(m.isint[j] for j, _ in s.rows[i]) > 10]
        def minlot(j):
            for i, v in m.col[j]:
                if i in s.chain: continue
                r = s.rows[i]
                if len(r) == 2 and m.hi[i] == 0 and v == -1:
                    y, w = next(e for e in r if e[0] != j)
                    return y, int(w)
        def data(ints):
            d = lines[ints]; r = {j: v for j, v in s.rows[d['L']] if m.isint[j]}
            o = next(j for j, _ in s.rows[d['L']] if not m.isint[j]); u = next((j for j, _ in s.rows[d['G']] if not m.isint[j]), None) if 'G' in d else None
            return [r[j] for j in ints], m.hi[d['L']], m.ub[o], m.cost[o], o, (m.lo[d['G']], m.ub[u], m.cost[u], u) if u is not None else None
        hullcache = {}
        def hull(ints):
            co, cap, ocap, oc, o, g = data(ints); ml = [minlot(j)[1] for j in ints]; ub = [int(m.ub[j]) for j in ints]
            key = (tuple(co), cap, ocap, oc, g and g[:3], tuple(ml), tuple(ub))
            if key in hullcache: return hullcache[key], o, g and g[3]
            pts = []
            for p in itertools.product(*[[0] + list(range(l, uu + 1)) for l, uu in zip(ml, ub)]):
                act = sum(c * v for c, v in zip(co, p))
                if act > cap + ocap: continue
                w = oc * max(F(0), act - cap)
                if g: 
                    if g[0] - act > g[1]: continue
                    w += g[2] * max(F(0), g[0] - act)
                pts.append(p + (w,))
            P = np.array([[float(v) for v in p] for p in pts]); facets = []
            if len(ints) == 1:
                lowp = sorted(pts); H = []
                for p in lowp:
                    while len(H) > 1 and (H[-1][1] - H[-2][1]) * (p[0] - H[-1][0]) >= (p[1] - H[-1][1]) * (H[-1][0] - H[-2][0]): H.pop()
                    H.append(p)
                for p, q in zip(H, H[1:]): sl = (q[1] - p[1]) / (q[0] - p[0]); facets.append(((-sl,), p[1] - sl * p[0]))
                facets.append(((F(-1),), None, -F(lowp[-1][0]))); 
            else:
                sc = np.array([1, 1, 1e-3]); Q = np.vstack([P, P[:1] + [0, 0, 1e9]]) * sc
                try: ch = ConvexHull(Q)
                except Exception as e: print('hull fail', key, e); hullcache[key] = []; return [], o, g and g[3]
                seen = set()
                for sim, eq in zip(ch.simplices, ch.equations):
                    if len(Q) - 1 in sim:       # vertical facet: 2-D edge
                        ab = [pts[z] for z in sim if z < len(pts)]
                        if len(ab) != 2: continue
                        (x1, y1, _), (x2, y2, _) = ab; A, B = F(y1 - y2), F(x2 - x1)
                        if A == B == 0: continue
                        vals = [A * p[0] + B * p[1] for p in ab]; allv = P[:, 0] * float(A) + P[:, 1] * float(B)
                        c0 = float(vals[0])
                        if allv.min() >= c0 - 1e-6: f = ((A, B), None, vals[0])
                        elif allv.max() <= c0 + 1e-6: f = ((-A, -B), None, -vals[0])
                        else: continue
                    else:
                        if eq[2] >= -1e-12: continue
                        p, q, r = (pts[z] for z in sim); d1 = [q[z] - p[z] for z in range(3)]; d2 = [r[z] - p[z] for z in range(3)]
                        n = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2], d1[0] * d2[1] - d1[1] * d2[0])
                        if n[2] == 0: continue
                        n = [F(v) / n[2] for v in n]; f = ((n[0], n[1]), n[0] * p[0] + n[1] * p[1] + p[2])
                    if f in seen: continue
                    # exact validity over every lattice point
                    if len(f) == 2: ok = all(f[0][0] * p[0] + f[0][1] * p[1] + p[2] >= f[1] for p in pts)
                    else: ok = all(f[0][0] * p[0] + f[0][1] * p[1] >= f[2] for p in pts)
                    if ok: seen.add(f)
                facets = list(seen)
            print('hull', [float(c) for c in co], float(cap), ub, ml, 'pts', len(pts), 'facets', len(facets), '%.0fs' % (time.time() - T0), flush=True)
            hullcache[key] = facets; return facets, o, g and g[3]
        def hullcuts(ints):
            fs, o, u = hull(ints); out = []
            for f in fs:
                d = {j: v for j, v in zip(ints, f[0]) if v}
                if len(f) == 2:
                    d[o] = F(m.cost[o])
                    if u is not None: d[u] = F(m.cost[u])
                    out.append((d, f[1], 'H'))
                else: out.append((d, f[2], 'V'))
            return out
        self.cuts = cuts; self.lines = lines; self.big = big; self.minlot = minlot; self.hullcuts = hullcuts
        self.pool = [c for ints in lines for c in hullcuts(ints)]
        self.times(); print('core ready: supplier cuts %d, hull pool %d, %.0fs' % (len(cuts), len(self.pool), time.time() - T0), flush=True)
    def times(self):
        """tau[j]: week (warehouse index) of every integer variable; plant[j]: product chain for production."""
        s, m = self.s, self.m; self.tau = {}; self.kindof = {}
        lag = {}
        for j in range(s.n):
            if m.isint[j]: continue
            k = {s.kind[s.chain[i]]: s.t[i] for i, _ in m.col[j] if i in s.chain}
            if 'WH' in k and 'BOM' in k: lag[k['BOM'] - k['WH']] = lag.get(k['BOM'] - k['WH'], 0) + 1
        self.lag = max(lag, key=lag.get); print('warehouse->plant lag', lag)
        for j in range(s.n):
            if not m.isint[j] or m.ub[j] == 1: continue
            k = {s.kind[s.chain[i]]: s.t[i] for i, _ in m.col[j] if i in s.chain}
            if 'BOM' in k: self.tau[j] = k['BOM'] - self.lag; self.kindof[j] = 'P'
            elif 'WH' in k: self.tau[j] = k['WH']; self.kindof[j] = 'S'
        for i in range(s.M):
            if i in s.chain and s.kind[s.chain[i]] == 'SUP':
                sh = [j for j, v in s.rows[i] if v < 0 and m.isint[j]]; bu = [j for j, v in s.rows[i] if v > 0 and m.isint[j]]
                for j in bu: self.tau[j] = self.tau.get(sh[0], s.t[i]) if sh else s.t[i]; self.kindof[j] = 'B'
        self.bin = {}
        for j in range(s.n):
            if m.isint[j] and m.ub[j] != 1:
                r = self.minlot(j)
                if r: self.bin[j] = r[0]
                self.tau.setdefault(j, -1); self.kindof.setdefault(j, '?')
    def add(self, h, cs):
        if not cs: return
        ptr = [0]; idx = []; val = []; lo = []
        for d, l, _ in cs:
            for j in sorted(d): idx.append(j); val.append(float(d[j]))
            ptr.append(len(idx)); lo.append(float(l))
        h.addRows(len(cs), np.array(lo), np.full(len(cs), inf), len(idx), np.array(ptr[:-1], dtype=np.int32), np.array(idx, dtype=np.int32), np.array(val))
    def viol(self, c, z): return float(c[1]) - sum(float(v) * z[j] for j, v in c[0].items())
    def root(self, h=None, log=True, extra=()):
        """LP with all currently violated pool cuts; returns highs object and the list of rows added."""
        if h is None:
            h = highs(self.m); h.setOptionValue('output_flag', False); self.add(h, self.cuts); act = list(self.cuts)
        h.run(); P = self.mat(); used = np.zeros(len(self.pool), bool); act = list(self.cuts)
        for r in range(40):
            z = np.array(h.getSolution().col_value); v = self.plo - P @ z; new = np.flatnonzero((v > 1e-6 * self.psc) & ~used)
            if not len(new): break
            used[new] = True; cs = [self.pool[k] for k in new]; act += cs; self.add(h, cs); h.run()
        if log: print('strengthened root LP %.4f rows added %d' % (h.getInfo().objective_function_value, len(act)), flush=True)
        self.active = act; return h
    def mat(self):
        import scipy.sparse as sp
        if hasattr(self, 'P'): return self.P
        r = [k for k, c in enumerate(self.pool) for _ in c[0]]; q = [j for c in self.pool for j in c[0]]; v = [float(x) for c in self.pool for x in c[0].values()]
        self.P = sp.csr_matrix((v, (r, q)), shape=(len(self.pool), self.s.n)); self.plo = np.array([float(c[1]) for c in self.pool]); self.psc = np.array([max(1, max(abs(float(x)) for x in c[0].values())) for c in self.pool])
        return self.P
    def sol(self, f=None):
        return check_primal.read_sol(self.m, f or 'data/%s.sol.gz' % self.name)
    def mip(self, rows=None, threads=4):
        h = highs(self.m, relax=False, threads=threads); self.add(h, self.active if rows is None else rows); return h
    def exact(self, x, tol=1e-6):
        """Fix the integers of x, re-solve the LP, rebuild an exactly feasible rational point. Returns (obj, point) or None."""
        import exactfix; return exactfix.rebuild(self, x)
