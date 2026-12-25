"""Root LP + cumulative supplier rounding cuts + exact 2-D line hulls. Reports where the remaining gap sits."""
import sys, os, collections, argparse, time, math, json, itertools
from snp import *
import check_primal, numpy as np, highspy
from scipy.spatial import ConvexHull
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--rounds', type=int, default=30); a = a.parse_args()
T0 = time.time(); s = S(a.model); m = s.m; cost = np.array([float(v) for v in m.cost])
U, bad = check_primal.check(m, XF := check_primal.read_sol(m, 'data/snp-04-052-052.sol.gz')); X = np.array([float(v) for v in XF])
inf = highspy.kHighsInf
# ---- supplier chains: sum of the first t rows / lot:  first + ints - s_t/lot = 0, first <= r non integer
cuts = []            # (dict col->F, lo F, tag)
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
        if lo > -rhs: cuts.append((base, F(lo), 'SUP%d,%d' % (k, t)))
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
h = highs(m); h.setOptionValue('output_flag', False); h.run(); print('LP0', h.getInfo().objective_function_value)
def add(cs):
    for d, lo, _ in cs:
        js = sorted(d); h.addRow(float(lo), inf, len(js), np.array(js, dtype=np.int32), np.array([float(d[j]) for j in js]))
def viol(c, z): return float(c[1]) - sum(float(v) * z[j] for j, v in c[0].items())
for c in cuts: assert viol(c, X) < 1e-6, c
add(cuts); h.run(); print('LP1 supplier cuts', h.getInfo().objective_function_value, '%.0fs' % (time.time() - T0), flush=True)
pool = [c for ints in lines for c in hullcuts(ints)]; print('hull pool', len(pool))
bad = [c for c in pool if viol(c, X) > 1e-5]; print('cuts violated by incumbent', len(bad), bad[:2])
used = set()
for r in range(a.rounds):
    z = np.array(h.getSolution().col_value); new = [k for k, c in enumerate(pool) if k not in used and viol(c, z) > 1e-6 * max(1, max(abs(float(v)) for v in c[0].values()))]
    if not new: break
    used |= set(new); add([pool[k] for k in new]); h.run(); print('round', r, 'cuts', len(new), 'LP', h.getInfo().objective_function_value, '%.0fs' % (time.time() - T0), flush=True)
z = np.array(h.getSolution().col_value)
d = cost * (X - z); fam = collections.defaultdict(list)
for j in range(s.n):
    kinds = tuple(sorted({s.kind[s.chain[i]] if i in s.chain else 'S' if len(s.rows[i]) == 2 else 'D' for i, _ in m.col[j]}))
    fam[(m.isint[j], kinds, 'c%g' % float(m.cost[j]) if (cost[j] in (100, 200, 300, 10000, 1000, .1, .2, 1.1, 1, .5, 0, 9998.5)) else 'cX')].append(j)
for k, js in sorted(fam.items(), key=lambda kv: -abs(d[kv[1]].sum())):
    if abs(d[js].sum()) > 100: print('%-55s n=%6d X %.9g LP %.9g diff %.6g' % (k, len(js), cost[js] @ X[js], cost[js] @ z[js], d[js].sum()))
fr = np.abs(z - np.round(z)); ints = [j for j in range(s.n) if m.isint[j]]
print('fractional ints', sum(fr[j] > 1e-6 for j in ints), 'of', len(ints), 'fractional non-binary', sum(fr[j] > 1e-6 for j in ints if m.ub[j] != 1))
y = np.array(h.getSolution().row_dual)
for k, ch in enumerate(s.chains):
    if s.kind[k] in ('FG', 'WH', 'BOM', 'DC'): print('DUAL', s.kind[k], k, ' '.join('%.4g' % y[i] for i in ch))
print('DUAL big', ' '.join('%.4g' % y[i] for i in big))
for k, ch in enumerate(s.chains):
    if s.kind[k] == 'FG':
        ser = collections.defaultdict(list)
        for t, i in enumerate(ch):
            for r, j in enumerate([e[0] for e in s.rows[i] if m.isint[e[0]]]): ser[r].append(j)
        for r, L in ser.items(): print('PROD', k, r, ' '.join('%d/%.3g' % (X[j], z[j]) for j in L))
