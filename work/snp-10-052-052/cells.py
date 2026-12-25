"""Decode line-week cells and raw-material blocks from the exact model (no names used beyond row structure)."""
from common import *
from math import lcm, gcd, ceil, floor

class S:
    def __init__(s, m):
        s.m = m; n, k = len(m.cname), len(m.rname); s.n, s.k = n, k
        rows = [[] for _ in range(k)]
        for j, c in enumerate(m.col):
            for i, v in c: rows[i].append((j, v))
        s.rows = rows
        s.lot = [j for j in range(n) if m.isint[j] and len(m.col[j]) >= 7]; ls = set(s.lot)
        s.bin = {}                                              # integer -> its binary
        for i in range(k):                                      # -N + 2y <= 0  and  N - U y <= 0
            r = rows[i]
            if len(r) == 2 and m.lo[i] is None and m.hi[i] == 0 and m.isint[r[0][0]] and m.isint[r[1][0]]:
                (a, va), (b, vb) = r
                if va == -1 and vb > 0: s.bin.setdefault(a, [b, None, None])[1] = vb
                elif va == 1 and vb < 0: s.bin.setdefault(a, [b, None, None])[2] = -vb
        s.raw = sorted({i for j in s.lot for i, v in m.col[j] if v < 0 and m.lo[i] == m.hi[i]})
        s.big = [i for i in range(k) if len(rows[i]) > 100]
        s.vol = [i for i in range(k) if m.hi[i] == 40000 and m.lo[i] is None]
        s.cells = []                                            # line-weeks
        up = {}
        for i in range(k):
            r = rows[i]
            if len(r) in (2, 3) and any(j in ls for j, _ in r) and m.lo[i] != m.hi[i] and (m.hi[i] or m.lo[i] or 0) > 0:
                key = tuple((j, v) for j, v in r if j in ls); up.setdefault(key, {})['U' if m.hi[i] is not None else 'L'] = i
        for key, d in up.items():
            iu = d['U']; o = [j for j, v in rows[iu] if j not in ls]; assert len(o) == 1 and dict(rows[iu])[o[0]] == -1
            il = d.get('L'); u = None
            if il is not None: u = [j for j, v in rows[il] if j not in ls]; assert len(u) == 1 and dict(rows[il])[u[0]] == 1; u = u[0]
            s.cells.append(dict(js=[j for j, _ in key], a=[v for _, v in key], H=m.hi[iu], G=m.lo[il] if il is not None else None, o=o[0], u=u, iu=iu, il=il))

    def cellkey(s, c):
        m = s.m
        return (tuple(c['a']), tuple(min(m.ub[j], s.bin[j][2]) for j in c['js']), tuple(s.bin[j][1] for j in c['js']), c['H'], c['G'], m.cost[c['o']], m.ub[c['o']], m.cost[c['u']] if c['u'] is not None else None, m.ub[c['u']] if c['u'] is not None else None)

def cell_points(key):
    """All integer points of a cell with the exact cheapest penalty z = c_o*o + c_u*u.  Returned scaled: hours*den, z*den."""
    a, ub, lo, H, G, co, ou, cu, uu = key
    den = 1
    for v in list(a) + [H, G or F(0), ou, uu or F(0)]: den = lcm(den, F(v).denominator)
    A = [int(v * den) for v in a]; Hi, Gi, Oi = int(H * den), int((G or 0) * den), int(ou * den); co = int(co); cu = int(cu or 0); Ui = int((uu or 0) * den)
    axes = [np.array([0] + list(range(int(l), int(u) + 1)), dtype=np.int64) for l, u in zip(lo, ub)]
    g = np.meshgrid(*axes, indexing='ij'); P = np.stack([x.ravel() for x in g], 1); h = P @ np.array(A, dtype=np.int64)
    ok = h <= Hi + Oi
    if cu: ok &= h >= Gi - Ui
    P = P[ok]; h = h[ok]; z = co * np.maximum(h - Hi, 0) + cu * np.maximum(Gi - h, 0)
    return P, z, den

def cell_facets(key):
    """Lower convex hull of (n, z): list of (alpha tuple, gamma) with z >= alpha.n + gamma, validated exactly on every point."""
    from scipy.spatial import ConvexHull
    P, z, den = cell_points(key); zf = z / den; out = set()
    if P.shape[1] == 1:
        pts = sorted(zip(P[:, 0].tolist(), z.tolist())); hull = []
        for p in pts:
            while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-1][0]) >= (p[1] - hull[-1][1]) * (hull[-1][0] - hull[-2][0]): hull.pop()
            hull.append(p)
        for (x0, z0), (x1, z1) in zip(hull, hull[1:]): al = F(z1 - z0, den * (x1 - x0)); out.add(((al,), F(z0, den) - al * x0))
        return sorted(out)
    top = zf.max() + 1e6; X = np.column_stack([P.astype(float), zf]); far = np.column_stack([P.astype(float), np.full(len(P), top)])
    # keep only candidates: hull of the points plus a lifted copy of the extreme n-points
    H2 = ConvexHull(P.astype(float)).vertices
    sc = np.array([1.0, 1.0, 1e-3]); hu = ConvexHull(np.vstack([X, far[H2]]) * sc, qhull_options='QJ Pp' if False else 'Qt Pp')
    for simp, eq in zip(hu.simplices, hu.equations):
        if eq[2] >= -1e-9 or simp.max() >= len(X): continue
        q = [P[t] for t in simp]; w = [F(int(z[t]), den) for t in simp]
        d1 = [int(q[1][0] - q[0][0]), int(q[1][1] - q[0][1])]; d2 = [int(q[2][0] - q[0][0]), int(q[2][1] - q[0][1])]; D = d1[0] * d2[1] - d1[1] * d2[0]
        if not D: continue
        r1, r2 = w[1] - w[0], w[2] - w[0]; al = (F(r1 * d2[1] - r2 * d1[1]) / D, F(d1[0] * r2 - d2[0] * r1) / D)
        al = tuple(F(round(v * 2**20), 2**20) for v in al); out.add(al)
    res = []
    for al in out:                                              # gamma = exact minimum
        q = lcm(den, *(v.denominator for v in al)); f = z * (q // den) - P[:, 0] * int(al[0] * q) - P[:, 1] * int(al[1] * q)
        res.append((al, F(int(f.min()), q)))
    return res
