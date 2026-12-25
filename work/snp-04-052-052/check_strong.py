"""Independent replay. Uses only tools/mps.py and tools/check_bound.py arithmetic for soundness.
Extra cut type beyond check_bound: {"name","hull":{col:coef},"lo":r}: valid for one production line in one week. It is proved here by
listing every integer point (each amount is 0 or >= its minimum lot, from the two rows with its own binary) that satisfies the capacity
row, and taking the cheapest feasible overtime / underload for it.
File: {"model_sha256","cuts","exprs":{name:[cols]},"tree":NODE}. NODE = {"v":col or expr,"f":k,"l","r"} | {"mult"} | {"farkas"}."""
import sys, os, json, gzip, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_bound
from fractions import Fraction as F
Bad = check_bound.Bad
class Strong(check_bound.Checker):
    def semicont(s, j):
        """integer column j is 0 or in [w, ub], proved from w*y <= x and x <= M*y with y binary"""
        m = s.m; lo = {}; up = set()
        for i, v in m.col[j]:
            r = s.rows[i]
            if len(r) != 2 or m.hi[i] is None or m.hi[i] > 0: continue
            (y, a), = [(q, z) for q, z in r.items() if q != j]
            if not (m.isint[y] and m.lb[y] == 0 and m.ub[y] == 1): continue
            if v < 0 and a > 0: lo[y] = a / -v
            if v > 0 and a < 0: up.add(y)
        w = max([lo[y] for y in lo if y in up], default=F(0)); return w
    def add_cut(s, c):
        if 'lemma' in c:                                       # sum(obj) >= lo, proved by a branching tree over the original rows
            m = s.m; co = {m.cid[n]: F(v) for n, v in c['lemma']['obj'].items()}; keep = m.cost, m.offset, getattr(s, 'costly', set()); m.cost = [co.get(j, F(0)) for j in range(len(m.cname))]; m.offset = F(0); s.costly = set(co)
            try: v = s.node(c['lemma']['tree'], {}, [])
            finally: m.cost, m.offset, s.costly = keep
            if v is not None and v < F(c['lo']): raise Bad('lemma value too small')
            if c['name'] in s.id: raise Bad('cut name reused')
            s.id[c['name']] = len(s.rows); s.rows.append(co); s.lo.append(F(c['lo'])); s.hi.append(None); return
        if 'hull' not in c: return super().add_cut(c)
        m = s.m; co = {m.cid[n]: F(v) for n, v in c['hull'].items() if F(v)}; rhs = F(c['lo']); ints = [j for j in co if m.isint[j]]; cont = [j for j in co if not m.isint[j]]
        if c['name'] in s.id or c['name'].startswith('@'): raise Bad('cut name reused')
        allr = {i for j in (ints or cont) for i, _ in m.col[j]}
        rows = [i for i in allr if set(ints) <= {q for q in s.rows[i] if m.isint[q]} and sum(m.isint[q] for q in s.rows[i]) <= 2 and all(m.ub[q] != 1 for q in s.rows[i]) and any(not m.isint[q] for q in s.rows[i]) and len(s.rows[i]) <= 3 and (m.lo[i] is None or m.hi[i] is None)]
        need = sorted({q for i in rows for q in s.rows[i] if m.isint[q]} | set(ints)); free = {q for i in rows for q in s.rows[i] if not m.isint[q]}
        if not set(cont) <= free or any(co[q] < 0 for q in cont) or len(need) > 2: raise Bad('hull cut shape')
        rng = []
        for j in need:
            if m.lb[j] != 0 or m.ub[j] is None: raise Bad('hull bounds')
            w = s.semicont(j); rng.append([0] + [v for v in range(1, int(m.ub[j]) + 1) if v >= w])
        key = (tuple(rng[q][-1] for q in range(len(rng))), tuple(tuple(sorted((need.index(q) if m.isint[q] else 9, z, co.get(q, F(0)) if q in free else 0, m.ub[q] if q in free else 0) for q, z in s.rows[i].items())) + (m.lo[i], m.hi[i]) for i in sorted(rows)), tuple(co.get(j, F(0)) for j in need), rhs)
        if key not in s.__dict__.setdefault('seen', set()):
            for p in itertools.product(*rng):
                x = dict(zip(need, p)); tot = sum(co.get(j, 0) * v for j, v in x.items()); ok = True
                for i in rows:
                    act = sum(z * x[q] for q, z in s.rows[i].items() if q in x); (o, z), = [(q, z) for q, z in s.rows[i].items() if q not in x]
                    if m.lb[o] != 0: raise Bad('hull slack bound')
                    miss = act - m.hi[i] if m.hi[i] is not None else m.lo[i] - act      # must be covered by the continuous column
                    if (z < 0) != (m.hi[i] is not None): raise Bad('hull slack sign')
                    v = max(F(0), miss / abs(z))
                    if m.ub[o] is not None and v > m.ub[o]: ok = False; break
                    tot += co.get(o, 0) * v
                if ok and tot < rhs: raise Bad('hull cut %s cuts off %s' % (c['name'], p))
            s.seen.add(key)
        s.id[c['name']] = len(s.rows); s.rows.append(co); s.lo.append(rhs); s.hi.append(None)
