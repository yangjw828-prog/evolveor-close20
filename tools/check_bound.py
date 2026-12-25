"""Exact replay of a global lower-bound certificate (minimisation form).

{"model_sha256": ..., "cuts": [CUT...], "tree": NODE}
CUT   {"name": n, "mult": {row: y}, "flip": [cols]}   Chvatal-Gomory cut from earlier rows
NODE  {"expr": {col: int}, "floor": k, "left": NODE, "right": NODE}    expr<=k  |  expr>=k+1
      {"mult": {row: y}}      leaf, dual bound      {"farkas": {row: y}}   leaf, infeasible
In a leaf "@d" is the branching row added at depth d (root split = 0). y>0 uses the
row's lower side, y<0 its upper side. Column residuals are paid at the worse bound.
Nothing in the file is trusted except as a proposal; missing pieces are errors.
"""
import json, math, sys
from fractions import Fraction as F
from functools import reduce
import mps
sys.setrecursionlimit(100000)
class Bad(Exception): pass

class Checker:
    def __init__(s, m):
        s.m = m; s.rows = [None] * len(m.rname)
        for j, c in enumerate(m.col):
            for i, a in c:
                if s.rows[i] is None: s.rows[i] = {}
                s.rows[i][j] = s.rows[i].get(j, 0) + a
        s.rows = [r or {} for r in s.rows]
        s.lo = list(m.lo); s.hi = list(m.hi); s.id = dict(m.rid); s.leaves = 0
        s.il = list(m.lb); s.iu = list(m.ub); s.imply()

    def imply(s, rounds=6):
        """Fill infinite column bounds from exact row activities (valid for every feasible point)."""
        m = s.m; need = {j for j in range(len(m.cname)) if s.il[j] is None or s.iu[j] is None}
        rows = sorted({i for j in need for i, _ in m.col[j]})
        for _ in range(rounds):
            hit = False
            for i in rows:
                row = s.rows[i]
                for sg, side in ((1, s.lo[i]), (-1, s.hi[i])):      # sg*row >= sg*side
                    if side is None: continue
                    top = F(0); inf = []                             # max of sg*row
                    for j, a in row.items():
                        if not a: continue
                        b = s.iu[j] if sg * a > 0 else s.il[j]
                        if b is None:
                            inf.append(j)
                            if len(inf) > 1: break
                        else: top += sg * a * b
                    if len(inf) > 1: continue
                    for j in (inf or [j for j in row if j in need]):
                        a = sg * row[j]
                        if not a: continue
                        own = 0 if inf else a * (s.iu[j] if a > 0 else s.il[j])
                        v = (sg * side - (top - own)) / a            # a*x_j >= sg*side - rest
                        if a > 0 and s.il[j] is None: s.il[j] = v; hit = True
                        if a < 0 and s.iu[j] is None: s.iu[j] = v; hit = True
            if not hit: break

    def combine(s, mult, local=()):
        agg = {}; rhs = F(0)
        for name, y in mult.items():
            y = F(y)
            if not y: continue
            if name.startswith('@') and name not in s.id:
                row, lo, hi = local[int(name[1:])]
            else:
                i = s.id[name]; row, lo, hi = s.rows[i], s.lo[i], s.hi[i]
            side = lo if y > 0 else hi
            if side is None: raise Bad('multiplier on infinite side of ' + name)
            rhs += y * side
            for j, a in row.items(): agg[j] = agg.get(j, 0) + y * a
        return agg, rhs

    def add_cut(s, c):
        m = s.m
        if c['name'] in s.id or c['name'].startswith('@'): raise Bad('cut name reused ' + c['name'])
        agg, rhs = s.combine(c['mult']); flip = {m.cid[n] for n in c.get('flip', [])}; new = {}
        for j, a in agg.items():                       # substitute x = l + t  or  x = u - t, t >= 0
            if not a: continue
            b = m.ub[j] if j in flip else m.lb[j]    # original bounds only
            if b is None: raise Bad('cut needs a finite bound on ' + m.cname[j])
            rhs -= a * b; at = -a if j in flip else a
            if m.isint[j]:
                if F(b).denominator != 1: raise Bad('fractional integer bound')
                at = math.ceil(at)
            elif at > 0: raise Bad('positive continuous coefficient on ' + m.cname[j])
            else: at = 0
            if at: new[j] = at
        rhs = F(math.ceil(rhs)); out = {}
        for j, at in new.items():
            if j in flip: out[j] = F(-at); rhs -= at * m.ub[j]
            else: out[j] = F(at); rhs += at * m.lb[j]
        s.id[c['name']] = len(s.rows); s.rows.append(out); s.lo.append(rhs); s.hi.append(None)

    def leaf(s, mult, box, local, cost):
        m = s.m; agg, rhs = s.combine(mult, local); val = rhs
        keys = set(agg) | s.costly if cost else agg
        for j in keys:
            d = (m.cost[j] if cost else 0) - agg.get(j, 0)
            if not d: continue
            l, u = box.get(j, (m.lb[j], m.ub[j])); b = l if d > 0 else u
            if b is None: b = s.il[j] if d > 0 else s.iu[j]
            if b is None: raise Bad('residual %g on unbounded column %s' % (float(d), m.cname[j]))
            val += d * b
        return val + (m.offset if cost else 0)

    def node(s, n, box, local):
        """Lower bound over this node; None if proved empty."""
        m = s.m
        if 'expr' in n:
            e = {m.cid[c]: F(v) for c, v in n['expr'].items() if F(v)}; k = n['floor']
            if type(k) is not int or not e: raise Bad('bad branching')
            for j, v in e.items():
                if not m.isint[j] or v.denominator != 1: raise Bad('branch on non-integer expression')
            out = []
            for key, row in (('left', (e, None, F(k))), ('right', (e, F(k + 1), None))):
                if key not in n: raise Bad('missing child')
                b = box
                if len(e) == 1:
                    (j, v), = e.items()
                    if v == 1:
                        l, u = box.get(j, (m.lb[j], m.ub[j]))
                        if key == 'left': u = F(k) if u is None else min(u, F(k))
                        else: l = F(k + 1) if l is None else max(l, F(k + 1))
                        if l is not None and u is not None and l > u: out.append(None); continue
                        b = dict(box); b[j] = (l, u)
                out.append(s.node(n[key], b, local + [row]))
            live = [b for b in out if b is not None]
            return min(live) if live else None
        s.leaves += 1
        if 'farkas' in n:
            if s.leaf(n['farkas'], box, local, False) > 0: return None
            raise Bad('Farkas leaf is not a contradiction')
        return s.leaf(n['mult'], box, local, True)

    def lattice(s):
        """Objective values lie in offset + h*Z; None if a priced column is continuous."""
        cs = [(j, c) for j, c in enumerate(s.m.cost) if c]
        if not cs or any(not s.m.isint[j] for j, _ in cs): return None
        den = reduce(math.lcm, (c.denominator for _, c in cs))
        return F(reduce(math.gcd, (abs(int(c * den)) for _, c in cs)), den)

    def run(s, cert):
        if cert.get('model_sha256') != s.m.sha256: raise Bad('certificate is for a different model file')
        for c in cert.get('cuts', []): s.add_cut(c)
        s.costly = {j for j, c in enumerate(s.m.cost) if c}
        raw = s.node(cert['tree'], {}, []); h = s.lattice(); L = raw
        if raw is not None and h: L = s.m.offset + h * math.ceil((raw - s.m.offset) / h)
        return raw, L, h

if __name__ == '__main__':
    m = mps.read(sys.argv[1]); c = Checker(m)
    try: raw, L, h = c.run(json.load(open(sys.argv[2])))
    except (Bad, KeyError) as e:
        print(json.dumps({'accepted': False, 'error': repr(e)})); sys.exit(1)
    print(json.dumps({'accepted': True, 'infeasible': raw is None, 'model_sha256': m.sha256, 'leaves': c.leaves,
        'raw_bound': str(raw), 'lattice_step': str(h), 'lower_bound_min_sense': str(L),
        'lower_bound_float': None if L is None else float(L)}, indent=1))
