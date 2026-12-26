"""Independent check of block bounds. Builds on check_strong / tools/check_bound (exact fractions); nothing from the search code is used here.
New cut types, each reduced to linear inequalities that are proved by explicit multipliers on earlier rows (certificate = dual vector):
  mir: {"ints":[cols], "size":a, "v":{col:coef}, "v0":c, "U":u, "cert":mult, "cert0":mult}
       cert proves  a*sum(ints) + v + v0 >= u,  cert0 proves  v + v0 >= 0.  sum(ints) is an integer, so with k = ceil(u/a), r = u - a(k-1), 0 < r <= a:
       r*sum(ints) + v + v0 >= r*k      (sum >= k: clear;  sum <= k-1: v + v0 >= u - a*sum = r + a(k-1-sum) >= r(k - sum))
  cg:  {"use":{int col:coef >= 0}, "R":r, "g":g, "cert":mult}   cert proves  sum use x <= r;  x >= 0 integer, hence sum floor(use/g) x <= floor(r/g)
  expr: {"expr":{int col:integer}}   free row, only used for branching
Blocks: rows in the coupling set keep fixed multipliers. Every other row must have all its columns in a single block. Then
  minimum >= offset + sum_{coupling} y*side + sum_blocks min over the leaves of the block's branching tree of the leaf value."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_strong, numpy as np
from check_strong import mps, check_bound, F, Bad
class Checker(check_strong.Strong):
    def lower(s, cost, mult):
        """exact lower bound of sum(cost x) over the rows present so far"""
        m = s.m; keep = m.cost, m.offset, getattr(s, 'costly', set()); full = s.zero = getattr(s, 'zero', None) or [F(0)] * len(m.cname); m.cost = full; m.offset = F(0); s.costly = set(cost)
        for j, v in cost.items(): full[j] = v
        try: return s.leaf(mult, {}, [], True)
        finally:
            for j in cost: full[j] = F(0)
            m.cost, m.offset, s.costly = keep
    def push(s, name, row, lo, hi=None):
        if name in s.id or name.startswith('@'): raise Bad('cut name reused')
        s.id[name] = len(s.rows); s.rows.append({j: v for j, v in row.items() if v}); s.lo.append(lo); s.hi.append(hi)
    def add_cut(s, c):
        m = s.m
        if 'mir' in c:
            q = c['mir']; I = [m.cid[n] for n in q['ints']]; a = F(q['size']); v = {m.cid[n]: F(x) for n, x in q['v'].items()}; v0 = F(q['v0']); u = F(q['U'])
            if len(set(I)) != len(I) or not all(m.isint[j] for j in I) or set(I) & set(v) or a <= 0: raise Bad('mir shape')
            if s.lower({**v, **{j: a for j in I}}, q['cert']) + v0 < u: raise Bad('mir base row not proved ' + c['name'])
            if s.lower(v, q['cert0']) + v0 < 0: raise Bad('mir slack not proved nonnegative ' + c['name'])
            k = math.ceil(u / a); r = u - a * (k - 1); assert 0 < r <= a
            return s.push(c['name'], {**v, **{j: r for j in I}}, r * k - v0)
        if 'cg' in c:
            q = c['cg']; use = {m.cid[n]: F(x) for n, x in q['use'].items()}; R = F(q['R']); g = F(q['g'])
            if g <= 0 or any(x < 0 or not m.isint[j] or m.lb[j] is None or m.lb[j] < 0 for j, x in use.items()): raise Bad('cg shape')
            if s.lower({j: -x for j, x in use.items()}, q['cert']) < -R: raise Bad('cg base row not proved ' + c['name'])
            return s.push(c['name'], {j: F(-math.floor(x / g)) for j, x in use.items()}, F(-math.floor(R / g)))
        if 'expr' in c:
            e = {m.cid[n]: F(x) for n, x in c['expr'].items()}
            if not all(m.isint[j] and x.denominator == 1 for j, x in e.items()): raise Bad('expression not integral')
            return s.push(c['name'], e, None)
        return super().add_cut(c)
    def blocks(s, coupling, y, blockof):
        """fix the multipliers y (row index -> fraction) on the coupling rows; blockof[j] = block of column j. Returns the constant part."""
        m = s.m; n = len(m.cname); coupling = set(coupling); s.of = blockof; base = m.offset; s.red = list(m.cost); s.rb = [-1] * len(s.rows)
        if not set(y) <= coupling: raise Bad('multiplier outside the coupling rows')
        for i, w in y.items():
            side = s.lo[i] if w > 0 else s.hi[i]
            if side is None: raise Bad('coupling multiplier on an infinite side')
            base += w * side
            for j, a in s.rows[i].items(): s.red[j] -= w * a
        for i, r in enumerate(s.rows):
            if i in coupling: continue
            b = {blockof[j] for j, a in r.items() if a}
            if len(b) > 1: raise Bad('row %d joins two blocks' % i)
            if b: s.rb[i], = b
        s.base = base; return base
    def prepare(s, B, yden):
        """integer data of block B: all numbers over common denominators, multipliers are integers over yden"""
        m = s.m; J = [j for j in range(len(m.cname)) if s.of[j] == B]; R = [i for i in range(len(s.rows)) if s.rb[i] == B]; q = type('Data', (), {})(); q.J = J; q.R = R; q.jx = {j: x for x, j in enumerate(J)}; q.rx = {i: x for x, i in enumerate(R)}; q.yd = yden
        ent = [[] for _ in J]
        for i in R:
            for j, a in s.rows[i].items():
                if a: ent[q.jx[j]].append((q.rx[i], a))
        q.DA = math.lcm(*{a.denominator for e in ent for _, a in e}, *{(s.red[j] * yden).denominator for j in J}); lb = [m.lb[j] if m.lb[j] is not None else s.il[j] for j in J]; ub = [m.ub[j] if m.ub[j] is not None else s.iu[j] for j in J]
        q.DB = math.lcm(*{v.denominator for v in lb + ub if v is not None}, *{v.denominator for i in R for v in (s.lo[i], s.hi[i]) if v is not None}); ob = lambda L: np.array([0 if v is None else int(v * q.DB) for v in L], dtype=object)
        q.cost = np.array([int(s.red[j] * yden * q.DA) for j in J], dtype=object); q.zero = np.array([0] * len(J), dtype=object); q.lb = ob(lb); q.ub = ob(ub); q.nl = np.array([v is None for v in lb]); q.nu = np.array([v is None for v in ub]); q.lo = ob([s.lo[i] for i in R]); q.hi = ob([s.hi[i] for i in R]); q.nlo = np.array([s.lo[i] is None for i in R]); q.nhi = np.array([s.hi[i] is None for i in R])
        ne = [x for x, e in enumerate(ent) if e]; q.ne = np.array(ne, dtype=int); q.ptr = np.cumsum([0] + [len(ent[x]) for x in ne])[:-1]; q.ri = np.array([i for x in ne for i, _ in ent[x]], dtype=int); q.av = np.array([int(a * q.DA) for x in ne for _, a in ent[x]], dtype=object); return q
    def value(s, q, mult, box, rbox, cost=True):
        """exact dual value of block data q. mult: {row index: integer over yden}; box: {int column: (l,u)}; rbox: {row index: (l,u)} for branching rows"""
        lo, hi, nlo, nhi, lb, ub = q.lo, q.hi, q.nlo, q.nhi, q.lb, q.ub
        if rbox:
            lo, hi, nlo, nhi = lo.copy(), hi.copy(), nlo.copy(), nhi.copy()
            for i, (l, u) in rbox.items(): x = q.rx[i]; nlo[x] = l is None; nhi[x] = u is None; lo[x] = 0 if l is None else int(l) * q.DB; hi[x] = 0 if u is None else int(u) * q.DB
        if box:
            lb, ub = lb.copy(), ub.copy()
            for j, (l, u) in box.items(): x = q.jx[j]; lb[x] = int(l) * q.DB; ub[x] = int(u) * q.DB
        y = np.zeros(len(q.R), dtype=object); sg = np.zeros(len(q.R), dtype=int)
        for i, w in mult.items():
            if w: x = q.rx[i]; y[x] = int(w); sg[x] = 1 if w > 0 else -1
        if ((sg > 0) & nlo).any() or ((sg < 0) & nhi).any(): raise Bad('multiplier on an infinite side')
        z = np.flatnonzero(sg); val = q.DA * sum(int(y[x]) * int(lo[x] if sg[x] > 0 else hi[x]) for x in z); d = (q.cost if cost else q.zero).copy()
        if len(q.ne): d[q.ne] = d[q.ne] - np.add.reduceat(q.av * y[q.ri], q.ptr)
        neg = np.flatnonzero(d < 0); pos = np.flatnonzero(d > 0)
        if q.nu[neg].any() or q.nl[pos].any(): raise Bad('residual on an unbounded column')
        return F(val + int((d[neg] * ub[neg]).sum()) + int((d[pos] * lb[pos]).sum()), q.yd * q.DA * q.DB)
    def tree_leaves(s, nodes, name2):
        """leaves of a branching tree given as a list of nodes {"v","f","l","r"}; name2 maps a branching name to ('c', column) or ('r', row index)"""
        m = s.m; out = []; stk = [(0, {}, {}, None)]; seen = set()
        while stk:
            i, box, rbox, par = stk.pop(); n = nodes[i]; me = (box, rbox)
            if i in seen: raise Bad('node used twice')
            seen.add(i)
            if 'v' not in n: out.append((box, rbox, n, par)); continue
            f = n['f']; k, x = name2(n['v'])
            if type(f) is not int: raise Bad('branch value')
            if k == 'c':
                if not m.isint[x]: raise Bad('branch on a continuous column')
                l, u = box.get(x, (m.lb[x], m.ub[x])); a = (l, min(u, F(f))); b = (max(l, F(f + 1)), u); stk += [(n[z], {**box, x: w}, rbox, me) for z, w in (('l', a), ('r', b)) if w[0] <= w[1]]
            else:
                if any(not m.isint[j] or a.denominator != 1 for j, a in s.rows[x].items()): raise Bad('branch row not integral')
                l, u = rbox.get(x, (None, None)); a = (l, F(f) if u is None else min(u, F(f))); b = (F(f + 1) if l is None else max(l, F(f + 1)), u); stk += [(n[z], box, {**rbox, x: w}, me) for z, w in (('l', a), ('r', b)) if None in w or w[0] <= w[1]]
        return out
