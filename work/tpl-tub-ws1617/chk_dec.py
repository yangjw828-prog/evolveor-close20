"""Independent exact checker for decomposition certificates of tpl-tub-ws1617 (reads only the original MPS and the certificate).

Usage: chk_dec.py model.mps.gz cert.json.gz
Relaxation used (every step below is verified on the original rows):
 * columns that differ only in the tutorial index are summed (classes); rows that differ only in the tutorial index are summed.
   A summed row is accepted only if its coefficients are constant on every class.  Class cost must be constant.
 * clq: pairwise conflicts of binary columns, each pair must occur together in an original row sum <= 1 with unit coefficients.
 * student problems: for listed students the costs are split, x = copy in the course + copy in the student's own conflict system;
   the split is free, both parts are bounded separately (Lagrangian decomposition).
 * lnk: x[s,v,P] <= n[v,P].  gm/gall: m[g,P] = product of the members' x[.,P];  c_g + sum_P m[g,P] >= 1.
All arithmetic is integer: multipliers are integers over S = 2^20.
A block (one or several courses, or one student) is bounded by a branching tree on integer classes; a leaf is an exact dual bound, a Farkas
proof, or again a decomposition of the block into parts.
"""
import sys, os, re, json, gzip, collections, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps
S = 1 << 20; BIG = 1 << 40; LIM = 1 << 62; dd = collections.defaultdict
def need(c, *z):
    if not c: raise SystemExit(json.dumps({'accepted': False, 'error': ' '.join(map(str, z))}))
def I(q): need(q.denominator == 1, 'non-integer number'); return int(q)

CP = [('x', r'X_s-(\d+)_v-(\d+)_per-(.*)'), ('n', r'Y#_tut-v-(\d+)-\d+_per-(.*)'), ('w', r'Y_tut-v-(\d+)-\d+_(ts-\d+-\d+)_r-(\d+)'), ('z', r'Z_g-(\d+)_per-(.*)'), ('a', r'a_s-(\d+)_v-(\d+)'), ('c', r'c_g-(\d+)'), ('b', r'b#_tut-v-(\d+)-\d+'), ('d', r'd_v-(\d+)_per-(.*)')]
RP = [('stu', r'Student_takes_course_\(s-(\d+),_v-(\d+)\)'), ('grp', r'Set_GroupVar_if_member_is_scheduled_\(g-(\d+),_s-(\d+),_per-(.*)\)'), ('gone', r'Group_scheduled_only_at_one_period_\(g-(\d+)\)'),
      ('gpen', r'Penalty_if_member_was_not_assigned_at_all\(_g-(\d+),_s-(\d+)\)'), ('tut', r'Tut_has_to_take_place_\(tut-v-(\d+)-\d+\)'), ('amt', r'Right_amount_tuts_at_every_timeslot_\(tut-v-(\d+)-\d+,_(ts-\d+-\d+)\)'),
      ('cap', r'Not_too_many_students_*\(v-(\d+),_(ts-\d+-\d+)\).*'), ('min', r'Assure_min_number_students_per_period_*\(v-(\d+),_per-(.*?)\)?')]

class Model:
    def __init__(s, path):
        m = s.m = mps.read(path); need(not m.negated and m.offset == 0, 'sense/offset'); n = len(m.cname); cp = [(k, re.compile(p)) for k, p in CP]; rp = [(k, re.compile(p)) for k, p in RP]
        s.cls = [None] * n; s.mem = dd(list); s.cost = {}; lb = [I(v) if v is not None else None for v in m.lb]; ub = [None if v is None else I(v) for v in m.ub]; need(None not in lb and min(lb) >= 0, 'lower bounds')
        for j, nm in enumerate(m.cname):
            for k, p in cp:
                q = p.fullmatch(nm)
                if q: break
            else: need(0, 'column name', nm)
            c = '|'.join((k,) + q.groups()); s.cls[j] = c; s.mem[c].append(j); need(s.cost.setdefault(c, I(m.cost[j])) == I(m.cost[j]), 'class cost', c)
        for c, M in s.mem.items(): need(c[0] in 'xnwz' and all(m.isint[j] for j in M) or c[0] in 'ab' or c[0] in 'cd' and len(M) == 1, 'integrality', c)      # a, b: see lattice()
        rows = [[] for _ in m.rname]
        for j, c in enumerate(m.col):
            for i, a in c:
                if a: rows[i].append((j, I(a)))
        s.rows = rows; fam = dd(list); s.pair = dd(set); s.names = {}
        for i, nm in enumerate(m.rname):
            r = rows[i]; lo, hi = m.lo[i], m.hi[i]
            if len(r) == 1 and r[0][1] == 1:                       # single-column rows are bounds
                j = r[0][0]
                if lo is not None: lb[j] = max(lb[j], I(lo))
                if hi is not None: ub[j] = I(hi) if ub[j] is None else min(ub[j], I(hi))
            if hi is not None and all(a == 1 for _, a in r):
                h = I(hi)
                for j, _ in r: ub[j] = h if ub[j] is None else min(ub[j], h)       # all columns are nonnegative
                if h == 1 and len(r) > 1:
                    for j, _ in r: s.pair[j].add(i)
            for k, p in rp:
                q = p.fullmatch(nm)
                if q: fam['|'.join((k,) + q.groups())].append(i); break
            else: s.names['room|' + nm] = i
        s.fam = fam; s.lb = {c: sum(lb[j] for j in M) for c, M in s.mem.items()}; s.ub = {c: None if any(ub[j] is None for j in M) else sum(ub[j] for j in M) for c, M in s.mem.items()}
        for i, r in enumerate(rows):                # a class lying completely in a row  sum <= hi  with unit coefficients
            if len(r) > 1 and m.hi[i] is not None and all(a == 1 for _, a in r):
                for c, k in collections.Counter(s.cls[j] for j, _ in r).items():
                    if k == len(s.mem[c]) and k > 1: s.ub[c] = min(s.ub[c], I(m.hi[i]))
        s.cache = {}; s.members = dd(set); s.opts = dd(set)
        for k in fam:
            if k.startswith('grp|'): _, g, st, P = k.split('|'); s.members[g].add(st)
        for c in s.mem:
            if c[0] == 'x': _, st, v, P = c.split('|'); s.opts[st, v].add(P)
        s.gv = {}
        for k in fam:                      # slots without room columns: no tutorials, hence no students
            if k.startswith('amt|'):
                r, lo, hi = s.agg(k)
                if hi == 0 and r and all(a > 0 for a in r.values()):
                    for c in r: s.ub[c] = 0
            if k.startswith('cap|'):
                r, lo, hi = s.agg(k)
                if lo == 0 and r and all(a < 0 for a in r.values()):
                    for c in r: s.ub[c] = 0
    def agg(s, k):
        """aggregated original row: {class: coef}, lo, hi"""
        if k in s.cache: return s.cache[k]
        ids = s.fam.get(k) or ([s.names[k]] if k in s.names else None); need(ids, 'unknown row', k); tot = dd(int); lo = hi = 0
        for i in ids:
            for j, a in s.rows[i]: tot[j] += a
            l, h = s.m.lo[i], s.m.hi[i]; lo = None if lo is None or l is None else lo + I(l); hi = None if hi is None or h is None else hi + I(h)
        out = {}
        for j, a in tot.items():
            c = s.cls[j]
            if c not in out: need(all(tot.get(q, 0) == a for q in s.mem[c]), 'coefficients differ inside class', k, c); out[c] = a
        out = {c: a for c, a in out.items() if a}
        if k.startswith('cap|'): out = {c: -a for c, a in out.items()}; lo, hi = (None if hi is None else -hi), (None if lo is None else -lo)
        s.cache[k] = out, lo, hi; return s.cache[k]
    def row(s, k):
        """row k as ({class: coef}, lo, hi); derived rows are proved here"""
        t = k.split('|')
        if t[0] == 'clq':
            cs = k[4:].split('&'); js = [s.mem[c][0] for c in cs]; need(all(c[0] == 'x' and len(s.mem[c]) == 1 for c in cs) and len(set(js)) == len(js), 'clique', k)
            for p in range(len(js)):
                for q in range(p): need(s.pair[js[p]] & s.pair[js[q]], 'no conflict', cs[p], cs[q])
            return {c: 1 for c in cs}, None, 1
        if t[0] == 'lnk':
            _, st, v, P = t; x = 'x|%s|%s|%s' % (st, v, P); n = 'n|%s|%s' % (v, P); need(n in s.mem and x in s.mem and s.ub[x] <= 1, 'link columns')
            for sl in re.findall(r'ts-\d+-\d+', P):
                A, C = 'amt|%s|%s' % (v, sl), 'cap|%s|%s' % (v, sl)
                if A not in s.fam or C not in s.fam: continue
                r, lo, hi = s.agg(A); q, lo2, hi2 = s.agg(C)
                if lo == hi == 0 and lo2 == 0 and r.get(n) == 1 and all(c == n or (c[0] == 'w' and a == -1) for c, a in r.items()) and q.get(x) == -1 and all((c[0] == 'x' and a < 0) or (c[0] == 'w' and r.get(c) == -1) for c, a in q.items()): return {n: 1, x: -1}, 0, None
            need(0, 'link not implied', k)
        if t[0] in ('gm', 'gall'):
            g = t[1]; ms = sorted(s.members[g]); vs = {next(c for c in s.agg('grp|%s|%s|%s' % (g, st, P))[0] if c[0] == 'x').split('|')[2] for st in ms for P in [next(k2 for k2 in s.optg(g, st))]}; need(len(vs) == 1, 'group course'); v = vs.pop(); s.gv[g] = v
            com = set.intersection(*(s.opts[st, v] for st in ms))
            if t[0] == 'gm': need(t[2] in ms and t[3] in com, 'gm'); return {'x|%s|%s|%s' % (t[2], v, t[3]): 1, 'm|%s|%s' % (g, t[3]): -1}, 0, None
            one, lo, hi = s.agg('gone|' + g); cg = 'c|' + g; need(hi == 1 and one.get(cg) == -1 and all(c == cg or (c[0] == 'z' and a == 1) for c, a in one.items()), 'gone', g)
            for st in ms:
                r, lo, hi = s.agg('gpen|%s|%s' % (g, st)); need(r == {cg: 1, 'a|%s|%s' % (st, v): -1} and lo == 0, 'gpen', g, st)
                r, lo, hi = s.agg('stu|%s|%s' % (st, v)); need(lo == hi == 1 and r == {**{'x|%s|%s|%s' % (st, v, P): 1 for P in s.opts[st, v]}, 'a|%s|%s' % (st, v): 1}, 'stu', st, v)
                for P in s.opts[st, v]: r, lo, hi = s.agg('grp|%s|%s|%s' % (g, st, P)); need(lo == 0 and r == {'z|%s|%s' % (g, P): 1, 'x|%s|%s|%s' % (st, v, P): -1} and one.get('z|%s|%s' % (g, P)) == 1, 'grp', g, st, P)
            return {**{'m|%s|%s' % (g, P): 1 for P in com}, cg: 1}, 1, None
        if t[0] == 'sub':                 # a packing row restricted to some courses (all columns are nonnegative)
            vs = set(t[1].split(',')); r, lo, hi = s.row('|'.join(t[2:])); need(t[2] == 'room' and hi is not None and all(a > 0 and c[0] == 'w' for c, a in r.items()), 'restricted row', k); return {c: a for c, a in r.items() if c.split('|')[1] in vs}, None, hi
        return s.agg(k)
    def optg(s, g, st):
        if not hasattr(s, 'og'):
            s.og = dd(list)
            for k in s.fam:
                if k.startswith('grp|'): _, a, b, P = k.split('|'); s.og[a, b].append(P)
        return s.og[g, st]
    def lattice(s):
        """Every feasible point can be rounded to one with integer objective and no larger cost."""
        m = s.m; cont = [j for j in range(len(m.cname)) if not m.isint[j]]; done = set(); left = []
        need(all(c.denominator == 1 and c >= 0 for j, c in enumerate(m.cost) if not m.isint[j]) and all(c.denominator == 1 for c in m.cost), 'cost')
        cs = set(cont)
        for j in cont:      # defined by an equality whose other columns are integer
            for i, a in m.col[j]:
                r = s.rows[i]
                if m.lo[i] is not None and m.lo[i] == m.hi[i] and abs(a) == 1 and I(m.lo[i]) is not None and all(q == j or q not in cs for q, _ in r): done.add(j); break
            else: need(s.cls[j][0] not in 'ab', 'a and b must be integer by their equality row', m.cname[j]); left.append(j)
        for j in left:      # only lower limits: the smallest feasible value is a maximum of integers
            need(m.lb[j] is not None and m.lb[j].denominator == 1, 'bounds of', m.cname[j])      # an upper bound is harmless: the value only goes down
            for i, a in m.col[j]:
                need((a == 1 and m.hi[i] is None and I(m.lo[i]) is not None) or (a == -1 and m.lo[i] is None and I(m.hi[i]) is not None), 'row side', m.rname[i]); need(all(q == j or q not in cs or q in done for q, _ in s.rows[i]), 'continuous neighbour', m.rname[i])
        return {'continuous': len(cont), 'defined by equality': len(done), 'maximum of integers': len(left)}

class Proof:
    def __init__(s, M, cert):
        s.M = M; s.cert = cert; s.cols = sorted(set(M.mem) - {None}); derived = set(); R = []
        for k in cert['rows']:
            q = M.row(k); R.append(q); derived |= {c for c in q[0] if c[0] == 'm'}
        s.cols += sorted(derived); s.cid = {c: j for j, c in enumerate(s.cols)}; n = len(s.cols)
        gv = {}
        for k in M.fam:
            if k.startswith('gpen|') or k.startswith('grp|'): q = M.agg(k)[0]; t = k.split('|'); c = next(c for c in q if c[0] in 'xa'); need(gv.setdefault(t[1], c.split('|')[2]) == c.split('|')[2], 'group in two courses')
        bl = []
        for c in s.cols: t = c.split('|'); bl.append(int(gv[t[1]]) if c[0] in 'zcm' else int(t[2]) if c[0] in 'xa' else int(t[1]))
        s.blk = np.array(bl); s.vs = sorted(set(bl)); s.cost = np.array([M.cost.get(c, 0) for c in s.cols], np.int64) * S; s.lb = np.array([M.lb.get(c, 0) for c in s.cols], np.int64)
        s.ub = np.array([1 if c[0] == 'm' else BIG if M.ub[c] is None else M.ub[c] for c in s.cols], np.int64); s.isint = np.array([c[0] != 'd' and c[0] != 'c' for c in s.cols])
        ri = [i for i, q in enumerate(R) for _ in q[0]]; rj = [s.cid[c] for q in R for c in q[0]]; rv = [a for q in R for a in q[0].values()]
        s.A = sp.csr_matrix((np.array(rv, np.int64), (ri, rj)), shape=(len(R), n)); s.lo = [q[1] for q in R]; s.hi = [q[2] for q in R]
        s.rb = []
        for i in range(len(R)): b = set(s.blk[s.A.indices[s.A.indptr[i]:s.A.indptr[i + 1]]]); s.rb.append(b.pop() if len(b) == 1 else None)
        s.J = {v: np.flatnonzero(s.blk == v) for v in s.vs}; sj = dd(list)
        for j, c in enumerate(s.cols):
            if c[0] in 'xa': sj[c.split('|')[1]].append(j)
        s.SJ = {k: np.array(q) for k, q in sj.items()}; s.leaves = s.nodes = s.rounds = 0; s.cut = cert['cutoff']; s.last = None; s.JB = {}
        s.absA = abs(s.A)
    def comb(s, ids, y):
        """multipliers -> (sum y*side, A'y) in exact integers"""
        ids = np.array(ids, int); y = np.array(y, np.int64); tot = 0
        for i, v in zip(ids, y.tolist()): side = s.lo[i] if v > 0 else s.hi[i]; need(v == 0 or side is not None, 'multiplier on an infinite side', s.cert['rows'][i]); tot += v * side if v else 0
        z = np.zeros(s.A.shape[0], np.int64); np.add.at(z, ids, y); need(float((s.absA.T.astype(float) @ np.abs(z).astype(float)).max(initial=0)) < LIM / 4, 'overflow'); return tot, s.A.T @ z
    def cols_of(s, key):
        """columns of a block: 's|student' or a comma separated list of courses"""
        if key not in s.JB: s.JB[key] = s.SJ[key[2:]] if key.startswith('s|') else np.flatnonzero(np.isin(s.blk, [int(v) for v in key.split(',')]))
        return s.JB[key]
    def dec(s, key, R, rc, lb, ub, thr):
        """Lagrangian decomposition of a block: multipliers on rows inside the block, split costs of some students, one proof per part.
        Returns the bound, the bounds of the parts and the implied boxes; None if some part is empty."""
        J = s.cols_of(key); ids, y = R['y']; tot, g = s.comb(ids, y); z = g != 0; z[J] = False; need(not z.any(), 'priced row leaves the block', key); r = rc - g; stu = 0
        need(sorted(v for k in R['trees'] for v in k.split(',')) == sorted(key.split(',')), 'the parts are no partition of', key)
        for h, (js, us) in R.get('u', {}).items():
            w = np.zeros(len(s.cols), np.int64); cj = [s.cid[c] for c in js]; need(len(set(cj)) == len(cj) and all(c[0] in 'xa' and c.split('|')[1] == h for c in js) and all(type(q) is int and abs(q) < 1 << 45 for q in us), 'student columns', h); w[cj] = us; z = w != 0; z[J] = False; need(not z.any(), 'student column outside the block', h)
            r = r - w; b = s.tree('s|' + h, R['st'][h], w, lb, ub, -LIM)[0]
            if b is None: return None
            stu += b
        val = {}
        for k in R['trees']:
            val[k] = s.tree(k, R['trees'][k], r, lb, ub, -LIM)[0]
            if val[k] is None: return None
        L = tot + stu + sum(val.values()); nl, nu = lb[J], ub[J]
        if thr > -LIM and L <= thr:
            for k in R['trees']: _, l, u = s.tree(k, R['trees'][k], r, lb, ub, thr - (L - val[k])); q = np.searchsorted(J, s.cols_of(k)); nl[q] = np.maximum(nl[q], l); nu[q] = np.minimum(nu[q], u)
        return L, nl, nu, val, r
    def tree(s, key, t, rc, lb, ub, thr):
        """bound over the box and, given thr, implied tighter bounds for points of value <= thr"""
        J = s.cols_of(key)
        if 'q' in t:
            j = s.cid[t['q']]; k = t['k']; need((J == j).any() and s.isint[j] and type(k) is int, 'branch'); out = []
            for d, sd in ((0, 'l'), (1, 'r')):
                l, u = lb, ub
                if d: l = lb.copy(); l[j] = max(l[j], k + 1)
                else: u = ub.copy(); u[j] = min(u[j], k)
                if l[j] > u[j]: continue
                out.append(s.tree(key, t[sd], rc, l, u, thr))
            out = [o for o in out if o[0] is not None]
            if not out: return None, None, None
            return min(o[0] for o in out), np.min([o[1] for o in out], 0), np.max([o[2] for o in out], 0)
        if 'd' in t:
            o = s.dec(key, t['d'], rc, lb, ub, thr)
            if o is None: return None, None, None
            if o[0] > thr and thr > -LIM: return o[0], np.full(len(J), BIG), np.full(len(J), -BIG)
            return o[0], o[1], o[2]
        s.leaves += 1; fk = 'f' in t; ids, y = t['f'] if fk else t['y']
        tot, g = s.comb(ids, y); r = (0 if fk else rc[J]) - g[J]; l, u = lb[J], ub[J]
        z = g != 0; z[J] = False; need(not z.any(), 'foreign column'); p, n = r > 0, r < 0; need(not (n & (u >= BIG)).any(), 'negative reduced cost on an unbounded column'); need(float((np.abs(r[p]).astype(float) * l[p]).sum() + (np.abs(r[n]).astype(float) * u[n]).sum()) < LIM / 4, 'overflow')
        val = tot + int((r[p] * l[p]).sum()) + int((r[n] * u[n]).sum())
        if fk: need(val > 0, 'Farkas value'); return None, None, None
        if val > thr: return val, np.full(len(J), BIG), np.full(len(J), -BIG)
        nl, nu = l.copy(), u.copy(); room = thr - val; it = s.isint[J]
        q = p & it; nu[q] = np.minimum(u[q], l[q] + room // r[q]); q = n & it; nl[q] = np.maximum(l[q], u[q] - room // (-r[q])); return val, nl, nu
    def node(s, N, lb, ub, depth=0):
        """integer (scaled) lower bound valid for all points of the box with objective <= cutoff; None if there are none"""
        s.nodes += 1; best = -BIG * S; lb, ub = lb.copy(), ub.copy(); T = s.cut * S; top = ','.join(map(str, s.vs))
        for R in N.get('rounds', []):
            s.rounds += 1; o = s.dec(top, R, s.cost, lb, ub, T)
            if o is None: return None
            L, l, u, val, rc = o; best = max(best, L)
            if s.rounds == 1: s.last = {k: round(b / S, 3) for k, b in val.items()}
            if L > T: return None
            J = s.cols_of(top); lb[J] = np.maximum(lb[J], l); ub[J] = np.minimum(ub[J], u); own = {int(v): k for k in val for v in k.split(',')}
            for P in R.get('probe', []):
                j = s.cid[P['q']]; key = own[int(s.blk[j])]; k = P['k']; need(s.isint[j] and type(k) is int, 'probe'); l, u = lb.copy(), ub.copy()
                if P['side'] == 'u': l[j] = max(l[j], k + 1)          # show x_j >= k+1 impossible
                else: u[j] = min(u[j], k - 1)
                if l[j] <= u[j]: b = s.tree(key, P['tree'], rc, l, u, -LIM)[0]; need(b is None or L - val[key] + b > T, 'probe too weak', P['q'])
                if P['side'] == 'u': ub[j] = min(ub[j], k)
                else: lb[j] = max(lb[j], k)
            if (lb > ub).any(): return None
        if 'q' in N:
            j = s.cid[N['q']]; k = N['k']; need(s.isint[j] and type(k) is int, 'global branch'); out = []
            for d, key in ((0, 'l'), (1, 'r')):
                l, u = lb.copy(), ub.copy()
                if d: l[j] = max(l[j], k + 1)
                else: u[j] = min(u[j], k)
                if l[j] <= u[j]: out.append(s.node(N[key], l, u, depth + 1))
            out = [o for o in out if o is not None]
            if not out: return None
            return max(best, min(out))
        return best

if __name__ == '__main__':
    sys.setrecursionlimit(100000); cert = json.load(gzip.open(sys.argv[2], 'rt')); M = Model(sys.argv[1]); need(cert['model_sha256'] == M.m.sha256, 'different model'); need(cert['scale'] == S, 'scale'); lat = M.lattice()
    P = Proof(M, cert); b = P.node(cert['node'], P.lb, P.ub); T = P.cut
    # raw bound: optimum >= min(cutoff + 1, b) since the objective of some optimal point is an integer
    from fractions import Fraction as F
    raw = F(T + 1) if b is None else min(F(b, S), F(T + 1)); L = -((-raw.numerator) // raw.denominator)
    print(json.dumps({'accepted': True, 'model_sha256': M.m.sha256, 'cutoff': T, 'closed': b is None, 'raw_bound': str(raw), 'raw_float': float(raw), 'lattice': lat, 'integer_bound': L, 'nodes': P.nodes, 'rounds': P.rounds, 'leaves': P.leaves, 'rows used': len(cert['rows']), 'course bounds': P.last}, indent=1))
