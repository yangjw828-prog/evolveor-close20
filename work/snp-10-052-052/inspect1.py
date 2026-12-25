"""Structure dump: column/row classes by colour refinement, blocks, solution statistics."""
import sys, os, argparse, collections, time, gzip
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from fractions import Fraction as F
import mps, check_primal
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
t0 = time.time(); m = mps.read(a.model); n = len(m.cname); k = len(m.rname)
print('cols', n, 'rows', k, 'nnz', sum(map(len, m.col)), 'int', sum(m.isint), 'offset', m.offset, 'neg', m.negated, m.warnings, time.time() - t0)
rows = [[] for _ in range(k)]
for j, c in enumerate(m.col):
    for i, v in c: rows[i].append((j, v))
def bk(l, u): 
    f = lambda v: 'inf' if v is None else ('0' if v == 0 else '1' if v == 1 else 'v')
    return f(l) + ',' + f(u)
cc = [('I' if m.isint[j] else 'C', bk(m.lb[j], m.ub[j]), (m.cost[j] > 0) - (m.cost[j] < 0)) for j in range(n)]
def sense(i): return 'E' if m.lo[i] == m.hi[i] else 'R' if m.lo[i] is not None and m.hi[i] is not None else 'G' if m.lo[i] is not None else 'L'
rc = [(sense(i), (lambda b: (b > 0) - (b < 0))(m.lo[i] if m.lo[i] is not None else m.hi[i])) for i in range(k)]
sg = lambda v: '+1' if v == 1 else '-1' if v == -1 else '+' if v > 0 else '-'
def canon(xs):
    d = {}; 
    for x in sorted(set(xs), key=repr): d[x] = len(d)
    return [d[x] for x in xs], d
ci, cd = canon(cc); ri, rd = canon(rc)
print('initial col classes', {str(kk): sum(1 for x in ci if x == v) for kk, v in cd.items()})
print('initial row classes', {str(kk): sum(1 for x in ri if x == v) for kk, v in rd.items()})
for rnd in range(3):
    rn = [(ri[i], tuple(sorted({(ci[j], sg(v)) for j, v in rows[i]}))) for i in range(k)]
    ri2, rd2 = canon(rn)
    cn = [(ci[j], tuple(sorted({(ri2[i], sg(v)) for i, v in m.col[j]}))) for j in range(n)]
    ci2, cd2 = canon(cn)
    ri, ci = ri2, ci2
    print('round', rnd, 'row classes', len(rd2), 'col classes', len(cd2))
    if rnd == 0: ri0, ci0 = ri[:], ci[:]
def show(ri, ci, lim=80):
    R = collections.defaultdict(list); C = collections.defaultdict(list)
    for i, x in enumerate(ri): R[x].append(i)
    for j, x in enumerate(ci): C[x].append(j)
    print('=== ROW classes'); 
    for x, l in sorted(R.items(), key=lambda t: -len(t[1]))[:lim]:
        i = l[0]; nn = [len(rows[q]) for q in l]; rh = [m.lo[q] if m.lo[q] is not None else m.hi[q] for q in l]
        print('R%d n=%d %s nnz %d..%d avg %.1f rhs %g..%g first %s last %s cols %s' % (x, len(l), sense(i), min(nn), max(nn), sum(nn) / len(nn), min(rh), max(rh), m.rname[l[0]], m.rname[l[-1]], collections.Counter(('C%d' % ci[j]) + sg(v) for q in l for j, v in rows[q]).most_common(14)))
    print('=== COL classes')
    for x, l in sorted(C.items(), key=lambda t: -len(t[1]))[:lim]:
        j = l[0]; co = [float(m.cost[q]) for q in l]; ub = [float(m.ub[q]) if m.ub[q] is not None else 1e99 for q in l]; lb = [float(m.lb[q]) if m.lb[q] is not None else -1e99 for q in l]
        nn = [len(m.col[q]) for q in l]
        print('C%d n=%d %s lb %g..%g ub %g..%g cost %g..%g nnz %d..%d first %s last %s rows %s' % (x, len(l), 'I' if m.isint[j] else 'C', min(lb), max(lb), min(ub), max(ub), min(co), max(co), min(nn), max(nn), m.cname[l[0]], m.cname[l[-1]], collections.Counter(('R%d' % ri[i]) + sg(v) for q in l for i, v in m.col[q]).most_common(14)))
    return R, C
R, C = show(ri, ci)
def rs(i): 
    return '%s [%s] %s %s : ' % (m.rname[i], 'R%d' % ri[i], None if m.lo[i] is None else float(m.lo[i]), None if m.hi[i] is None else float(m.hi[i])) + ' '.join('%+.12g*%s(C%d)' % (float(v), m.cname[j], ci[j]) for j, v in rows[i][:30]) + (' ...%d' % len(rows[i]) if len(rows[i]) > 30 else '')
print('=== SAMPLE ROWS')
for x, l in sorted(R.items(), key=lambda t: -len(t[1]))[:45]:
    for i in (l[0], l[len(l) // 2]): print(rs(i))
print('=== SAMPLE COLS')
for x, l in sorted(C.items(), key=lambda t: -len(t[1]))[:45]:
    for j in (l[0], l[len(l) // 2]): print(m.cname[j], 'C%d' % ci[j], 'I' if m.isint[j] else 'C', m.lb[j], m.ub[j], 'cost', m.cost[j], ' '.join('%s(R%d):%.12g' % (m.rname[i], ri[i], float(v)) for i, v in m.col[j][:25]))
print('=== FIRST ROWS IN ORDER')
for i in range(0, 60): print(rs(i)[:300])
# solution
p = a.model.replace('.mps.gz', '.sol.gz')
if os.path.exists(p):
    x = check_primal.read_sol(m, p); print('=== SOLUTION by class')
    tot = float(sum(m.cost[j] * x[j] for j in range(n) if m.cost[j]) + m.offset)
    for y, l in sorted(C.items(), key=lambda t: -abs(sum(float(m.cost[q] * x[q]) for q in t[1]))):
        c = sum(float(m.cost[q] * x[q]) for q in l); nz = [q for q in l if x[q]]; print('C%d n=%d nz=%d cost %.4f sum %.4f max %g' % (y, len(l), len(nz), c, float(sum(x[q] for q in l)), float(max(x[q] for q in l))))
    print('tot', tot)
    act = [F(0)] * k
    for j in range(n):
        if x[j]:
            for i, v in m.col[j]: act[i] += v * x[j]
    V = collections.defaultdict(lambda: [0, 0.0])
    for i in range(k):
        d = max((m.lo[i] - act[i]) if m.lo[i] is not None else 0, (act[i] - m.hi[i]) if m.hi[i] is not None else 0)
        if d > 0: V[ri[i]][0] += 1; V[ri[i]][1] = max(V[ri[i]][1], float(d))
    print('violations by row class', dict(V)); print('fractional ints', sum(1 for j in range(n) if m.isint[j] and x[j].denominator != 1))
# components
par = list(range(n))
def find(q):
    while par[q] != q: par[q] = par[par[q]]; q = par[q]
    return q
for r in rows:
    for j, _ in r[1:]:
        p1, p2 = find(r[0][0]), find(j)
        if p1 != p2: par[p2] = p1
print('components', collections.Counter(collections.Counter(find(j) for j in range(n)).values()).most_common(20))
os.makedirs('out', exist_ok=True)
print('time', time.time() - t0)
