"""Decode products, ways, lines, raw materials and distribution timing."""
import argparse
from common import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
m = mps.read(a.model); n = len(m.cname); k = len(m.rname); num = lambda s: int(s[2:])
rows = [[] for _ in range(k)]
for j, c in enumerate(m.col):
    for i, v in c: rows[i].append((j, v))
inc = check_primal.read_sol(m, a.model.replace('.mps.gz', '.sol.gz'))
lot = [j for j in range(n) if m.isint[j] and len(m.col[j]) >= 7]; print('lots', len(lot), 'id steps', collections.Counter(num(m.cname[b]) - num(m.cname[a]) for a, b in zip(lot, lot[1:])).most_common(5))
series = [lot[q:q + 52] for q in range(0, len(lot), 52)]; print('series', len(series))
prod = {}                                   # product balance row -> series
for s, S in enumerate(series):
    j = S[5]; bal = [(i, v) for i, v in m.col[j] if v > 0 and m.lo[i] == m.hi[i]]; cap = [(i, v) for i, v in m.col[j] if m.lo[i] != m.hi[i] and m.hi[i] is not None and m.hi[i] > 0]; mn = [(i, v) for i, v in m.col[j] if m.hi[i] is None and m.lo[i]]
    raw = [(i, v) for i, v in m.col[j] if v < 0 and m.lo[i] == m.hi[i]]
    same = all(m.ub[q] == m.ub[j] and m.cost[q] == m.cost[j] for q in S)
    print('S%d p=%s lot %s ub %s cost %s cap %s min %s raw %s same %s inc sum %s max %s nz %d' % (s, bal[0] and m.rname[bal[0][0]], float(bal[0][1]), m.ub[j], float(m.cost[j]), [(m.rname[i], float(v), float(m.hi[i])) for i, v in cap], [(m.rname[i], float(m.lo[i])) for i, v in mn], [((num(m.rname[i]) - 841021) // 52, -float(v)) for i, v in raw], same, sum(inc[q] for q in S), max(inc[q] for q in S), sum(inc[q] > 0 for q in S)))
# weekly picture of the first two products
for s in range(0, 12): print('inc S%d' % s, [int(inc[q]) for q in series[s]])
capr = [i for i in range(k) if m.lo[i] is None and m.hi[i] is not None and 0 < m.hi[i] < 40000 and len(rows[i]) < 100]
print('cap rows', len(capr), collections.Counter((float(m.hi[i]), len(rows[i]) - 1) for i in capr))
print('line groups', collections.Counter(tuple(sorted({(num(m.cname[j]) - 7033) // 208 for j, v in rows[i] if m.isint[j]})) for i in capr))
# raw materials
print('raw demand rows', len({(num(m.rname[i]) - 841021) // 52 for j in lot for i, v in m.col[j] if v < 0}))
for r in range(43):
    for t in (0, 1, 6):
        nm = 'ID%d' % (841021 + 52 * r + t)
        if nm in m.rid:
            i = m.rid[nm]; print('raw', r, t, nm, m.lo[i], ' '.join('%+g*%s%s' % (float(v), m.cname[j], '(c%g,u%s)' % (float(m.cost[j]), m.ub[j])) for j, v in rows[i] if not (m.isint[j] and len(m.col[j]) >= 7)), 'lots', len([1 for j, v in rows[i] if m.isint[j] and len(m.col[j]) >= 7]))
# open orders
for i in range(k):
    if m.lo[i] is not None and m.hi[i] is None and m.lo[i] < 5 and m.lo[i] > 0:
        js = rows[i]; o = js[0][0]; print('open', m.rname[i], float(m.lo[i]), [(m.cname[j], float(m.cost[j]), float(inc[j])) for j, v in js], [(m.rname[q], float(w)) for q, w in m.col[o]])
# material chains around the first open orders: supplier and stock nodes by id
for r in range(3):
    base = 838785 + 52 * r
    for i in range(838785 + 52 * r, 838785 + 52 * r + 8):
        nm = 'ID%d' % i; q = m.rid[nm]; print(nm, float(m.lo[q]), ' '.join('%+g*%s(c%g,u%s,x%g)' % (float(v), m.cname[j], float(m.cost[j]), m.ub[j], float(inc[j])) for j, v in rows[q][:14]))
for i in range(836549, 836549 + 8):
    nm = 'ID%d' % i; q = m.rid[nm]; print(nm, float(m.lo[q]), ' '.join('%+g*%s(c%g,u%s,x%g)' % (float(v), m.cname[j], float(m.cost[j]), m.ub[j], float(inc[j])) for j, v in rows[q][:14]))
# distribution timing: for product 1, center row t -> DC row -> demand
for i0 in (845857, 845858, 845860, 845880):
    i = m.rid['ID%d' % i0]; out = []
    for j, v in rows[i][:60]:
        for q, w in m.col[j]:
            if q != i: out.append((m.cname[j], num(m.rname[q])))
    print('center', i0, out[:70])
dem = [i for i in range(k) if m.lo[i] == m.hi[i] and m.lo[i] > 0 and m.lo[i] < 149]
print('demand rows', len(dem), 'by id', num(m.rname[dem[0]]), num(m.rname[dem[-1]]), 'total', float(sum(m.lo[i] for i in dem)))
for i in dem[:40]: print(m.rname[i], float(m.lo[i]), [(num([m.rname[q] for q, w in m.col[j] if q != i][0]) if len(m.col[j]) > 1 else 'unmet', float(m.cost[j]), float(inc[j])) for j, v in rows[i]])
