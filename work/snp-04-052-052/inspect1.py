"""Print the structure of the model: row/column signatures, chains, incumbent vs root LP."""
import sys, os, collections, argparse, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
from fractions import Fraction as F
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
m = mps.read(a.model); n = len(m.cname); M = len(m.rname)
print('cols', n, 'rows', M, 'int', sum(m.isint), 'nnz', sum(map(len, m.col)), 'offset', m.offset, 'neg', m.negated, m.warnings)
rows = [[] for _ in range(M)]
for j, c in enumerate(m.col):
    for i, v in c: rows[i].append((j, v))
print('first cols', m.cname[:8], 'last', m.cname[-5:]); print('first rows', m.rname[:8], 'last', m.rname[-5:])
fam = lambda s: re.sub(r'\d+', '#', s)
print('col name families', collections.Counter(map(fam, m.cname)).most_common(20)); print('row name families', collections.Counter(map(fam, m.rname)).most_common(20))
def ctype(j):
    k = 'B' if m.isint[j] and m.lb[j] == 0 and m.ub[j] == 1 else 'I' if m.isint[j] else 'C'
    b = '%s:%s' % ('-inf' if m.lb[j] is None else '0' if m.lb[j] == 0 else 'l', 'inf' if m.ub[j] is None else 'u' if m.ub[j] != 1 else '1')
    c = m.cost[j]; return k + '[' + b + ']' + ('+' if c > 0 else '-' if c < 0 else '0')
ct = [ctype(j) for j in range(n)]
print('col types', collections.Counter(ct).most_common())
def rtype(i):
    s = 'E' if m.lo[i] == m.hi[i] else 'G' if m.hi[i] is None else 'L' if m.lo[i] is None else 'R'
    r = m.lo[i] if m.lo[i] is not None else m.hi[i]
    s += '0' if r == 0 else '+' if r > 0 else '-'
    cc = collections.Counter((ct[j][0] + ('+' if v > 0 else '-') + ('1' if abs(v) == 1 else '')) for j, v in rows[i])
    return s + ' ' + ' '.join('%s*%s' % (k, v if v < 4 else 'n') for k, v in sorted(cc.items()))
rt = [rtype(i) for i in range(M)]
cnt = collections.Counter(rt); print('row signatures', len(cnt))
ex = {}
for i, t in enumerate(rt): ex.setdefault(t, []).append(i)
def show(i, k=14):
    return '%s: %s in [%s,%s]' % (m.rname[i], ' '.join('%+g*%s(%s,c=%g)' % (float(v), m.cname[j], ct[j], float(m.cost[j])) for j, v in rows[i][:k]) + (' ...%d' % len(rows[i]) if len(rows[i]) > k else ''), m.lo[i] and float(m.lo[i]), m.hi[i] and float(m.hi[i]))
for t, k in cnt.most_common(40):
    print('ROWSIG %6d  %s' % (k, t))
    for i in (ex[t][0], ex[t][len(ex[t]) // 2]): print('     ', show(i))
# column signature: type + multiset of row signatures (index)
rid = {t: k for k, (t, _) in enumerate(cnt.most_common())}
cs = collections.Counter(); cex = {}
for j in range(n):
    k = (ct[j], tuple(sorted(collections.Counter(rid[rt[i]] if rid[rt[i]] < 40 else 99 for i, _ in m.col[j]).items())))
    cs[k] += 1; cex.setdefault(k, []).append(j)
print('col signatures', len(cs))
for k, v in cs.most_common(45):
    j = cex[k][len(cex[k]) // 2]
    print('COLSIG %6d %s ex %s lb %s ub %s cost %s col %s' % (v, k, m.cname[j], m.lb[j], m.ub[j] and float(m.ub[j]), float(m.cost[j]), [(m.rname[i], float(v)) for i, v in m.col[j][:8]]))
U, bad = check_primal.check(m, X := check_primal.read_sol(m, 'data/%s.sol.gz' % 'snp-04-052-052'))
print('U', float(U), len(bad))
byt = collections.defaultdict(lambda: [0, 0, 0.0])
for j in range(n):
    b = byt[ct[j]]; b[0] += 1; b[1] += X[j] != 0; b[2] += float(X[j] * m.cost[j])
for k, v in sorted(byt.items()): print('SOL', k, v)
# connected components, and int bounds
par = list(range(n + M))
def fd(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for j, c in enumerate(m.col):
    for i, _ in c: par[fd(j)] = fd(n + i)
print('components', collections.Counter(collections.Counter(fd(j) for j in range(n)).values()).most_common(8))
print('int bound values', collections.Counter((str(m.lb[j]), str(m.ub[j])) for j in range(n) if m.isint[j]).most_common(15))
print('X int values', collections.Counter(int(X[j]) for j in range(n) if m.isint[j]).most_common(20))
