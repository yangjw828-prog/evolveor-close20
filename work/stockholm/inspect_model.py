"""Print the structure of the model and dump a compact copy to out/ (rows, columns, sides)."""
import sys, os, json, gzip, re, collections, glob
sys.path.insert(0, 'tools')
import mps, check_primal
from fractions import Fraction as F
m = mps.read(sys.argv[1]); n = len(m.cname); r = len(m.rname)
print('rows', r, 'cols', n, 'nnz', sum(map(len, m.col)), 'offset', m.offset, 'neg', m.negated, m.warnings)
rows = [[] for _ in range(r)]
for j, c in enumerate(m.col):
    for i, a in c: rows[i].append((j, a))
fam = lambda s: re.split(r'[@\d_(\[]', s)[0]
kind = lambda j: ('I' if m.isint[j] else 'C') + '[%s,%s]' % (m.lb[j], m.ub[j])
C = collections.Counter
print('col kinds', C((kind(j), str(m.cost[j])) for j in range(n)).most_common(20))
print('col degree by kind', C((kind(j), len(m.col[j])) for j in range(n)).most_common(60))
sig = lambda i: ('E' if m.lo[i] == m.hi[i] else 'G' if m.hi[i] is None else 'L' if m.lo[i] is None else 'R',
                 tuple(sorted(C((kind(j), '+' if a > 0 else '-', str(abs(a)) if abs(a) in (1,) else '*') for j, a in rows[i]).items())))
S = C(sig(i) for i in range(r)); print('row signatures', len(S))
for k, v in S.most_common(40): print(v, k)
seen = C()
for i in range(r):
    k = sig(i)
    if seen[k] < 3:
        seen[k] += 1
        print('ROW', i, m.rname[i], str(m.lo[i]), str(m.hi[i]), [(m.cname[j], kind(j), str(a)) for j, a in rows[i][:12]])
print('first cols', [(m.cname[j], kind(j)) for j in list(range(0, n, max(1, n // 60)))])
print('rhs values', C(str(m.lo[i] if m.lo[i] is not None else m.hi[i]) for i in range(r)).most_common(40))
print('coefs', C(str(a) for c in m.col for _, a in c).most_common(40))
for p in sorted(glob.glob('data/*.sol.gz')):
    x = check_primal.read_sol(m, p); o, b = check_primal.check(m, x)
    print(p, 'obj', o, 'viol', len(b), 'worst', [(k, q, float(d)) for k, q, d in sorted(b, key=lambda t: -t[2])[:3]])
json.dump({'cname': m.cname, 'rname': m.rname, 'lb': [None if v is None else str(v) for v in m.lb], 'ub': [None if v is None else str(v) for v in m.ub],
  'int': [int(v) for v in m.isint], 'cost': [str(v) for v in m.cost], 'lo': [None if v is None else str(v) for v in m.lo], 'hi': [None if v is None else str(v) for v in m.hi],
  'rows': [[[j, str(a)] for j, a in R] for R in rows], 'sha': m.sha256, 'offset': str(m.offset)}, gzip.open('out/model.json.gz', 'wt'))
for p in glob.glob('data/*.sol.gz'): os.system('cp %s out/' % p)
