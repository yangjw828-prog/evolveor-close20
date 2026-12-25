"""Structure report: families, blocks, objective, incumbent decomposition. Prints to the log only."""
import sys, os, re, glob, collections, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
from fractions import Fraction as F
C = collections.Counter
m = mps.read(sys.argv[1])
def fam(n): return re.sub(r'\d+', '#', n)
def short(n):
    f = fam(n); return f if len(f) < 40 else f[:40]
print('name', m.name, 'rows', len(m.rname), 'cols', len(m.cname), 'offset', m.offset, 'neg', m.negated, 'int', sum(m.isint))
print('first cols', m.cname[:30]); print('last cols', m.cname[-10:]); print('first rows', m.rname[:30]); print('last rows', m.rname[-10:])
rows = [[] for _ in m.rname]
for j, c in enumerate(m.col):
    for i, a in c: rows[i].append((j, a))
cf = [re.split(r'[\d_#\[\(,]', n)[0] for n in m.cname]; rf = [re.split(r'[\d_#\[\(,]', n)[0] for n in m.rname]
fc = [short(n) for n in m.cname]; fr = [short(n) for n in m.rname]
print('col prefixes', C(cf).most_common(40)); print('row prefixes', C(rf).most_common(40))
print('col fams', len(set(fc)), C(fc).most_common(60)); print('row fams', len(set(fr)), C(fr).most_common(60))
fl = lambda v: None if v is None else (int(v) if v.denominator == 1 else float(v))
use = cf if len(set(fc)) > 80 else fc; user = rf if len(set(fr)) > 80 else fr
for f, k in C(use).most_common(40):
    J = [j for j in range(len(use)) if use[j] == f]
    print('COL', f, k, 'int', sum(m.isint[j] for j in J), 'lb', C(fl(m.lb[j]) for j in J).most_common(5), 'ub', C(fl(m.ub[j]) for j in J).most_common(8),
          'cost', C(fl(m.cost[j]) for j in J).most_common(15), 'deg', C(len(m.col[j]) for j in J).most_common(5), 'ex', [m.cname[j] for j in J[:2] + J[len(J)//2:len(J)//2+1] + J[-1:]])
for f, k in C(user).most_common(60):
    I = [i for i in range(len(user)) if user[i] == f]
    ty = C(('E' if m.lo[i] == m.hi[i] else ('G' if m.hi[i] is None else ('L' if m.lo[i] is None else 'R'))) for i in I)
    print('ROW', f, k, dict(ty), 'rhs', C(fl(m.lo[i] if m.lo[i] is not None else m.hi[i]) for i in I).most_common(10), 'len', C(len(rows[i]) for i in I).most_common(6), 'coef', C(((use[j]), fl(a)) for i in I for j, a in rows[i]).most_common(14))
    for i in (I[0], I[len(I) // 2]):
        print('    ', m.rname[i], fl(m.lo[i]), '<=', ' '.join('%s*%s' % (fl(a), m.cname[j]) for j, a in rows[i][:14]), '...' if len(rows[i]) > 14 else '', '<=', fl(m.hi[i]))
for p in sorted(glob.glob(sys.argv[1].replace('.mps.gz', '*.sol.gz'))):
    try: x = check_primal.read_sol(m, p)
    except Exception as e: print(p, repr(e)); continue
    o, bad = check_primal.check(m, x); print('SOL', p, 'obj', o, float(o), 'bad', len(bad), [(k, n, float(d)) for k, n, d in bad[:5]])
    con = collections.defaultdict(F); cn = C(); fracs = C()
    for j, v in enumerate(x):
        if v: con[use[j]] += v * m.cost[j]; cn[use[j]] += 1
        if v.denominator != 1: fracs[use[j]] += 1
    for f in cn: print('   ', f, 'nz', cn[f], 'cost', float(con[f]), 'values', C(fl(x[j]) for j in range(len(x)) if use[j] == f and x[j]).most_common(8), 'nonint', fracs[f])
