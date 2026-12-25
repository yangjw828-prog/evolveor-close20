"""Print the full structure of the original model and compare the published solutions."""
import argparse, collections, glob, json, os, re, shutil, sys
from fractions import Fraction as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal, check_bound
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
m = mps.read(a.model); od = os.path.dirname(a.out)
shutil.copy(a.model, od)
for p in glob.glob('data/*.sol.gz'): shutil.copy(p, od)
fam = lambda s: re.sub(r'\d+', '#', s)
fl = lambda v: 'inf' if v is None else '%g' % float(v)
print('rows', len(m.rname), 'cols', len(m.cname), 'nnz', sum(map(len, m.col)), 'offset', m.offset, 'neg', m.negated, m.warnings)
print('ints', sum(m.isint), 'bin', sum(1 for j in range(len(m.cname)) if m.isint[j] and m.lb[j] == 0 and m.ub[j] == 1))
rows = check_bound.Checker(m).rows
print('== column families')
g = collections.defaultdict(list)
for j, n in enumerate(m.cname): g[fam(n), m.isint[j]].append(j)
for k, js in g.items():
    bd = collections.Counter((fl(m.lb[j]), fl(m.ub[j])) for j in js); cs = collections.Counter(fl(m.cost[j]) for j in js); ln = collections.Counter(len(m.col[j]) for j in js)
    print(k, len(js), 'first', m.cname[js[0]], 'last', m.cname[js[-1]], 'bounds', bd.most_common(6), 'cost', cs.most_common(6), 'len', ln.most_common(6))
print('== row families')
sig = collections.defaultdict(list)
for i, n in enumerate(m.rname):
    r = rows[i]; t = 'E' if m.lo[i] == m.hi[i] else 'R' if m.lo[i] is not None and m.hi[i] is not None else 'G' if m.lo[i] is not None else 'L'
    s = tuple(sorted(collections.Counter((fam(m.cname[j]), 'i' if m.isint[j] else 'c', '+' if v > 0 else '-') for j, v in r.items()).items()))
    sig[fam(n), t, s if len(s) < 8 else len(r)].append(i)
def show(i):
    r = rows[i]; its = sorted(r.items())
    print('   ', m.rname[i], fl(m.lo[i]), '<=', ' '.join('%+.12g*%s%s' % (float(v), m.cname[j], '' if m.isint[j] else '~') for j, v in its[:24]), '...(%d)' % len(its) if len(its) > 24 else '', '<=', fl(m.hi[i]))
print('signatures', len(sig))
for k, is_ in sorted(sig.items(), key=lambda t: t[1][0])[:150]:
    rh = collections.Counter((fl(m.lo[i]), fl(m.hi[i])) for i in is_)
    print(k, len(is_), 'rhs', rh.most_common(4)); show(is_[0]); show(is_[-1]) if len(is_) > 1 else None
print('== components (rows+cols)')
par = list(range(len(m.cname)))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for r in rows:
    js = list(r)
    for j in js[1:]: par[find(j)] = find(js[0])
print(collections.Counter(collections.Counter(find(j) for j in range(len(par))).values()).most_common(20))
print('== solutions')
sols = {}
for p in sorted(glob.glob('data/*.sol.gz')):
    x = check_primal.read_sol(m, p); obj, bad = check_primal.check(m, x); sols[p] = x; bad.sort(key=lambda b: -b[2])
    print(p, float(obj), 'violations', len(bad), [(k, n, float(d)) for k, n, d in bad[:6]], 'nonzeros', sum(1 for v in x if v))
ps = list(sols)
for p, q in zip(ps, ps[1:]):
    d = [j for j in range(len(m.cname)) if sols[p][j] != sols[q][j]]; di = [j for j in d if m.isint[j]]
    print(p, q, 'differ', len(d), 'int', len(di), [(m.cname[j], float(sols[p][j]), float(sols[q][j])) for j in di[:60]])
x = sols[ps[-1]] if ps else None
if x:
    print('== last solution, integer nonzeros')
    print(' '.join('%s=%g' % (m.cname[j], float(v)) for j, v in enumerate(x) if v and m.isint[j]))
    print('== priced')
    top = sorted(((float(m.cost[j] * v), m.cname[j], float(v), float(m.cost[j])) for j, v in enumerate(x) if v and m.cost[j]), key=lambda t: -abs(t[0]))
    print(len(top), top[:80])
