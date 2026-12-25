"""Chains, one sample row each, and root LP vs incumbent by family and week."""
import sys, os, collections, argparse, time
from snp import *
import check_primal, numpy as np
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
s = S(a.model); m = s.m
print('chains', len(s.chains), collections.Counter((k, len(c)) for k, c in zip(s.kind, s.chains)).most_common(40))
for k, c in enumerate(s.chains):
    if s.kind[k] != 'CUST': print('CH', k, s.kind[k], len(c), s.show(c[min(12, len(c)-1)], 26))
print('non-chain rows with ints, distinct shapes')
seen = collections.Counter()
for i in range(s.M):
    if i in s.chain or not any(m.isint[j] for j, _ in s.rows[i]): continue
    if len(s.rows[i]) == 2 and any(m.ub[j] == 1 for j, _ in s.rows[i]): continue
    key = (tuple(v for _, v in s.rows[i]), m.lo[i], m.hi[i]); seen[key] += 1
    if seen[key] == 1: print('NC', s.show(i))
for key, k in seen.items(): print('NCcount', k, [float(v) for v in key[0][:4]], key[1], key[2])
U, bad = check_primal.check(m, X := check_primal.read_sol(m, 'data/snp-04-052-052.sol.gz')); X = np.array([float(v) for v in X])
h = highs(m); h.setOptionValue('solver', 'simplex'); t0 = time.time(); h.run(); print('LP', h.getInfo().objective_function_value, time.time() - t0)
Z = np.array(h.getSolution().col_value); c = np.array([float(v) for v in m.cost])
# family of a column = (cost, int?, kinds of chains it touches, #rows)
fam = collections.defaultdict(list)
for j in range(s.n):
    kinds = tuple(sorted({s.kind[s.chain[i]] if i in s.chain else ('S' if len(s.rows[i]) == 2 else 'D') + ('=' if m.lo[i] == m.hi[i] else '<' if m.lo[i] is None else '>') for i, _ in m.col[j]}))
    fam[(m.isint[j], kinds, 'c%g' % float(m.cost[j]) if (c[j] in (100, 200, 300, 10000, 1000, .1, .2, 1.1, 1, .5, 0, 9998.5)) else 'cX')].append(j)
print('FAMILY: count, incumbent sum/cost, LP sum/cost')
for k, js in sorted(fam.items(), key=lambda kv: -abs(np.dot(c[kv[1]], X[kv[1]]) - np.dot(c[kv[1]], Z[kv[1]]))):
    js = np.array(js); print('%-60s n=%6d  X %.6g / %.9g   LP %.6g / %.9g  diff %.6g' % (k, len(js), X[js].sum(), c[js] @ X[js], Z[js].sum(), c[js] @ Z[js], c[js] @ (X[js] - Z[js])))
def week(j):
    ts = [s.t[i] for i, _ in m.col[j] if i in s.chain]; return min(ts) if ts else -1
print('production series: lot, cost, ub, X by week | LP by week')
for k, ch in enumerate(s.chains):
    if s.kind[k] not in ('FG',): continue
    ser = collections.defaultdict(list)
    for t, i in enumerate(ch):
        for r, (j, v) in enumerate([e for e in s.rows[i] if m.isint[e[0]]]): ser[r].append((t, j, v))
    for r, L in ser.items():
        j = L[0][1]; print('PROD', k, r, m.cname[j], 'lot', float(L[0][2]), 'c', c[j], 'ub', m.ub[j], 'minlot'); print('   X ', ' '.join('%d' % X[j] for _, j, _ in L)); print('   LP', ' '.join('%.3g' % Z[j] for _, j, _ in L))
for k, ch in enumerate(s.chains):
    if s.kind[k] not in ('SUP', 'WH'): continue
    for sg in (1, -1):
        L = [(j, v) for i in ch for j, v in s.rows[i] if m.isint[j] and v * sg > 0]
        if L: print('RAW', s.kind[k], k, sg, float(L[0][1]), 'c', c[L[0][0]], 'ub', m.ub[L[0][0]]); print('   X ', ' '.join('%d' % X[j] for j, _ in L)); print('   LP', ' '.join('%.3g' % Z[j] for j, _ in L))
