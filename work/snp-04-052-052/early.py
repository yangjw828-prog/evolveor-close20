"""Detail of the first weeks: component balances, line loads and product service in the incumbent and in the strengthened LP."""
import argparse
from core import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--upto', type=int, default=9); a = a.parse_args()
c = Core(a.model); m = c.m; s = c.s; X = np.array([float(v) for v in c.sol()]); h = c.root(); z = np.array(h.getSolution().col_value); y = np.array(h.getSolution().row_dual); rc = np.array(h.getSolution().col_dual)
T = a.upto
# component chains: warehouse chain -> plant chains through the 0.2 flow columns (any chain kind)
wh = {}
for j in range(s.n):
    if m.isint[j]: continue
    ch = [(s.chain[i], s.t[i], v) for i, v in m.col[j] if i in s.chain]
    if len(ch) == 2 and any(s.kind[k] == 'BOM' for k, _, _ in ch):
        (kb, tb, _), (kw, tw, _) = sorted(ch, key=lambda e: s.kind[e[0]] != 'BOM')
        if kw != kb: wh.setdefault(kw, {}).setdefault(kb, []).append((tw, tb, j))
for kw, d in wh.items():
    ch = s.chains[kw]; print('\nWAREHOUSE chain', kw, s.kind[kw], 'feeds', {k: v[0][1] - v[0][0] for k, v in d.items()})
    for t in range(T):
        i = ch[t]; print('  w%d %s rhs %s |' % (t, m.rname[i], float(m.lo[i])), ' '.join('%s%s:%+g*(%.6g|%.6g ub %s c %g rc %.3g)' % (m.cname[j], 'I' if m.isint[j] else '', float(v), X[j], z[j], m.ub[j] and float(m.ub[j]), float(m.cost[j]), rc[j]) for j, v in s.rows[i]), 'dual %.4g' % y[i])
print()
for k, ch in enumerate(s.chains):
    if s.kind[k] == 'BOM':
        print('BOM', k, 'coef', sorted({(float(-v)) for j, v in s.rows[ch[10]] if m.isint[j]}, reverse=True))
        for t in range(T + 2):
            i = ch[t]; print('   w%d need X %.6g LP %.6g others' % (t, -sum(float(v) * X[j] for j, v in s.rows[i] if m.isint[j]), -sum(float(v) * z[j] for j, v in s.rows[i] if m.isint[j])), ' '.join('%s:%+g*(%.6g|%.6g c %g ub %s)' % (m.cname[j], float(v), X[j], z[j], float(m.cost[j]), m.ub[j] and float(m.ub[j])) for j, v in s.rows[i] if not m.isint[j]), 'dual %.4g' % y[i])
print()
for ints in c.lines:
    ts = c.tau[ints[0]]
    if -2 <= ts < T - 2: print('LINE tau%d' % ts, ' '.join('%s X%g LP%.4g ub%d rc%.3g' % (m.cname[j], X[j], z[j], m.ub[j], rc[j]) for j in ints), '|', ' '.join('%s %g|%.5g' % (m.cname[j], X[j], z[j]) for j in {j for i in c.lines[ints].values() for j, _ in s.rows[i]} - set(ints)))
for i in c.big[:20]: print('BIG', m.rname[i], [float(v) for v in (m.lo[i] or 0, m.hi[i] or 0)], 'X %.6g LP %.6g' % (sum(float(v) * X[j] for j, v in s.rows[i] if m.isint[j]), sum(float(v) * z[j] for j, v in s.rows[i] if m.isint[j])), [(m.cname[j], X[j], z[j], float(m.cost[j]), m.ub[j] and float(m.ub[j])) for j, v in s.rows[i] if not m.isint[j]], 'dual %.4g' % y[i])
print()
for k, ch in enumerate(s.chains):
    if s.kind[k] in ('FG', 'DC'):
        print(s.kind[k], k)
        for t in range(T + 3):
            i = ch[t]; big = len(s.rows[i]) > 12
            other = [(j, v) for j, v in s.rows[i] if not big or v > 0 or len(m.col[j]) != 2 or abs(float(m.cost[j]) - 1.1) > 1e-9]
            print('   w%d' % t, ' '.join('%s%+g*(%.5g|%.5g c%g)' % (m.cname[j], float(v), X[j], z[j], float(m.cost[j])) for j, v in other), 'cust out X %.5g LP %.5g' % (sum(X[j] for j, v in s.rows[i] if (j, v) not in other), sum(z[j] for j, v in s.rows[i] if (j, v) not in other)), 'dual %.5g' % y[i])
sl = [i for i in range(s.M) if len(s.rows[i]) == 3 and m.lo[i] == 150]
print('SAFETY', [(m.rname[i], [(m.cname[j], round(X[j], 3), round(z[j], 3)) for j, v in s.rows[i]]) for i in sl[:12]])
# demand value: per product shortage and delay amounts by class
