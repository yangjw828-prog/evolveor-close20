"""Exact accounting of U - (priced bound): which columns and rows carry the difference between the best solution and the LP dual bound."""
import argparse
from blocks import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--tau', default='-9,4,10'); a = a.parse_args(); T0 = time.time()
e = Engine(a.model); m = e.m; c = e.c; s = c.s; b = Blocks(e, False); X = c.sol(); U = check_primal.check(m, X)[0]; e.start(); own = {y: j for j, y in c.bin.items()}
def fixbox(t0): return {int(j): (X[j], X[j]) for j in e.ints if c.tau.get(own.get(j, j), 99) < t0} if t0 > -5 else {}
act = [F(0)] * (e.M + len(e.ext))
for j in range(s.n):
    if X[j]:
        for i, v in m.col[j]: act[i] += v * X[j]
for q, (d, *_) in enumerate(e.ext): act[e.M + q] = sum(v * X[j] for j, v in d.items())
prod = {k: q for q, k in enumerate(b.fg)}; DC = [k for k in range(len(s.chains)) if s.kind[k] == 'DC']
wk = lambda t: 'w<8' if t is not None and t < 8 else 'w8-20' if t is not None and t < 20 else 'w20+' if t is not None else '-'
stock = {}
for p in b.raw:
    for r in b.raw[p]:
        for w, x in enumerate(r['weeks']):
            for j in x['st']: stock[j] = ('stock lot %d' % r['lot'], w)
for r in b.shared:
    for w, x in enumerate(r['weeks']):
        for j in x['st']: stock[j] = ('stock shared lot %d' % r['lot'], w)
for t0 in map(int, a.tau.split(',')):
    box = fixbox(t0); st, v, z, y = e.solve(box); val, d = b.prices(y, box); tab = b.tables(d, box, 10 ** 15); base = val + F(sum(t[0] for t in tab.values()), MU); D = collections.Counter(); N = collections.Counter(); y = y.copy(); y[b.zero] = 0; y[b.hullrows] = 0
    for key, ls in b.line.items():
        for q in ls:
            mn, pts, cs = tab[q['ints']]; ok = np.ones(len(cs), bool)
            for x, j in zip(pts, q['ints']): ok &= x == int(X[j])
            i = np.flatnonzero(ok); k = ('line %s shift %d' % (q['prods'], [l for l in ls if l['prods'] == q['prods']].index(q)), wk(key[1])); D[k] += int(cs[i[0]]) / MU if len(i) else 1e12; N[k] += int(cs[i[0]]) > 1000 if len(i) else 0
    for j in range(s.n):
        if j in b.blockcols or not d[j]: continue
        dj = d[j] / (Q * e.DA); l, u = box.get(j, (m.lb[j], m.ub[j])); g = dj * float(X[j] - l) if dj > 0 else -dj * float((u if u is not None else e.c.s.m.ub[j] or X[j]) - X[j])
        if abs(g) < 1e-9: continue
        if j in stock: k, w = stock[j]
        else:
            ch = sorted({(s.kind[s.chain[i]], s.t[i]) for i, _ in m.col[j] if i in s.chain}); k = 'col %s c%s %s' % ('/'.join(q[0] for q in ch) or '+'.join(sorted({str(len(s.rows[i])) for i, _ in m.col[j]}))[:12], float(m.cost[j]) if float(m.cost[j]) in (0, .1, .5, 1, 1.1, 100, 200, 300, 1000, 10000) else 'X', 'int' if m.isint[j] else ''); w = ch[0][1] if ch else None
        D[k, wk(w)] += g; N[k, wk(w)] += 1
    for i in np.flatnonzero(y):
        side = e.lo[i] if y[i] > 0 else e.hi[i]; g = y[i] / Q * float(act[i] - side)
        if abs(g) > 1e-9: k = 'row %s' % ('ext ' + e.ext[i - e.M][3][:3] if i >= e.M else ('n%d' % min(len(s.rows[i]), 9))), wk(s.t.get(i)); D[k] += g; N[k] += 1
    print('\ntau<%d base %.2f U-base %.2f accounted %.2f' % (t0, float(base), float(U - base), sum(D.values())))
    for k in sorted(D, key=lambda k: -D[k])[:34]: print('   %-34s %-6s %12.2f  n=%d' % (k[0], k[1], D[k], N[k]))
json.dump({'x': 1}, open('out/diag.json', 'w'))
