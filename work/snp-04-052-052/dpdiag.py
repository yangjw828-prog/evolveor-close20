"""How much do exact plant blocks add to the LP bound: at the root and with the early weeks fixed; then a few rounds of block cuts."""
import argparse
from blocks import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--tau', default='-9,4,6,10'); a.add_argument('--rounds', type=int, default=40); a.add_argument('--rtau', type=int, default=6); a.add_argument('--rcap', type=int, default=12000); a = a.parse_args(); T0 = time.time()
e = Engine(a.model); m = e.m; c = e.c; b = Blocks(e); X = c.sol(); U = check_primal.check(m, X)[0]; e.start(); own = {y: j for j, y in c.bin.items()}
def fixbox(t0): return {int(j): (X[j], X[j]) for j in e.ints if c.tau.get(own.get(j, j), 99) < t0} if t0 > -5 else {}
def show(tag, box, y, v, cap=30000, R=(40, 40, 14)):
    t = time.time(); r = b.bound(y, box, cap, R, True)
    if r is None or r == 'empty': print(tag, r); return None
    base, tot, res, d, tab = r; print('%s LP %.2f line blocks %.2f with plants %.2f gain %.2f | U-L %.2f | %.0fs' % (tag, float(v), float(base), float(tot), float(tot - base), float(U - tot), time.time() - t), [(round(q['dp'], 1), round(q['leave'], 1)) for q in res], flush=True); return r
for t0 in map(int, a.tau.split(',')):
    box = fixbox(t0); st, v, z, y = e.solve(box); r = show('tau<%d' % t0, box, y, v if v is not None else 0)
    if r is None: print(st); continue
    base, tot, res, d, tab = r
    for p in range(4):
        q = res[p]; print('  plant', p, 'week minima', [round(x / MU) if x < BIG else None for x in q['wm'][::4]], 'stock prices', [[round(float(x) / MU, 2) for x in q['s'][w]] for w in (2, 4, 6, 8, 12, 20, 30, 40, 49)])
        zz = [(w, L_['prods'], [int((tab[L_['ints']][2] <= k * MU).sum()) for k in (0, 1, 100, 1000)]) for w in (12, 30) for L_ in b.line[p, w]]; print('    near-optimal points (0,1,100,1000)', zz)
box = fixbox(a.rtau); g = e.g; best = None; n0 = e.nA + len(e.ext); lift0 = e.lift; e.lift = lambda yl, fac=1: lift0(yl[:n0], fac); cuts = []; ybest = None
for it in range(a.rounds):
    if time.time() - T0 > a.minutes * 60 - 60: break
    e.setbox(box); g.run(); lp = g.getInfo().objective_function_value; yl = np.array(g.getSolution().row_dual); y = e.lift(yl); pts = [y] if ybest is None else [y, (0.3 * y + 0.7 * ybest).astype(np.int64)]
    for k, yy in enumerate(pts):
        r = b.bound(yy, box, a.rcap, (30, 30, 12))
        if r is None or r == 'empty': print('it', it, k, r); continue
        base, tot, res, d, tab = r
        if best is None or tot > best: best = tot; ybest = yy
        new = []
        for p in range(4):
            co, rhs = b.cut(p, d, tab, res[p]); ix = sorted(co); sc = 1e-3; new.append(({e.A.new[j]: co[j] * F(1, 1000) for j in ix if co[j]}, rhs / 1000 - F(1, 10 ** 6), 'B'))
        c.add(g, new); cuts += new
        if it % 5 == 0 or it < 4: print('it %d.%d LP %.2f base %.2f with plants %.2f best %.2f U-best %.2f %.0fs' % (it, k, lp, float(base), float(tot), float(best), float(U - best), time.time() - T0), [round(q['gain']) for q in res], flush=True)
print('final', float(best), float(U - best)); json.dump({'x': 1}, open('out/diag.json', 'w'))
