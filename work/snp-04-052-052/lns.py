"""Diagnostics by week window, then window neighbourhood search around the incumbent."""
import argparse, random
from core import *
import exactfix
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--seed', type=int, default=1); a.add_argument('--diag', type=int, default=1); a.add_argument('--start'); a.add_argument('--wid', type=int, default=3); a.add_argument('--lo', type=int, default=-1); a.add_argument('--tl', type=float, default=60); a = a.parse_args(); T0 = time.time()
random.seed(a.seed); c = Core(a.model); m = c.m; XF = c.sol(a.start); best = float(check_primal.check(m, XF)[0]); X = np.array([float(v) for v in XF])
h = c.root(); ints = np.array([j for j in range(c.s.n) if m.isint[j]]); own = {b: j for j, b in c.bin.items()}
tau = np.array([c.tau[own.get(j, j)] for j in ints]); kind = np.array([c.kindof[own.get(j, j)] for j in ints])
print('tau range', collections.Counter(zip(kind, tau)).most_common(3), tau.min(), tau.max()); lb = np.array([float(m.lb[j]) for j in ints]); ub = np.array([float(m.ub[j]) for j in ints])
def fix(h, mask):
    l = np.where(mask, X[ints], lb); u = np.where(mask, X[ints], ub); h.changeColsBounds(len(ints), ints.astype(np.int32), l, u)
hl = h
if a.diag:
    for name, f in [('fix tau<%d, LP rest' % T, (lambda T: tau < T)(T)) for T in (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 48, 52)] + [('fix tau>=%d, LP early' % T, (lambda T: tau >= T)(T)) for T in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 48)] + [('fix kind %s' % k, kind == k) for k in 'PSB'] + [('fix all but window %d-%d' % (T, T + 4), (tau < T) | (tau >= T + 5)) for T in range(0, 50, 5)]:
        fix(hl, f); hl.run(); st = hl.getModelStatus(); print('DIAG %-28s %s LP %.2f  below U %.2f' % (name, str(st)[-10:], hl.getInfo().objective_function_value, best - hl.getInfo().objective_function_value), flush=True)
hm = c.mip(); hm.setOptionValue('output_flag', False); hm.setOptionValue('mip_rel_gap', 1e-9); hm.setOptionValue('mip_abs_gap', 0.5)
def nb(mask, tl):
    global X, best
    fix(hm, mask); sol = highspy.HighsSolution(); sol.col_value = list(X); hm.setSolution(sol); hm.setOptionValue('time_limit', hm.getRunTime() + tl); hm.run(); i = hm.getInfo(); o = i.objective_function_value; g = i.mip_dual_bound
    if o < best - 1e-3 and hm.getModelStatus() in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit):
        x = np.array(hm.getSolution().col_value); r = c.exact(x)
        if r and float(r[0]) < best - 1e-6: best = float(r[0]); X = np.array([float(v) for v in r[1]]); exactfix.write(c, r[1], 'out/best.sol'); print('NEW %.6f' % best, flush=True)
    return o, g
wid = a.wid; stat = {}
passes = 0
while time.time() - T0 < a.minutes * 60:
    order = list(range(a.lo, 52 - wid + 1, max(1, wid - 1))); random.shuffle(order) if passes else None
    for t in order:
        if time.time() - T0 > a.minutes * 60: break
        b0 = best; t1 = time.time(); mask = (tau < t) | (tau >= t + wid); o, g = nb(mask, a.tl)
        print('win %d w%d: obj %.3f dual %.3f gain %.3f time %.0f' % (t, wid, o, g, b0 - best, time.time() - t1), flush=True)
    passes += 1; wid = min(wid + 2, 12)
