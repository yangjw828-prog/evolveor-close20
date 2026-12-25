"""Late-week windows on the aggregated strengthened model: which integrality carries the gap, then neighbourhood search."""
import argparse, random, agg, exactfix
from core import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--tl', type=float, default=120); a.add_argument('--wid', type=int, default=2); a.add_argument('--seed', type=int, default=1); a.add_argument('--diag', type=int, default=1); a = a.parse_args(); T0 = time.time(); random.seed(a.seed)
c = Core(a.model); m = c.m; c.root(); A = agg.build(c, all_ind=True); st = 'prev/best.sol'; XF = c.sol(st if os.path.exists(st) else None); best = check_primal.check(m, XF)[0]; X = np.array([float(v) for v in XF]); exactfix.write(c, XF, 'out/best.sol')
g = highs(A.m, relax=False); g.setOptionValue('output_flag', False); c.add(g, [agg.cut(A, q) for q in c.active]); g.setOptionValue('mip_rel_gap', 1e-9); g.setOptionValue('mip_abs_gap', 0.5)
own = {b: j for j, b in c.bin.items()}; ints = np.array([j for j in range(c.s.n) if m.isint[j]]); ni = np.array([A.new[j] for j in ints], dtype=np.int32)
tau = np.array([c.tau[own.get(j, j)] for j in ints]); kind = np.array([c.kindof[own.get(j, j)] for j in ints]); lb = np.array([float(m.lb[j]) for j in ints]); ub = np.array([float(m.ub[j]) for j in ints]); isy = np.array([j in own for j in ints])
C, I = highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger
def go(mask, tl, cont=None):
    global best, X
    cont = np.zeros(len(ints), bool) if cont is None else cont
    g.changeColsBounds(len(ni), ni, np.where(mask, X[ints], lb), np.where(mask, X[ints], ub)); g.changeColsIntegrality(len(ni), ni, np.array([C if q else I for q in cont]))
    if not cont.any(): sol = highspy.HighsSolution(); full = np.zeros(len(A.m.cname)); full[:len(A.old)] = X[A.old]; g.setSolution(len(ni), ni, X[ints])
    t = time.time(); g.setOptionValue('time_limit', g.getRunTime() + tl); g.run(); i = g.getInfo(); o, d = i.objective_function_value, i.mip_dual_bound
    if not cont.any() and o < float(best) - 0.01:
        x = np.zeros(c.s.n); x[A.old] = np.array(g.getSolution().col_value)[:len(A.old)]; r = c.exact(x, 1e-6)
        if r and r[0] < best: best, XF = r; X = np.array([float(v) for v in XF]); exactfix.write(c, XF, 'out/best.sol'); print('NEW U %.6f' % float(best), flush=True)
    return o, d, time.time() - t
def win(t, w): return (tau < t) | (tau >= t + w)
if a.diag:
    for t in (8, 25, 40):
        for nm, cont in (('P int, raw cont', np.isin(kind, ['S', 'B'])), ('raw int, P cont', kind == 'P'), ('all int', None)):
            u0 = float(best); o, d, s = go(win(t, 3), 150, cont); print('LATE tau%d-%d %-16s obj %.2f dual %.2f  U-obj %.2f  U-dual %.2f %.0fs' % (t, t + 2, nm, o, d, u0 - o, u0 - d, s), flush=True)
w = a.wid
while time.time() - T0 < a.minutes * 60 - 150:
    b0 = best; ts = list(range(0, 51)); random.shuffle(ts); hard = 0
    for t in ts:
        if time.time() - T0 > a.minutes * 60 - 150: break
        u0 = best; o, d, s = go(win(t, w), a.tl); hard += s > a.tl; print('win %d w%d gain %.2f left %.2f %.0fs U %.3f' % (t, w, float(u0 - best), float(best) - d, s, float(best)), flush=True)
    print('PASS w%d gain %.2f hard %d' % (w, float(b0 - best), hard), flush=True)
    if hard < 25 : w += 1
