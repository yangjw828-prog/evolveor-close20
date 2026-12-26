"""Cutting plane loop: LP duals -> residue programmes of the four plants (whole horizon and pieces of it) -> valid rows -> LP. Output out/dcuts.pkl."""
import argparse, pickle, rdp
from gdp import *
def parse(s): return [tuple(map(int, w.split('-'))) for w in s.split(',')]
def loop(e, b, g, minutes, wins, X=None, smooth=0.6, start=(), save=None, log=5, tol=0.3, plants=range(4)):
    """g: started LP of the engine e (its rows first). Adds cuts in place; returns the active cuts and the LP value"""
    R = {w: Residue(b, *w) for w in wins}; nR = e.nA + len(e.ext); D = []; T1 = time.time(); sc = 1.0 / (SCL * 1000); g.run(); o0 = o = g.getInfo().objective_function_value; it = 0; yc = None; sm = smooth; n = 0; hist = []; rowof = []
    def add(q):
        d2, lo2, _ = agg.cut(e.A, q); idx = sorted(d2); g.addRow(float(lo2) * sc, INF, len(idx), np.array(idx, dtype=np.int32), np.array([float(d2[j]) * sc for j in idx])); D.append(q); rowof.append(0)
    for q in start: add(q)
    if start: g.run(); print('start with %d cuts: LP +%.2f' % (len(start), g.getInfo().objective_function_value - o0), flush=True)
    XV = X
    while time.time() - T1 < minutes * 60:
        it += 1; sol = g.getSolution(); yl = np.array(sol.row_dual); cv = np.array(sol.col_value); z = np.zeros(e.n); z[e.A.old] = cv[:len(e.A.old)]; y = e.clean(e.lift(yl[:nR]), {}); yc = y if yc is None or sm == 0 else np.rint((sm * yc + (1 - sm) * y) / 4).astype(np.int64) * 4; r0 = R[wins[0]]; d = r0.reduced(yc); viol = {}; new = []
        def one(a):
            p, w = a; r = R[w]; cap = 1500
            while True:
                v, mn, pr = r.run(p, d, cap)
                if float(v) < 0.8 * cap: break
                cap *= 2
            return p, w, v, r.cut(p, d, v, mn, pr, 'D%d,%d' % (p, 1000 * it + 10 * wins.index(w) + p))
        t2 = time.time(); res = [one((p, w)) for p in plants for w in wins]; tdp = time.time() - t2; gs = []
        for p, w, v, q in res:
            lhs = sum(float(c) * z[j] for j, c in q[0].items()); vi = (float(q[1]) - lhs) / SCL; viol[p, w] = vi; gs.append(round(float(v)))
            if XV is not None:
                s = sum(c * XV[j] for j, c in q[0].items() if XV[j]) - q[1]
                if s < 0: raise RuntimeError('cut %s violated by the known solution by %g' % (q[2], float(-s) / SCL))
            if vi > tol: add(q); n += 1
        mv = max(viol.values())
        if mv <= tol:
            if sm == 0: print('converged at iteration', it); break
            sm = 0; continue
        sm = smooth; t3 = time.time(); g.run(); o = g.getInfo().objective_function_value; hist.append(o); tl = time.time() - t3
        yd = np.array(g.getSolution().row_dual)[nR:]
        for k in range(len(D)): rowof[k] = 0 if yd[k] > 1e-10 else rowof[k] + 1
        if it <= 3 or it % log == 0: print('it %d LP +%.2f programmes %s max violation %.1f new %d rows %d active %d  dp %.1fs lp %.1fs total %.0fs' % (it, o - o0, gs[:4 * len(wins):len(wins)], mv, sum(v > tol for v in viol.values()), len(D), int((yd > 1e-10).sum()), tdp, tl, time.time() - T1), flush=True)
        if len(D) > 600:
            dead = [k for k in range(len(D)) if rowof[k] > 25]
            if len(dead) > 100:
                bs = g.getBasis(); g.deleteRows(len(dead), np.array([nR + k for k in dead], dtype=np.int32)); s_ = set(dead); D[:] = [q for k, q in enumerate(D) if k not in s_]; rowof[:] = [q for k, q in enumerate(rowof) if k not in s_]; g.run()
        if save and it % 20 == 0: yd = np.array(g.getSolution().row_dual)[nR:]; save([q for q, v in zip(D, yd) if v > 1e-10])
        if len(hist) > 60 and hist[-1] - hist[-50] < 2: print('stalled at iteration', it); break
    yd = np.array(g.getSolution().row_dual)[nR:]; keep = [q for q, v in zip(D, yd) if v > 1e-10]
    if save: save(keep)
    print('LOOP END it %d LP +%.3f active %d %s' % (it, o - o0, len(keep), collections.Counter(q[2][:2] for q in keep)), flush=True); return keep, o
def saver(path):
    def f(D): pickle.dump((D, {q[2]: {} for q in D}), open(path + '.t', 'wb')); os.replace(path + '.t', path)
    return f
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--thin', type=int, default=0); a.add_argument('--wins', default='0-51,0-14,14-27,27-39,39-51'); a.add_argument('--smooth', type=float, default=0.6); a = a.parse_args(); T0 = time.time(); os.makedirs('out', exist_ok=True)
    e = Engine(a.model, thin=a.thin); X = e.c.sol(); U = check_primal.check(e.m, X)[0]; g = e.start(); g.run(); base = g.getInfo().objective_function_value; print('base LP %.3f gap %.1f %.0fs' % (base, float(U) - base, time.time() - T0), flush=True); b = Blocks(e, False); st = ()
    if os.path.exists('prev/dcuts.pkl'): st = pickle.load(open('prev/dcuts.pkl', 'rb'))[0]
    keep, o = loop(e, b, g, a.minutes - (time.time() - T0) / 60 - 4, parse(a.wins), X, a.smooth, st, saver('out/dcuts.pkl')); print('END LP %.4f gap %.2f' % (o, float(U) - o), flush=True); json.dump({'cuts': len(keep), 'lp': o}, open('out/out.json', 'w'))
if __name__ == '__main__': main()
