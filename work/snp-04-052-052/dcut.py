"""Cutting plane loop for the late week cuts: LP duals -> exact plant programmes -> one valid row per plant -> LP."""
import argparse, pickle
from rdp import *
def addrow(e, g, D):
    d, lo, tag = agg.cut(e.A, D); idx = sorted(d); sc = 1024e3; g.addRow(float(lo) / sc, INF, len(idx), np.array(idx, dtype=np.int32), np.array([float(d[j]) / sc for j in idx]))
def splits(K): return [(F(i, K), F(i + 1, K)) for i in range(K)]
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--thin', type=int, default=9); a.add_argument('--t0', type=int, default=13); a.add_argument('--plants', default='0,1,2,3'); a.add_argument('--iters', type=int, default=200); a.add_argument('--cap', type=float, default=300); a.add_argument('--W', default='30,24'); a.add_argument('--smooth', type=float, default=0.0); a.add_argument('--K', type=int, default=3); a.add_argument('--Kf', type=int, default=6); a = a.parse_args(); T0 = time.time()
    pv = 'prev/dcuts.pkl'; e = Engine(a.model, thin=a.thin, dcuts=pv if os.path.exists(pv) else None); m = e.m; XF = e.c.sol(); U = check_primal.check(m, XF)[0]; g = e.start(); g.run(); b = Blocks(e, False); L = Late(b, a.t0); nR = e.nA + len(e.ext); D = [q for q in e.c.active if q[2][0] == 'D']; new = []; base = g.getInfo().objective_function_value; print('start LP %.3f gap %.1f  %.0fs' % (base, float(U) - base, time.time() - T0), flush=True); PL = list(map(int, a.plants.split(','))); W = tuple(map(int, a.W.split(','))); full = ((F(0), F(1)), (F(0), F(1))); it = 0; age = {}; yc = None; os.makedirs('out', exist_ok=True); hist = []; stage = 1; o = base; keep = D
    while it < a.iters and time.time() - T0 < a.minutes * 60 - (420 if stage == 1 else 1500):
        it += 1; sol = g.getSolution(); yl = np.array(sol.row_dual); cv = np.array(sol.col_value); z = np.zeros(e.n); z[e.A.old] = cv[:len(e.A.old)]; zc = mircut.values(e.A, cv); w = [(q[2], float(yl[nR + i]) / 1000) for i, q in enumerate(new)]
        # smoothing: prices are averaged with the previous ones (every price vector gives a valid row)
        y = e.lift(yl[:nR]); y = e.clean(y, {}); ys = y if yc is None else (np.rint(((1 - a.smooth) * y + a.smooth * yc) / 4).astype(np.int64) * 4); wd = collections.Counter(); 
        for t_, v in w: wd[t_] += v * (1 if yc is None else 1 - a.smooth)
        if yc is not None:
            for t_, v in wc: wd[t_] += v * a.smooth
        yc = ys; wc = list(wd.items()); d, lam, _ = L.prices(ys, wc); tab = b.tables(d, {}, max(1600, int(a.cap)) * MU); viol = []; gs = []
        for p in PL:
            fil = all(lam[p * 5 + 1, t] == 0 for t in range(a.t0, L.T)); kw = dict(cap=1500, cap4=1500, W=(60, 2)) if fil else dict(cap=a.cap, cap4=a.cap, W=W); combos = [(full, None)] if stage == 1 else [((f, full[1]), s5) for f in splits(a.Kf) for s5 in range(5)] if fil else [((f, h), None) for f in splits(a.K) for h in splits(a.K)]
            rs = [L.solve(p, d, lam, tab, z=z, zc=zc, phi=ph, s5=s5, verbose=it < 3 or stage == 2 and not fil, **kw) for ph, s5 in combos]; g_ = min(r[0] for r in rs); pr = rs[0][1]
            if stage == 2: print('  plant', p, 'values over the splits', [round(float(r[0])) for r in rs], '%.0fs' % (time.time() - T0), flush=True)
             q = L.cut(p, d, lam, tab, g_, pr, 'D%d,%d' % (p, int(time.time() * 10) % 10 ** 9)); lhs = sum(float(v) * (zc[j] if j in zc else z[j]) for j, v in q[0].items()); vi = (float(q[1]) - lhs) / SCL; viol.append(round(vi, 1)); gs.append(round(float(g_), 1)); s_ = float(sum(v * XF[j] for j, v in q[0].items()) - q[1]) / SCL
            if s_ < -1e-6: print('INVALID: cut', q[2], 'violated by the known solution by', -s_, flush=True); raise SystemExit(1)
            if vi > 0.5: addrow(e, g, q); new.append(q); age[q[2]] = it
        if max(viol) <= 0.5 and a.smooth == 0:
            if stage == 2: print('converged'); break
            stage = 2; print('stage 2: fractional positions split', flush=True); continue
        t1 = time.time(); g.run(); o = g.getInfo().objective_function_value; print('it %d LP %.3f (+%.2f) gap %.1f  DP %s violation %s cuts %d  lp %.0fs total %.0fs' % (it, o, o - base, float(U) - o, gs, viol, len(new), time.time() - t1, time.time() - T0), flush=True); hist.append(o)
        if max(viol) <= 0.5: a.smooth = 0.0
        yl = np.array(g.getSolution().row_dual)[nR:]; keep = [q for q, v in zip(new, yl) if v > 1e-9]; pickle.dump((D + keep, {q[2]: LAM[q[2]] for q in D + keep}), open('out/dcuts.pkl', 'wb'))
        if stage == 1 and len(hist) > 12 and hist[-1] - hist[-12] < 3: print('stalled'); break
    json.dump({'x': 1}, open('out/diag.json', 'w')); print('END LP %.4f gap %.2f active late cuts %d' % (o, float(U) - o, len(keep)))
if __name__ == '__main__': main()
