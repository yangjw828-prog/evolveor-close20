"""Parallel neighbourhood search on the aggregated strengthened model: one plant over several weeks, or all plants over a few weeks."""
import argparse, random, agg, exactfix, multiprocessing as mp
from core import *
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--tl', type=float, default=90); a.add_argument('--seed', type=int, default=1); a = a.parse_args(); T0 = time.time(); random.seed(a.seed)
    THREADS[0] = 1; c = Core(a.model); m = c.m; s = c.s; c.root(); A = agg.build(c, all_ind=True); st = 'prev/best.sol'; XF = c.sol(st if os.path.exists(st) else None); best = check_primal.check(m, XF)[0]; X = np.array([float(v) for v in XF]); exactfix.write(c, XF, 'out/best.sol'); U0 = best
    own = {b: j for j, b in c.bin.items()}; ints = np.array([j for j in range(s.n) if m.isint[j]]); ni = np.array([A.new[j] for j in ints], dtype=np.int32); base = [own.get(j, j) for j in ints]
    tau = np.array([c.tau[j] for j in base]); lb = np.array([float(m.lb[j]) for j in ints]); ub = np.array([float(m.ub[j]) for j in ints])
    fg = [k for k in range(len(s.chains)) if s.kind[k] == 'FG']; pl = {}
    for k, ch in enumerate(s.chains):                                            # plant of every integer column, -1 = shared component
        if s.kind[k] == 'FG':
            for i in ch:
                for j, v in s.rows[i]:
                    if m.isint[j]: pl[j] = fg.index(k) // 5
    bom = {}
    for k, ch in enumerate(s.chains):
        if s.kind[k] == 'BOM':
            q = {pl[j] for i in ch for j, v in s.rows[i] if m.isint[j] and j in pl}; bom[k] = q.pop() if len(q) == 1 else -1
    for k, ch in enumerate(s.chains):
        if s.kind[k] == 'WH':
            kb = next(s.chain[i2] for i in ch for j, _ in s.rows[i] if not m.isint[j] for i2, _ in m.col[j] if i2 in s.chain and s.kind[s.chain[i2]] == 'BOM')
            for i in ch:
                for j, v in s.rows[i]:
                    if m.isint[j]:
                        pl[j] = bom[kb]
                        for i2, _ in m.col[j]:
                            if i2 in s.chain and s.kind[s.chain[i2]] == 'SUP':
                                for i3 in s.chains[s.chain[i2]]:
                                    for j3, _ in s.rows[i3]:
                                        if m.isint[j3]: pl[j3] = bom[kb]
    plant = np.array([pl.get(j, -1) for j in base]); isP = np.array([c.kindof[j] == 'P' for j in base])
    def mask(p, t, w): return (np.where(isP, (tau >= t) & (tau < t + w), (tau >= t - 1) & (tau < t + w + 2))) & ((plant == p) | (plant == -1) if p >= 0 else True)
    cuts = [agg.cut(A, q) for q in c.active]
    def work(qi, qo):
        while True:
            job = qi.get()
            if job is None: return
            (p, t, w), xi = job; free = mask(p, t, w); g = highs(A.m, relax=False, threads=1); g.setOptionValue('output_flag', False); c.add(g, cuts); g.changeColsBounds(len(ni), ni, np.where(free, lb, xi), np.where(free, ub, xi)); g.setSolution(len(ni), ni, xi)
            g.setOptionValue('mip_rel_gap', 1e-9); g.setOptionValue('mip_abs_gap', 1.0); g.setOptionValue('time_limit', a.tl); t0 = time.time(); g.run(); i = g.getInfo(); y = np.rint(np.array(g.getSolution().col_value)[ni]) if i.primal_solution_status == 2 else xi; qo.put(((p, t, w), y, np.flatnonzero(y != xi), i.objective_function_value, i.mip_dual_bound, time.time() - t0))
    qi = mp.Queue(); qo = mp.Queue(); ps = [mp.Process(target=work, args=(qi, qo), daemon=True) for _ in range(4)]; [q.start() for q in ps]
    def newjobs():
        J = [(p, t, 4) for p in range(4) for t in range(a.seed % 3, 50, 3)] + [(-1, t, 2) for t in range(a.seed % 2, 50, 2)] + [(p, t, 7) for p in range(4) for t in range(a.seed % 5, 48, 5)]; random.shuffle(J); return J
    J = newjobs(); fl = 0; n = 0; stat = collections.defaultdict(lambda: [0, 0.0, 0, 0.0]); last = time.time(); rounds = 0
    while time.time() - T0 < a.minutes * 60 - a.tl - 120:
        while fl < 5:
            if not J: J = newjobs(); rounds += 1; print('ROUND', rounds, 'U %.3f' % float(best), flush=True)
            qi.put((J.pop(), X[ints])); fl += 1
        job, y, ch, o, d, sec = qo.get(); fl -= 1; n += 1; q = stat[(min(job[0], 0), job[2])]; q[0] += 1; q[2] += sec > a.tl; u0 = best; q[3] += max(0, float(best) - d)
        if len(ch) and o < float(best) + 3000:
            x = X.copy(); x[ints[ch]] = y[ch]; r = c.exact(x)
            if r and r[0] < best: best, XF = r; X = np.array([float(v) for v in XF]); exactfix.write(c, XF, 'out/best.sol'); q[1] += float(u0 - best); print('%.0fs NEW U %.6f  job %s gain %.2f' % (time.time() - T0, float(best), job, float(u0 - best)), flush=True)
        if time.time() - last > 600: last = time.time(); print('%.0fs jobs %d U %.3f total gain %.2f' % (time.time() - T0, n, float(best), float(U0 - best)), {k: (v[0], round(v[1], 1), v[2], round(v[3] / v[0], 1)) for k, v in stat.items()}, flush=True)
    print('END U %.6f total gain %.2f' % (float(best), float(U0 - best)), {k: (v[0], round(v[1], 1), v[2], round(v[3] / v[0], 1)) for k, v in stat.items()}); [q.terminate() for q in ps]
if __name__ == '__main__': main()
