"""Large neighbourhood search: free a disc of the 32x32 grid, fix the rest, solve the MIP with a float margin."""
import argparse, os, sys, time, random, multiprocessing as mp
import numpy as np, scipy.sparse as sp, highspy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
G = {}; EPS = 1e-10   # rows are accepted only with this float margin; tools/check_primal.py is the exact judge

def load(path):
    m = mps.read(path); n = 1024
    I = [i for j in range(n) for i, _ in m.col[j]]; J = [j for j in range(n) for _ in m.col[j]]; V = [float(a) for j in range(n) for _, a in m.col[j]]
    A = sp.csr_matrix((V, (I, J)), shape=(len(m.rname), n)); assert all(l is not None and h is None for l, h in zip(m.lo, m.hi))
    return m, A, np.array([float(l) for l in m.lo]), np.array([float(v) for v in m.cost[:n]]), float(m.offset + m.cost[1024] * m.lb[1024])

def init(path):
    G['m'], G['A'], G['b'], G['c'], _ = load(path); G['Af'] = G['A']; G['cf'] = G['c']

def sub(job):
    free, x, tl, seed = job; A, b, Af, cf = G['A'], G['b'], G['Af'], G['cf']
    free = np.array(sorted(free)); xf = x.copy(); xf[free] = 0
    rows = np.flatnonzero(np.asarray(abs(A[:, free]).sum(1)).ravel()); rest = b[rows] - A[rows] @ xf
    B = Af[rows][:, free].tocsr(); r = rest
    # drop rows that cannot bind
    lo = np.asarray(B.minimum(0).sum(1)).ravel() * 255; k = lo < r + 1e-9; B = B[k].tocsr(); r = r[k]
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.setOptionValue('random_seed', seed)
    h.setOptionValue('time_limit', tl); h.setOptionValue('mip_rel_gap', 0.0); h.setOptionValue('mip_abs_gap', 1e-4); h.setOptionValue('mip_feasibility_tolerance', 1e-9); h.setOptionValue('primal_feasibility_tolerance', 1e-9)
    lp = highspy.HighsLp(); lp.num_col_ = len(free); lp.num_row_ = B.shape[0]; lp.col_cost_ = cf[free]
    lp.col_lower_ = np.zeros(len(free)); lp.col_upper_ = np.full(len(free), 255.); lp.row_lower_ = r + 2 * EPS; lp.row_upper_ = np.full(len(r), highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_ = B.indptr; lp.a_matrix_.index_ = B.indices; lp.a_matrix_.value_ = B.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * len(free); h.passModel(lp)
    s = highspy.HighsSolution(); s.col_value = [float(v) for v in x[free]]; h.setSolution(s)
    h.run(); st = h.getModelStatus(); v = np.array(h.getSolution().col_value)
    info = h.getInfo(); return free, (np.rint(v).astype(np.int64) if len(v) == len(free) else x[free]), st == highspy.HighsModelStatus.kOptimal, info.mip_dual_bound - float(cf[free] @ x[free]), info.mip_node_count

def main():
    p = argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('out'); p.add_argument('--minutes', type=float); p.add_argument('--sol', default='data/supportcase39.sol.gz')
    p.add_argument('--procs', type=int, default=4); p.add_argument('--r', type=float, default=3.0); p.add_argument('--tl', type=float, default=60); a = p.parse_args(); t0 = time.time()
    m, A, b, c, const = load(a.model); x = np.array([int(v) for v in check_primal.read_sol(m, a.sol)[:1024]], dtype=np.int64)
    obj = lambda x: float(c @ x); ok = lambda x: (A @ x >= b + EPS).all() and x.min() >= 0 and x.max() <= 255
    assert ok(x); cur = obj(x); print('start', cur + const, flush=True); rng = random.Random(int(t0)); od = os.path.dirname(a.out) or '.'
    def save():
        with open(od + '/best.sol', 'w') as f:
            for j in range(1024):
                if x[j]: f.write('%s %d\n' % (m.cname[j], x[j]))
            f.write('%s %s\n' % (m.cname[1024], m.lb[1024]))
    save(); pool = mp.Pool(a.procs, init, (a.model,)); pend = []; r = a.r; score = {}; done = 0; opt = 0; last = 0
    act = [(i, j) for i in range(32) for j in range(32)]
    interior = {(i, j) for i, j in act if all(x[32 * k + l] == x[32 * i + j] for k in range(max(0, i - 2), min(32, i + 3)) for l in range(max(0, j - 2), min(32, j + 3)))}
    ctr = [q for q in act if q not in interior]; print('centres', len(ctr), flush=True); order = []
    while time.time() - t0 < a.minutes * 60 - a.tl:
        while len(pend) < a.procs:
            if not order: order = ctr[:]; rng.shuffle(order); print('%.0fs sweep r=%.2f obj=%.6f done=%d opt=%d' % (time.time() - t0, r, cur + const, done, opt), flush=True); r = r if done == 0 else (r + .5 if opt > .8 * done else max(2, r - .5) if opt < .4 * done else r); done = opt = 0
            ci, cj = order.pop(); free = [32 * i + j for i, j in act if (i - ci) ** 2 + (j - cj) ** 2 <= r * r]
            pend.append(pool.apply_async(sub, ((free, x.copy(), a.tl, rng.randrange(10 ** 6)),)))
        for q in pend[:]:
            if q.ready():
                pend.remove(q); free, v, o, gap, nodes = q.get(); done += 1; opt += o; y = x.copy(); y[free] = v
                if (y != x).any() and ok(y):
                    z = obj(y)
                    if z < cur - 1e-7: x = y; cur = z; print('%.0fs new %.6f nodes %d' % (time.time() - t0, cur + const, nodes), flush=True); save()
        time.sleep(.02)
    pool.terminate(); assert ok(x); save(); print('final', cur + const, flush=True)
if __name__ == '__main__': main()
