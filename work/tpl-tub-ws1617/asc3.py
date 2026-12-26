"""Bundle ascent with blocks of several courses (joint blocks are solved as integer programs, single courses by engine.Course)."""
import sys, os, time, json, argparse, multiprocessing as mp, traceback, numpy as np, scipy.sparse as sp
import core, blocks, engine, cluster, ascend
inf = float('inf')
class JointBlock:
    """integer program over a set of courses; keeps earlier solutions as starting points"""
    def __init__(s, C, V, lb, ub, tl, tol): s.B = cluster.Joint(C, V); s.J = s.B.J; s.tl = tl; s.tol = tol; s.pts = [C.inc[s.J].copy()]; s.setbox(lb[s.J], ub[s.J]); s.leaves = [0]
    def setbox(s, lb, ub): s.lb, s.ub = lb.copy(), ub.copy(); s.pts = [x for x in s.pts if (x >= lb - 1e-9).all() and (x <= ub + 1e-9).all()]
    def ev(s, c):
        h = min(s.pts, key=lambda x: c @ x) if s.pts else None; r = s.B.mip(c, s.lb, s.ub, tl=s.tl, gap=s.tol, pool=True, hint=h); b, o, x, res = r
        if b == inf: return inf, []
        for z in res:
            if not any(np.abs(z - q).max() < 1e-6 for q in s.pts[-12:]): s.pts.append(z)
        s.pts = s.pts[-40:]; s.gap = o - b; return b, [(float(c @ z), z) for z in res]
    def rc(s, c): r = s.B.lp(c, s.lb, s.ub); q = np.array(r[2]); q[s.B.typ == 'a'] = np.maximum(q[s.B.typ == 'a'], 0); return q
def worker(conn, C, bl, lb, ub, tl, tol):
    try:
        D = {k: engine.Course(C, V[0], lb, ub) if len(V) == 1 else JointBlock(C, V, lb, ub, tl, tol) for k, V in bl}; H = {}; last = {}
        while True:
            k, z = conn.recv()
            if k == 'ev':
                out = {}
                for b in D: t = time.time(); m, p = D[b].ev(z[b]); last[b] = z[b]; out[b] = (m, p, time.time() - t, len(D[b].leaves) if hasattr(D[b], 'on') else round(D[b].gap, 2))
                conn.send(out)
            elif k == 'rc': conn.send({b: engine.redcost(K) if isinstance(K, engine.Course) else K.rc(last[b]) for b, K in D.items()})
            elif k == 'st':
                out = {}
                for st, u in z.items():
                    if st not in H: H[st] = engine.Student(C, st, C.srows.get(st, ()), ub)
                    out[st] = H[st].ev([float(q) for q in u])
                conn.send(out)
            else: break
    except Exception: conn.send(traceback.format_exc()); raise
class Engine3(engine.Engine):
    def __init__(s, C, sets, lb, ub, nw=4, tl=200, tol=.03, est={}):
        s.C = C; s.nw = nw; inj = {v for V in sets for v in V}; bl = {1000 + i: list(V) for i, V in enumerate(sets)}; bl.update({v: [v] for v in C.vs if v not in inj}); s.bl = bl; s.J = {k: np.sort(np.concatenate([C.cols[v] for v in V])) for k, V in bl.items()}; s.own = {v: k for k, V in bl.items() for v in V}
        w = lambda k: est.get(k, 30. if k >= 1000 else 25. * (len(s.J[k]) / 90000) ** 1.3 * 2); load = [0.] * nw; s.part = [[] for _ in range(nw)]
        for k in sorted(bl, key=lambda k: -w(k)): i = int(np.argmin(load)); s.part[i].append(k); load[i] += w(k)
        cb = np.array([s.own[v] for v in C.blk]); M = C.M; s.cross = np.array([len(set(cb[M.indices[M.indptr[i]:M.indptr[i + 1]]])) > 1 for i in np.flatnonzero(C.coup)]); s.crow = np.flatnonzero(C.coup)[s.cross]; s.p = []
        for ks in s.part: a, b = mp.Pipe(); q = mp.Process(target=worker, args=(b, C, [(k, bl[k]) for k in ks], lb, ub, tl, tol), daemon=True); q.start(); s.p.append(a)
        s.tim = {}; s.nl = {}; s.setup([])
    def setup(s, hard):
        C = s.C; s.hard = sorted(hard); hs = set(s.hard); s.R = np.array([i for i in s.crow if not (C.rn[i][0] == 'clq' and C.rn[i][1] in hs)], int); s.EJ = np.concatenate([C.scols[h] for h in s.hard]).astype(int) if s.hard else np.zeros(0, int); q = len(s.EJ); s.nR = len(s.R); s.ep = {}; k = s.nR
        for h in s.hard: s.ep[h] = (k, k + len(C.scols[h])); k += len(C.scols[h])
        s.A = sp.vstack([C.M[s.R], sp.csr_matrix((np.ones(q), (np.arange(q), s.EJ)), shape=(q, C.n))]).tocsr(); s.AT = s.A.T.tocsr(); s.hi = np.r_[C.hi[s.R], np.zeros(q)]; s.ymax = np.r_[np.zeros(s.nR), np.full(q, inf)]
    def ev(s, y):
        rc = s.C.cost - s.AT @ y; out = {}
        for v, (m, p, t, nl) in s.ask('ev', [{k: rc[s.J[k]] for k in ks} for ks in s.part]).items(): out[v] = (m, p); s.tim[v] = t; s.nl[v] = nl
        if s.hard:
            for h, (m, ch) in s.students({h: y[s.ep[h][0]:s.ep[h][1]] for h in s.hard}).items(): out['s', h] = (m, [(m, ch)])
        return float(s.hi @ y) + sum(o[0] for o in out.values()), out
    def price(s, y):
        C = s.C; full = np.zeros(C.m); full[s.R] = y[:s.nR]; rf = np.zeros(C.n); U = {}; val = {}; hs = set(s.hard)
        for k, r in s.ask('rc', [None] * s.nw).items(): rf[s.J[k]] = r
        w = rf + C.M[s.R].T @ y[:s.nR]
        for h, rows in C.srows.items():
            K = np.array(C.scols[h]); vs = [C.cn[j][2] for j in K]
            if h in hs or len({s.own[v] for v in vs}) < 2: continue
            ra = {v: max(rf[C.cid['a', h, v]], 0.) for v in set(vs)}; U[h] = w[K] - np.array([ra[v] for v in vs]); val[h] = full[rows].sum() - sum(ra.values())
        return U, val
def load3(f, C, E):
    y, U = cluster.load_y(C, f); hard = [h for h in U if len({E.own[C.cn[j][2]] for j in C.scols[h]}) > 1]; E.setup(hard); z = np.zeros(len(E.hi)); z[:E.nR] = y[E.R]
    for h in hard: z[E.ep[h][0]:E.ep[h][1]] = U[h]
    return z
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--start', default='best_b.npz'); ap.add_argument('--sets', required=True); ap.add_argument('--t', type=float, default=.01); ap.add_argument('--tl', type=float, default=200); ap.add_argument('--tol', type=float, default=.03); ap.add_argument('--harden', type=int, default=12); ap.add_argument('--fix', default='')
    a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
    C = core.slim(core.strengthen(core.get(a.model))); f = a.start
    if os.path.exists('prev/core.xz'): __import__('shutil').copy('prev/core.xz', 'out/core.xz')
    if os.path.exists('prev/best_y.npz'): f = 'prev/best_y.npz'; a.t = float(np.load(f)['t'])
    elif not os.path.exists(f): f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
    lb, ub = C.lb.copy(), C.ub.copy()
    if a.fix:
        k = np.isin(C.typ, list(a.fix)); lb[k] = ub[k] = C.inc[k]; q = C.links[ub[C.links[:, 1]] == 0]; ub[q[C.typ[q[:, 0]] == 'x', 0]] = 0
    sets = [[int(q) for q in s.split(',')] for s in a.sets.split('/')] if a.sets != '-' else []; E = Engine3(C, sets, lb, ub, os.cpu_count(), a.tl, a.tol); y = load3(f, C, E); say('rows', len(E.hi), 'hard students', len(E.hard), 'blocks', len(E.bl), 'parts', [len(p) for p in E.part])
    def store(y, ph, t): ascend.save_start('out/best_y.npz', C, E, y, phi=ph, t=t); json.dump({'best_float_bound': ph, 'U': C.U, 't': t, 'sets': sets, 'sec': {str(k): round(v, 1) for k, v in E.tim.items() if v > 10}}, open('out/progress.json', 'w'))
    y, ph, val, M, t = ascend.ascend(C, E, y, say, left, a.t, store=store, harden=a.harden); say('BEST', ph); E.close()
