"""Bundle ascent with blocks of several courses (joint blocks are solved as integer programs, single courses by engine.Course)."""
import sys, os, time, json, argparse, multiprocessing as mp, traceback, numpy as np, scipy.sparse as sp
import core, blocks, engine, cluster, ascend, fast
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
    def sides(s, c, L):
        pos = {j: i for i, j in enumerate(s.J)}; out = {}
        for j, q in L:
            r = []
            for lo, hi in ((s.lb[pos[j]], q), (q + 1, s.ub[pos[j]])):
                l, u = s.lb.copy(), s.ub.copy(); l[pos[j]] = lo; u[pos[j]] = hi
                if hi == 0: u[s.B.lk[s.B.lk[:, 1] == pos[j], 0]] = 0
                r.append(s.B.lp(c, l, u)[0])
            out[j, q] = tuple(r)
        return out
    def rc(s, c): r = s.B.lp(c, s.lb, s.ub); q = np.array(r[2]); q[s.B.typ == 'a'] = np.maximum(q[s.B.typ == 'a'], 0); return q
def single(C, v, lb, ub, fmin):
    """fixed tutorial counts or many columns: price oracle; otherwise the LP oracle"""
    J = C.cols[v]; k = C.typ[J] == 'n'; return fast.FastCourse(C, v, lb, ub) if (lb[J][k] == ub[J][k]).all() or len(J) >= fmin else engine.Course(C, v, lb, ub)
def nrange(C, v, c, lb, ub, room, fmin):
    """ranges of the tutorial counts of course v for points of value <= room at costs c: {column: (low, high)}"""
    J = C.cols[v]; big = len(J) >= fmin; l0, u0 = lb[J].copy(), ub[J].copy(); out = {}; pos = {j: i for i, j in enumerate(J)}
    if big: Q = fast.FastCourse(C, v, lb, ub); Q.leaf(c, Q.leaves[0]); pi = {i: p for p, i in enumerate(Q.D.kn)}
    else:
        K = engine.Course(C, v, lb, ub); K.const = float(c @ K.base); K.h.changeColsCost(len(K.free), np.arange(len(K.free), dtype=np.int32), c[K.free]); bas = K.lp(K.L0, K.U0, None)[2]; ip = {j: q for q, j in enumerate(K.iv)}; B = K.B
    def low(i, a, b):
        if big:
            if i not in pi: return -inf
            n0, n1 = Q.n0.copy(), Q.n1.copy(); n0[pi[i]] = a; n1[pi[i]] = b; q = fast.Leaf(n0, n1, Q.leaves[0].mu, Q.leaves[0].nu, .5); Q.leaf(c, q, tol=.02, itmax=100, stop=room); return q.val
        l, u = K.L0.copy(), K.U0.copy(); l[ip[i]] = a; u[ip[i]] = b; r = K.lp(l, u, bas)[0]
        if r <= room and r > room - 6:
            l, u = l0.copy(), u0.copy(); l[i] = a; u[i] = b
            if b == 0: u[B.lk[B.lk[:, 1] == i, 0]] = 0
            r = max(r, B.mip(c, l, u, tl=4, stop=room, gap=.05)[0])
        return r
    for i in np.flatnonzero((C.typ[J] == 'n') & (l0 < u0)):
        a = b = int(C.inc[J[i]]); lo, hi = int(l0[i]), int(u0[i])
        while a > lo and low(i, lo, a - 1) <= room: a -= 1
        while b < hi and low(i, b + 1, hi) <= room: b += 1
        out[int(J[i])] = (a, b); l0[i], u0[i] = a, b
        if big and i in pi: Q.n0[pi[i]] = a; Q.n1[pi[i]] = b
        if not big:
            K.L0[ip[i]] = a; K.U0[ip[i]] = b
            if b == 0: u0[B.lk[B.lk[:, 1] == i, 0]] = 0
    return out
def sides(C, v, K, c, L, lb, ub):
    """bounds of course v with one count on either side of q, at costs c"""
    J = C.cols[v]; pos = {j: i for i, j in enumerate(J)}; out = {}
    if isinstance(K, fast.FastCourse):
        pi = {i: p for p, i in enumerate(K.D.kn)}; b = K.leaves[0]
        for j, q in L:
            r = []; p = pi[pos[j]]
            for lo, hi in ((K.n0[p], q), (q + 1, K.n1[p])): n0, n1 = K.n0.copy(), K.n1.copy(); n0[p] = lo; n1[p] = hi; l = fast.Leaf(n0, n1, b.mu, b.nu, .5); K.leaf(c, l, tol=.02, itmax=150); r.append(l.val)
            out[j, q] = tuple(r)
        return out
    for j, q in L:
        r = []
        for lo, hi in ((lb[j], q), (q + 1, ub[j])):
            l, u = lb[J].copy(), ub[J].copy(); l[pos[j]] = lo; u[pos[j]] = hi
            if hi == 0: u[K.B.lk[K.B.lk[:, 1] == pos[j], 0]] = 0
            r.append(K.B.lp(c, l, u)[0])
        out[j, q] = tuple(r)
    return out
def worker(conn, C, bl, lb, ub, tl, tol, fmin):
    try:
        D = {k: single(C, V[0], lb, ub, fmin) if len(V) == 1 else JointBlock(C, V, lb, ub, tl, tol) for k, V in bl}; H = {}; last = {}; VV = dict(bl)
        while True:
            k, z = conn.recv()
            if k == 'ev':
                out = {}
                for b in D: t = time.time(); m, p = D[b].ev(z[b]); last[b] = z[b]; out[b] = (m, p, time.time() - t, round(D[b].gap, 2) if hasattr(D[b], 'gap') else len(D[b].leaves))
                conn.send(out)
            elif k == 'rc': conn.send({b: engine.redcost(K) if isinstance(K, engine.Course) else K.redcost(last[b]) if isinstance(K, fast.FastCourse) else K.rc(last[b]) for b, K in D.items()})
            elif k == 'st':
                out = {}
                for st, u in z.items():
                    if st not in H: H[st] = engine.Student(C, st, C.srows.get(st, ()), ub)
                    out[st] = H[st].ev([float(q) for q in u])
                conn.send(out)
            elif k == 'nr':          # {block: (course costs over C, room)} -> ranges
                out = {}
                for b, (c, room) in z.items(): out.update(nrange(C, VV[b][0], c, lb, ub, room, fmin))
                conn.send(out)
            elif k == 'sb':          # {block: (costs, [(column, q)])} -> {(column, q): (bound for count <= q, bound for count >= q + 1)}
                out = {}
                for b, (c, L) in z.items(): out.update(D[b].sides(c, L) if isinstance(D[b], JointBlock) else sides(C, VV[b][0], D[b], c, L, lb, ub))
                conn.send(out)
            elif k == 'box':         # new bounds for all blocks
                lb, ub = z; [h.setub(ub) for h in H.values()]
                for b, V in VV.items():
                    J = np.sort(np.concatenate([C.cols[v] for v in V])); o = D[b]
                    if (o.lb != lb[J]).any() or (o.ub != ub[J]).any():
                        if len(V) == 1 and not isinstance(o, fast.FastCourse): D[b] = single(C, V[0], lb, ub, fmin)
                        else: o.setbox(lb[J], ub[J])
                conn.send(1)
            else: break
    except Exception: conn.send(traceback.format_exc()); raise
class Engine3(engine.Engine):
    def __init__(s, C, sets, lb, ub, nw=4, tl=200, tol=.03, est={}, fmin=9000):
        s.fmin = fmin; s.lb, s.ub = lb, ub
        s.C = C; s.nw = nw; inj = {v for V in sets for v in V}; bl = {1000 + i: list(V) for i, V in enumerate(sets)}; bl.update({v: [v] for v in C.vs if v not in inj}); s.bl = bl; s.J = {k: np.sort(np.concatenate([C.cols[v] for v in V])) for k, V in bl.items()}; s.own = {v: k for k, V in bl.items() for v in V}
        w = lambda k: est.get(k, 30. if k >= 1000 else 25. * (len(s.J[k]) / 90000) ** 1.3 * 2); load = [0.] * nw; s.part = [[] for _ in range(nw)]
        for k in sorted(bl, key=lambda k: -w(k)): i = int(np.argmin(load)); s.part[i].append(k); load[i] += w(k)
        cb = np.array([s.own[v] for v in C.blk]); M = C.M; s.cross = np.array([len(set(cb[M.indices[M.indptr[i]:M.indptr[i + 1]]])) > 1 for i in np.flatnonzero(C.coup)]); s.crow = np.flatnonzero(C.coup)[s.cross]; s.p = []
        for ks in s.part: a, b = mp.Pipe(); q = mp.Process(target=worker, args=(b, C, [(k, bl[k]) for k in ks], lb, ub, tl, tol, fmin), daemon=True); q.start(); s.p.append(a)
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
    def shrink(s, y, val, L, T):
        """tighten tutorial counts: every point of value <= T at prices y; returns the number of changed bounds"""
        C = s.C; rc = C.cost - s.AT @ y; free = [k for k in s.J if k < 1000 and ((C.typ[s.J[k]] == 'n') & (s.lb[s.J[k]] < s.ub[s.J[k]])).any()]; z = [{k: (rc[s.J[k]], T - L + val[k]) for k in ks if k in free} for ks in s.part]; lb, ub = s.lb.copy(), s.ub.copy()
        for j, (a, b) in s.ask('nr', z).items(): lb[j] = max(lb[j], a); ub[j] = min(ub[j], b)
        q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0; ch = int((lb != s.lb).sum() + ((ub != s.ub) & (C.typ == 'n')).sum())
        if ch: s.lb, s.ub = lb, ub; s.ask('box', [(lb, ub)] * s.nw)
        return ch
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
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--start', default='best_b.npz'); ap.add_argument('--sets', required=True); ap.add_argument('--t', type=float, default=.01); ap.add_argument('--tl', type=float, default=200); ap.add_argument('--tol', type=float, default=.03); ap.add_argument('--harden', type=int, default=12); ap.add_argument('--fix', default=''); ap.add_argument('--fmin', type=int, default=16000); ap.add_argument('--cut', type=float, default=0); ap.add_argument('--every', type=float, default=1500); ap.add_argument('--t1', type=float, default=0)
    a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
    C = core.slim(core.strengthen(core.get(a.model))); f = a.start
    if os.path.exists('prev/core.xz'): __import__('shutil').copy('prev/core.xz', 'out/core.xz')
    if os.path.exists('prev/best_y.npz'): f = 'prev/best_y.npz'; a.t = a.t1 or float(np.load(f)['t'])
    elif not os.path.exists(f): f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
    lb, ub = C.lb.copy(), C.ub.copy()
    if a.fix:
        k = np.isin(C.typ, list(a.fix)); lb[k] = ub[k] = C.inc[k]; q = C.links[ub[C.links[:, 1]] == 0]; ub[q[C.typ[q[:, 0]] == 'x', 0]] = 0
    sets = [[int(q) for q in s.split(',')] for s in a.sets.split('/')] if a.sets != '-' else []; 
    if 'n0' in np.load(f).files: z = np.load(f); k = np.flatnonzero(C.typ == 'n'); lb[k] = np.maximum(lb[k], z['n0']); ub[k] = np.minimum(ub[k], z['n1']); q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0
    E = Engine3(C, sets, lb, ub, os.cpu_count(), a.tl, a.tol, fmin=a.fmin); y = load3(f, C, E); say('rows', len(E.hi), 'hard students', len(E.hard), 'blocks', len(E.bl), 'parts', [len(p) for p in E.part])
    def store(y, ph, t): X = ascend.primal(C, E.M); q = np.flatnonzero(X > 1e-6); np.savez_compressed('out/primal.npz', j=q.astype(np.int32), x=X[q].astype(np.float32), phi=ph); k = C.typ == 'n'; ascend.save_start('out/best_y.npz', C, E, y, phi=ph, t=t, n0=E.lb[k], n1=E.ub[k]); json.dump({'best_float_bound': ph, 'U': C.U, 't': t, 'sets': sets, 'sec': {str(k): round(v, 1) for k, v in E.tim.items() if v > 10}}, open('out/progress.json', 'w'))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools')); import mps
    json.dump({'model_sha256': mps.sha256(a.model), 'cuts': [], 'tree': {'mult': {}}}, open('out/out.json', 'w'))      # placeholder so that follow-up runs start
    M = None; t = a.t
    while left() > 120:
        if a.cut:
            ph, o = E.ev(y); val = {k: q[0] for k, q in o.items()}; k = (C.typ == 'n'); say('phi %.4f' % ph, 'slow', sorted(((round(q, 1), v, E.nl[v]) for v, q in E.tim.items()), reverse=True)[:8]); ch = E.shrink(y, val, ph, a.cut + .01); say('n bounds changed', ch, 'free n', int((E.lb[k] < E.ub[k]).sum()), 'of', int((C.lb[k] < C.ub[k]).sum()), 'courses with free n', len(set(C.blk[k & (E.lb < E.ub)] if 0 else C.blk[np.flatnonzero(k)[E.lb[k] < E.ub[k]]])))
            if ch and M: M = None
        end = time.time() + a.every if a.cut else 1e18
        y, ph, val, M, t = ascend.ascend(C, E, y, say, lambda: min(left(), end - time.time() + 60), t, store=store, harden=a.harden, M=M, stall=.002); say('BEST', ph, 'slow', sorted(((round(q, 1), v, E.nl[v]) for v, q in E.tim.items()), reverse=True)[:8])
        if not a.cut or ph > a.cut + .01: break
    E.close()
