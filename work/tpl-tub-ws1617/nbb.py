"""Branch and bound on the tutorial counts with warm started bundle ascent in every node.
mode 'strong': measure what fixing single counts gives after re-pricing.  mode 'tree': best-first search, state in out/nodes.pkl.xz."""
import sys, os, time, json, argparse, pickle, lzma, numpy as np, scipy.sparse as sp
import core, engine, fast, ascend, asc3, cluster
inf = float('inf')
def pack(E, y): return y[:E.nR].copy(), {h: y[a:b].copy() for h, (a, b) in E.ep.items()}, E.R.copy()
def unpack(E, st):
    yR, U, R = st; E.setup(list(U)); full = np.zeros(E.C.m); full[R] = yR; z = np.zeros(len(E.hi)); z[:E.nR] = full[E.R]
    for h, (a, b) in E.ep.items(): z[a:b] = U[h]
    return z
def setbox(C, E, lb, ub):
    q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0; E.lb, E.ub = lb, ub; E.ask('box', [(lb, ub)] * E.nw)
def subpool(C, E, P, lb, ub):
    """bundle with the atoms of pool P that lie in the box"""
    M = ascend.Master(C, E); nz = np.flatnonzero((lb > 0) & (C.typ == 'n')); by = {}
    for j in nz: by.setdefault(E.own[C.blk[j]], []).append(j)
    for k, c, (j, x), l, a in zip(P.k, P.c, P.x, P.lam, P.age):
        if isinstance(k, tuple):
            if k[1] not in E.ep or (ub[j] == 0).any(): continue
        else:
            if (x > ub[j] + 1e-9).any(): continue
            r = by.get(k)
            if r is not None:
                d = dict(zip(j.tolist(), x.tolist()))
                if any(d.get(int(i), 0) < lb[i] - 1e-9 for i in r): continue
        M.k.append(k); M.c.append(c); M.x.append((j, x)); M.age.append(max(a - 2, 0)); M.lam = np.r_[M.lam, l]
    for v in E.J:
        if v not in {k for k in M.k if not isinstance(k, tuple)}: pass
    return M
def merge(P, M, amax):
    """bundle M back into the pool"""
    ids = {id(x[0]) for x in M.x}; keep = [i for i in range(len(P.k)) if id(P.x[i][0]) not in ids and P.age[i] < amax]
    P.k = [P.k[i] for i in keep] + M.k; P.c = [P.c[i] for i in keep] + M.c; P.x = [P.x[i] for i in keep] + M.x; P.age = [P.age[i] + 1 for i in keep] + list(M.age); P.lam = np.r_[P.lam[keep], M.lam]; P.G = None; return P
class Tree:
    def __init__(s, C, E, y, a, say):
        s.C, s.E, s.a, s.say = C, E, a, say; s.L0, s.U0 = E.lb.copy(), E.ub.copy(); s.pool = ascend.Master(C, E); s.kn = np.flatnonzero(C.typ == 'n')
        s.open = [dict(id=1, path=[], est=-inf, y=pack(E, y), n0=E.lb[s.kn].copy(), n1=E.ub[s.kn].copy(), par=0, tp=-inf)]; s.done = {}; s.nid = 1
    def box(s, N):
        lb, ub = s.L0.copy(), s.U0.copy(); lb[s.kn] = N['n0']; ub[s.kn] = N['n1']; return lb, ub
    def solve(s, N, tl, stall, log=False):
        """ascent in node N; returns value, block values, primal point"""
        C, E, a = s.C, s.E, s.a; setbox(C, E, *s.box(N)); y = unpack(E, N['y']); t0 = time.time(); f, o = E.ev(y)
        if f == inf: N['phi'] = inf; return inf, None, None
        M = subpool(C, E, s.pool, E.lb, E.ub); say = s.say if log else (lambda *z: None)
        y, ph, val, M, t = ascend.ascend(C, E, y, say, lambda: 60 + tl - (time.time() - t0), N.get('t', a.t), target=a.cut + .02, M=M, stall=stall, harden=a.harden)
        X = ascend.primal(C, M); s.pool = merge(s.pool, M, a.pool); N['phi'] = ph; N['y'] = pack(E, y); N['t'] = min(max(t, a.t / 8), a.t * 4); N['sec'] = time.time() - t0; return ph, val, X
    def tighten(s, N, ph, val):
        E = s.E; y = unpack(E, N['y']); ch = E.shrink(y, val, ph, s.a.cut + .01); N['n0'] = E.lb[s.kn].copy(); N['n1'] = E.ub[s.kn].copy(); N['tp'] = ph; return ch
    def probe(s, N, ph, val, X, top):
        """branching candidates (score, column, k, low side value, high side value) from fixed-price course bounds"""
        C, E = s.C, s.E; y = unpack(E, N['y']); rc = C.cost - E.AT @ y; k = s.kn[E.lb[s.kn] < E.ub[s.kn]]; fr = np.abs(X[k] - np.rint(X[k])); sp_ = np.maximum(X[k] * 0 + fr, 0); o = np.argsort(-sp_)[:top]; z = {}
        for i in o:
            if sp_[i] < .01: break
            j = int(k[i]); q = int(np.clip(np.floor(X[j]), E.lb[j], E.ub[j] - 1)); z.setdefault(E.own[C.blk[j]], []).append((j, q))
        r = E.ask('sb', [{b: (rc[E.J[b]], z[b]) for b in ks if b in z} for ks in E.part]); out = []
        for (j, q), (d, u) in r.items(): v = E.own[C.blk[j]]; d, u = max(ph - val[v] + d, ph), max(ph - val[v] + u, ph); g = sorted((min(d - ph, 50), min(u - ph, 50))); out.append((g[0] * 4 + g[1] + min(X[j] - q, q + 1 - X[j]), j, q, d, u))
        return sorted(out, reverse=True)
    def child(s, N, j, q, d, est):
        s.nid += 1; n0, n1 = N['n0'].copy(), N['n1'].copy(); i = int(np.searchsorted(s.kn, j))
        if d: n0[i] = q + 1
        else: n1[i] = q
        return dict(id=s.nid, path=N['path'] + [(int(j), int(n0[i]), int(n1[i]))], est=est, y=N['y'], n0=n0, n1=n1, par=N['id'], t=N.get('t', s.a.t), tp=N['tp'])
    def save(s):
        with lzma.open('out/tmp.xz', 'wb', preset=1) as h: pickle.dump(dict(open=s.open, done=s.done, nid=s.nid), h, 4)
        os.replace('out/tmp.xz', 'out/nodes.pkl.xz')
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--start', default='best_b.npz'); ap.add_argument('--sets', default='-'); ap.add_argument('--t', type=float, default=.01); ap.add_argument('--tl', type=float, default=240); ap.add_argument('--mtl', type=float, default=60); ap.add_argument('--tol', type=float, default=.03); ap.add_argument('--harden', type=int, default=25); ap.add_argument('--fix', default=''); ap.add_argument('--fmin', type=int, default=16000); ap.add_argument('--cut', type=float, default=121063)
    ap.add_argument('--mode', default='strong'); ap.add_argument('--root', type=float, default=1800); ap.add_argument('--top', type=int, default=24); ap.add_argument('--stall', type=float, default=.05); ap.add_argument('--pool', type=int, default=6); ap.add_argument('--part', default='')
    a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
    C = core.slim(core.strengthen(core.get(a.model))); f = a.start
    if os.path.exists('prev/core.xz'): __import__('shutil').copy('prev/core.xz', 'out/core.xz')
    if os.path.exists('prev/best_y.npz'): f = 'prev/best_y.npz'
    elif not os.path.exists(f): f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
    lb, ub = C.lb.copy(), C.ub.copy()
    if a.fix: k = np.isin(C.typ, list(a.fix)); lb[k] = ub[k] = C.inc[k]
    z = np.load(f)
    if 'n0' in z.files: k = np.flatnonzero(C.typ == 'n'); lb[k] = np.maximum(lb[k], z['n0']); ub[k] = np.minimum(ub[k], z['n1'])
    q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0
    sets = [[int(q) for q in s.split(',')] for s in a.sets.split('/')] if a.sets != '-' else []
    E = asc3.Engine3(C, sets, lb, ub, os.cpu_count(), a.mtl, a.tol, fmin=a.fmin); y = asc3.load3(f, C, E); T = Tree(C, E, y, a, say); nm = lambda j: '%d:%s' % (C.cn[j][1], C.cn[j][2])
    if a.mode == 'strong':
        N = T.open[0]; ph, val, X = T.solve(N, a.root, .01, log=True); say('root', ph); T.save(); ch = T.tighten(N, ph, val); say('tightened', ch, 'free', int((N['n0'] < N['n1']).sum())); fr = [(nm(j), int(E.lb[j]), int(E.ub[j]), round(float(X[j]), 2)) for j in T.kn if E.lb[j] < E.ub[j] and abs(X[j] - round(X[j])) > .02]; say('fractional counts', len(fr), fr)
        P = T.probe(N, ph, val, X, a.top); say('fixed-price branching', [(nm(j), q, round(d - ph, 2), round(u - ph, 2)) for _, j, q, d, u in P])
        for sc, j, q, d, u in P:
            if left() < 2 * a.tl + 120: break
            r = []
            for s in (0, 1): K = T.child(N, j, q, s, (d, u)[s]); v, _, X2 = T.solve(K, a.tl, a.stall); r += [round(v - ph, 3), round(K.get('sec', 0))]
            say('branch', nm(j), q, 'x %.2f' % X[j], 'inc', int(C.inc[j]), 'fixed price %.2f %.2f' % (d - ph, u - ph), 'after re-pricing', r)
    else:
        if os.path.exists('prev/nodes.pkl.xz'): z = pickle.load(lzma.open('prev/nodes.pkl.xz', 'rb')); T.open, T.done, T.nid = z['open'], z['done'], z['nid']; say('resumed', len(T.open), 'open', len(T.done), 'done')
        if a.part: i, m = map(int, a.part.split('/')); T.open = sorted(T.open, key=lambda N: N['id'])[i::m]; T.done = {}; T.nid = 10**6 * (i + 1) + T.nid
        json.dump({'model_sha256': __import__('hashlib').sha256(open(a.model, 'rb').read()).hexdigest(), 'cuts': [], 'tree': {'mult': {}}}, open('out/progress0.json', 'w')); ls = time.time(); cnt = 0
        while T.open and left() > a.tl + 90:
            T.open.sort(key=lambda N: N['est']); N = T.open.pop(0); root = not N['path']; ph, val, X = T.solve(N, a.root if root else a.tl, .01 if root else a.stall, log=root); cnt += 1; rec = dict(par=N['par'], path=N['path'], phi=ph)
            if ph > a.cut: T.done[N['id']] = dict(rec, y=N['y'], n0=N['n0'], n1=N['n1'], leaf=1); say('node', N['id'], 'par', N['par'], 'depth', len(N['path']), 'est %.2f' % N['est'], 'CLOSED %.2f' % min(ph, 1e9), 'open', len(T.open), 'low %.3f' % min([M['est'] for M in T.open], default=inf), '%.0fs' % N.get('sec', 0)); continue
            ch = T.tighten(N, ph, val) if ph > N['tp'] + 1.5 else 0; P = T.probe(N, ph, val, X, a.top)
            if not P: T.done[N['id']] = dict(rec, y=N['y'], n0=N['n0'], n1=N['n1'], stuck=1); say('node', N['id'], 'STUCK %.3f' % ph, 'integral counts'); continue
            _, j, q, d, u = P[0]; T.done[N['id']] = dict(rec, br=(int(j), q)); T.open += [T.child(N, j, q, 0, d), T.child(N, j, q, 1, u)]; T.open = [M for M in T.open if M['est'] < inf]
            say('node', N['id'], 'par', N['par'], 'depth', len(N['path']), 'est %.2f phi %.3f' % (N['est'], ph), 'tight', ch, 'free', int((N['n0'] < N['n1']).sum()), 'branch', nm(j), q, '+%.2f +%.2f' % (d - ph, u - ph), 'open', len(T.open), 'low %.3f' % min(M['est'] for M in T.open), 'pool', len(T.pool.k), '%.0fs' % N.get('sec', 0))
            if time.time() - ls > 600: T.save(); ls = time.time()
        T.save(); say('RESULT open', len(T.open), 'done', len(T.done), 'low', min([M['est'] for M in T.open], default=inf), 'stuck', sum('stuck' in d for d in T.done.values()))
        if not T.open: open('out/DONE', 'w').write('1')
    E.close()
