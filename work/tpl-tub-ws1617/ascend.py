"""Bundle ascent on the Lagrangian dual using engine.Engine (strengthened group rows, warm-started course problems)."""
import sys, os, time, json, argparse, pickle, numpy as np, scipy.sparse as sp
import core, engine
class Master:
    """atoms are sparse points: courses on columns 0..n-1; a hard student's copy enters its equality rows with coefficient -1"""
    def __init__(s, C, E): s.C = C; s.E = E; s.k = []; s.c = []; s.x = []; s.age = []; s.lam = np.zeros(0); s.seen = set(); s.G = None
    def add(s, k, x):
        C = s.C; st = isinstance(k, tuple); key = (k, tuple(x) if st else np.round(x, 6).tobytes())
        if key in s.seen: return 0
        s.seen.add(key)
        if st: J = np.array(C.scols[k[1]])[list(x)] if len(x) else np.zeros(0, int); s.c.append(0.); s.x.append((J, np.ones(len(J))))
        else: q = np.flatnonzero(x); J = s.E.J[k]; s.c.append(float(C.cost[J] @ x)); s.x.append((J[q], x[q]))
        s.k.append(k); s.age.append(0); s.lam = np.r_[s.lam, 0.]; s.G = None; return 1
    def prune(s, amax):
        k = [i for i in range(len(s.k)) if s.age[i] < amax and (not isinstance(s.k[i], tuple) or s.k[i][1] in s.E.ep)]; s.k = [s.k[i] for i in k]; s.c = [s.c[i] for i in k]; s.x = [s.x[i] for i in k]; s.age = [s.age[i] for i in k]; s.lam = s.lam[k]; s.seen = set(); s.G = None
    def mat(s):
        if s.G is not None: return s.G
        n = s.C.n; ptr = np.cumsum([0] + [len(j) for j, _ in s.x]); X = sp.csr_matrix((np.concatenate([v for _, v in s.x]), np.concatenate([j for j, _ in s.x]), ptr), shape=(len(s.x), n)); st = np.array([isinstance(k, tuple) for k in s.k])
        A = s.E.A; nR = s.E.nR; G = (X @ s.E.AT).tocsr()
        if st.any():          # students: only equality rows, sign -1
            D = sp.diags(np.where(st, 0., 1.)); G2 = -(sp.diags(st.astype(float)) @ X @ A[nR:].T); G = (D @ G + sp.hstack([sp.csr_matrix((len(s.x), nR)), G2])).tocsr()
        s.G = G; return G
    def solve(s, yh, t, tol, itmax=4000):
        keys = {k: i for i, k in enumerate(dict.fromkeys(s.k))}; vv = np.array([keys[k] for k in s.k]); nb = len(keys); G = s.mat(); GT = G.T.tocsr(); c = np.array(s.c); n = len(c); hi = s.E.hi; ym = s.E.ymax; cnt = np.bincount(vv, minlength=nb); idx = -np.ones((nb, cnt.max()), int); f = np.zeros(nb, int)
        for i, v in enumerate(vv): idx[v, f[v]] = i; f[v] += 1
        ok = idx >= 0; lam = s.lam.copy(); w = np.bincount(vv, lam, nb); lam = np.where(w[vv] > 1e-9, lam / np.maximum(w[vv], 1e-9), 1 / cnt[vv]); lam = proj(lam, idx, n)
        z = np.random.default_rng(1).random(n)
        for _ in range(20): w = G @ (GT @ z); nr = np.linalg.norm(w); z = w / nr
        Lip = 1.05 * nr * t; mu = lam.copy(); th = 1.
        for it in range(itmax):
            if it % 25 == 0 or it == itmax - 1:
                gl = hi - GT @ lam; yl = np.minimum(ym, yh + t * gl); q2 = c - G @ yl; q = np.full(idx.shape, np.inf); q[ok] = q2[idx[ok]]; pv = hi @ yl + q.min(1).sum(); D = lam @ q2 + hi @ yl
                if D - pv < tol(pv): break
            y = np.minimum(ym, yh + t * (hi - GT @ mu)); new = proj(mu - (c - G @ y) / Lip, idx, n); th2 = (1 + (1 + 4 * th * th) ** .5) / 2
            if (mu - new) @ (new - lam) > 0: th2 = 1.; mu = new
            else: mu = new + (th - 1) / th2 * (new - lam)
            lam, th = new, th2
        s.lam = lam; s.age = [0 if l > 1e-7 else g + 1 for l, g in zip(lam, s.age)]; return yl, pv, it, D - pv
def proj(L, idx, n):
    P = np.full(idx.shape, -1e30); ok = idx >= 0; P[ok] = L[idx[ok]]; Z = -np.sort(-P, 1); cs = np.cumsum(np.where(Z > -1e29, Z, 0), 1) - 1; k = np.arange(1, idx.shape[1] + 1); cond = (Z - cs / k > 0) & (Z > -1e29); r = cond.shape[1] - 1 - np.argmax(cond[:, ::-1], 1)
    th = cs[np.arange(len(r)), r] / (r + 1); out = np.zeros(n); W = np.maximum(P - th[:, None], 0); out[idx[ok]] = W[ok]; return out
def ascend(C, E, y, say, left, t=.003, iters=10**6, target=np.inf, store=None, M=None, stall=.03, harden=15):
    """returns best y, value, master (its lam gives a convex primal point)"""
    f, o = E.ev(y); M = M or Master(C, E); val = {v: q[0] for v, q in o.items()}
    E.M = M; lb0, ub0 = getattr(E, 'lb', C.lb), getattr(E, 'ub', C.ub); inn = (C.inc >= lb0) & (C.inc <= ub0)
    def seed(ks):
        for v in ks:
            J = np.array(C.scols[v[1]]) if isinstance(v, tuple) else E.J[v]
            if inn[J].all(): M.add(v, [i for i, j in enumerate(J) if C.inc[j] > .5] if isinstance(v, tuple) else C.inc[J])
    if not M.k: seed(list(E.J) + [('s', h) for h in E.hard])
    for v, (m, p) in o.items(): [M.add(v, x) for _, x in p]
    yh, ph = y, f; null = 0; hist = [ph]; say('start %.4f' % ph, 'slow', sorted(((round(a, 1), v, E.nl[v]) for v, a in E.tim.items()), reverse=True)[:6])
    for it in range(1, iters + 1):
        if left() < 60: break
        tm = time.time(); y, mv, k, gp = M.solve(yh, t, lambda pv: max(.003, .03 * (pv - ph))); y = rnd(y); tm = time.time() - tm; pred = mv - ph; te = time.time(); f, o = E.ev(y); te = time.time() - te
        add = sum(M.add(v, x) for v, (m, p) in o.items() for _, x in p); good = f - ph > .1 * pred
        if it <= 10 or it % 10 == 0 or good: say('it', it, 'phi %.3f best %.3f model %.3f' % (f, max(f, ph), mv), 'S' if good else '-', 't %.3g' % t, 'atoms', len(M.k), 'fista', k, 'gap %.2g' % gp, 'sec %.0f+%.0f' % (tm, te))
        if good: t *= 1.7 if f - ph > .5 * pred else 1.; null = 0
        else:
            null += 1
            if null % 12 == 0: t *= .6
        if f > ph: yh, ph = y, f; val = {v: q[0] for v, q in o.items()}
        if it % 8 == 0: M.prune(20)
        if it % harden == 0 or it == 1 and not E.hard:
            E.ev(yh); g, U = E.exact(yh); new = {h: U[h] for h, q in g.items() if q > 2e-3}; say('students with an integer gain', len(g), 'sum %.3f' % sum(g.values()), 'new', len(new))
            if new:
                yh = rnd(E.harden(yh, new)); M.G = None; M.prune(10**9); ph, o = E.ev(yh); val = {v: q[0] for v, q in o.items()}; say('hard students', len(E.hard), 'phi %.4f' % ph)
                seed([('s', h) for h in new])
                for v, (m, p) in o.items(): [M.add(v, x) for _, x in p]
                continue
        if store and it % 5 == 0: store(yh, ph, t)
        hist.append(ph)
        if ph >= target or pred < stall: break
    if store: store(yh, ph, t)
    return yh, ph, val, M, t
def primal(C, M):
    """convex combination of the atoms: course columns only"""
    X = np.zeros(C.n)
    for k, (j, x), l in zip(M.k, M.x, M.lam):
        if l > 1e-9 and not isinstance(k, tuple): X[j] += l * x
    return X
def load_start(f, C, E):
    z = np.load(f); full = np.zeros(C.m); full[np.flatnonzero(C.coup)[z['i']]] = z['v']; E.setup([int(h) for h in z['hard']]); y = np.zeros(len(E.hi)); y[:E.nR] = full[E.R]; y[E.nR:] = z['u']; return y
def save_start(f, C, E, y, **kw):
    full = np.zeros(C.m); full[E.R] = y[:E.nR]; q = full[C.coup]; i = np.flatnonzero(q); np.savez_compressed('out/tmp.npz', i=i.astype(np.int32), v=q[i], hard=np.array(E.hard, int), u=y[E.nR:], **kw); os.replace('out/tmp.npz', f)
def rnd(y): y = np.round(y * 2**20) / 2**20; y[np.abs(y) < 1e-7] = 0; return y
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--start', default='start1.npz'); ap.add_argument('--t', type=float, default=.003); ap.add_argument('--iters', type=int, default=10**6); ap.add_argument('--harden', type=int, default=15); ap.add_argument('--fixn', default='')
    a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
    C = core.slim(core.strengthen(core.get(a.model)))
    if os.path.exists('prev/core.xz'): __import__('shutil').copy('prev/core.xz', 'out/core.xz')
    if os.path.exists('prev/best_y.npz'): a.start = 'prev/best_y.npz'; a.t = float(np.load(a.start)['t'])
    f = a.start if os.path.exists(a.start) else os.path.join(os.path.dirname(os.path.abspath(__file__)), a.start)
    lb, ub = C.lb.copy(), C.ub.copy()
    if a.fixn:          # experiment: tutorial counts of some courses ('all' or a list) as in the incumbent
        k = (C.typ == 'n') & (np.ones(C.n, bool) if a.fixn == 'all' else np.isin(C.blk, [int(q) for q in a.fixn.split(',')])); lb[k] = ub[k] = C.inc[k]; q = C.links[ub[C.links[:, 1]] == 0]; ub[q[C.typ[q[:, 0]] == 'x', 0]] = 0
    E = engine.Engine(C, lb, ub, os.cpu_count()); y = load_start(f, C, E); say('rows', len(E.hi), 'hard students', len(E.hard))
    def store(y, ph, t): save_start('out/best_y.npz', C, E, y, phi=ph, t=t); json.dump({'best_float_bound': ph, 'U': C.U, 't': t}, open('out/progress.json', 'w'))
    y, ph, val, M, t = ascend(C, E, y, say, left, a.t, a.iters, store=store, harden=a.harden); say('BEST', ph); E.close()
