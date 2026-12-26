"""Proximal bundle ascent on the Lagrangian dual: coupling rows priced, one integer subproblem per course.

phi(y) = sum_i y_i hi_i + sum_v min { (c - A'y)_v x_v : x_v in X_v },  y <= 0 on coupling rows.
Every evaluation uses the solver's dual bounds, so phi values are (floating point) valid lower bounds.
"""
import sys, os, time, json, argparse, pickle, multiprocessing as mp, numpy as np, scipy.sparse as sp
import core, blocks
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume')
ap.add_argument('--t', type=float, default=.02); ap.add_argument('--start', default=''); ap.add_argument('--box', default=''); ap.add_argument('--gap', type=float, default=.05); ap.add_argument('--iters', type=int, default=10**6); ap.add_argument('--only', default='')
a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
C = core.get(a.model); R = np.flatnonzero(C.coup); AC = C.M[R]; hi = C.hi[R]; ATC = AC.T.tocsr(); pos = {v: i for i, v in enumerate(C.vs)}; os.makedirs('out', exist_ok=True)
lb, ub = C.lb.copy(), C.ub.copy(); B = {}
def ev(task):
    v, c, tl, hint = task; t = time.time(); B[v] = B.get(v) or blocks.Block(C, v); b = B[v]; J = b.J
    bd, o, x, pool = b.mip(c, lb[J], ub[J], tl=tl, gap=a.gap if len(J) > 5000 else 1e-3, pool=True, hint=hint)
    return v, bd, o, [np.round(z) for z in pool], time.time() - t
class Atoms:
    def __init__(s): s.v = []; s.c = []; s.cols = []; s.x = []; s.key = set(); s.age = []
    def add(s, v, x):
        k = (v, x.tobytes())
        if k in s.key: return 0
        s.key.add(k); J = C.cols[v]; nz = np.flatnonzero(x); g = np.zeros(C.n); g[J] = x; s.v.append(pos[v]); s.c.append(float(C.cost[J] @ x)); s.cols.append(sp.csr_matrix(AC @ g)); s.x.append(x.astype(np.int8)); s.age.append(0); return 1
    def mat(s): return sp.vstack(s.cols).tocsr()        # atoms x rows
    def prune(s, keep):
        k = np.flatnonzero(keep); s.v = [s.v[i] for i in k]; s.c = [s.c[i] for i in k]; s.cols = [s.cols[i] for i in k]; s.x = [s.x[i] for i in k]; s.age = [s.age[i] for i in k]; s.key = {(C.vs[v], x.astype(float).tobytes()) for v, x in zip(s.v, s.x)}
def proj(L, idx, n):
    """project each group of L (rows padded) onto the simplex"""
    P = np.full(idx.shape, -1e30); ok = idx >= 0; P[ok] = L[idx[ok]]; S = -np.sort(-P, 1); cs = np.cumsum(np.where(S > -1e29, S, 0), 1) - 1; k = np.arange(1, idx.shape[1] + 1); cond = (S - cs / k > 0) & (S > -1e29); r = cond.shape[1] - 1 - np.argmax(cond[:, ::-1], 1)
    th = cs[np.arange(len(r)), r] / (r + 1); out = np.zeros(n); W = np.maximum(P - th[:, None], 0); out[idx[ok]] = W[ok]; return out
def master(At, yh, t, lam, tol, itmax=3000):
    G = At.mat(); GT = G.T.tocsr(); c = np.array(At.c); n = len(c); vv = np.array(At.v); cnt = np.bincount(vv, minlength=len(C.vs)); idx = -np.ones((len(C.vs), cnt.max()), int); f = np.zeros(len(C.vs), int)
    for i, v in enumerate(vv): idx[v, f[v]] = i; f[v] += 1
    z = np.random.default_rng(1).random(n)
    for _ in range(25): w = G @ (GT @ z); nr = np.linalg.norm(w); z = w / nr
    Lip = 1.05 * nr * t; best = None; mu = lam.copy(); th = 1.; ok = idx >= 0
    for it in range(itmax):
        g = hi - GT @ mu; y = np.minimum(0, yh + t * g); gr = c - G @ y
        if it % 25 == 0 or it == itmax - 1:
            gl = hi - GT @ lam; yl = np.minimum(0, yh + t * gl); gl2 = c - G @ yl; q = np.full(idx.shape, np.inf); q[ok] = gl2[idx[ok]]; pv = hi @ yl + q.min(1).sum(); D = lam @ gl2 + hi @ yl     # model value; aggregated value
            if D - pv < tol(pv, yl): break
        new = proj(mu - gr / Lip, idx, n); th2 = (1 + (1 + 4 * th * th) ** .5) / 2
        if (mu - new) @ (new - lam) > 0: th2 = 1.; mu = new
        else: mu = new + (th - 1) / th2 * (new - lam)
        lam, th = new, th2
    return yl, pv, lam, it, D - pv
def evaluate(pool, y, tl, hints):
    rc = C.cost - 0.; rc -= ATC @ y; tasks = [(v, rc[C.cols[v]], tl, hints.get(v)) for v in only]; tasks.sort(key=lambda q: -tim.get(q[0], len(q[1]) / 1e3)); tot = float(hi @ y); out = {}
    for v, bd, o, xs, tt in pool.imap_unordered(ev, tasks): tot += bd; out[v] = (bd, o, xs); tim[v] = tt
    return tot, out
only = [int(v) for v in a.only.split(',')] if a.only else C.vs; tim = {}; At = Atoms(); st = None
for f in ('prev/bundle.pkl', a.start):
    if f and os.path.exists(f) and not f.endswith('.npz'): st = pickle.load(open(f, 'rb')); break
if a.start.endswith('.npz') and not st: z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.start)); yh = np.zeros(len(R)); assert z['n'] == len(R); yh[z['i']] = z['v']; st = {'y': yh}
if st and 'atoms' in st:
    yh = st['y']
    for v, x in st['atoms']: At.add(v, x.astype(float))
elif st: yh = st['y']
else: yh = np.zeros(len(R))
for v in C.vs: At.add(v, C.inc[C.cols[v]])
yh = np.round(np.minimum(yh, 0) * 2**20) / 2**20; t = a.t if not st or 't' not in st else st['t']; hints = {}
def store():
    pickle.dump({'y': yh, 'phi': ph, 't': t, 'atoms': [(C.vs[v], x) for v, x in zip(At.v, At.x)], 'val': val}, open('out/bundle.tmp', 'wb'), 4); os.replace('out/bundle.tmp', 'out/bundle.pkl'); json.dump({'best_float_bound': ph, 'U': C.U}, open('out/progress.json', 'w'))
with mp.Pool(4) as pool:
    ph, o = evaluate(pool, yh, 300, hints); val = {v: o[v][0] for v in o}; [At.add(v, x) for v in o for x in o[v][2]]; say('start phi %.4f' % ph, 'upper %.4f' % (hi @ yh + sum(z[1] for z in o.values())), 'atoms', len(At.c), 'slowest', sorted(((round(q, 1), v) for v, q in tim.items()), reverse=True)[:8]); lam = None; null = 0; it = 0; store()
    while left() > 240 and it < a.iters:
        it += 1; n = len(At.c)
        if lam is None or len(lam) != n:
            l2 = np.zeros(n)
            if lam is not None: l2[:len(lam)] = lam
            else:
                for i, v in enumerate(At.v): l2[i] = 1 / At.v.count(v)
            lam = l2
        tm = time.time(); y, mv, lam, k, gp = master(At, yh, t, lam, lambda pv, yl: max(.002, .05 * (pv - ph))); y = np.round(y * 2**20) / 2**20; pred = mv - ph; tm = time.time() - tm
        te = time.time(); f, o = evaluate(pool, y, 200, hints); add = sum(At.add(v, x) for v in o for x in o[v][2]); te = time.time() - te; lam = np.r_[lam, np.zeros(add)]
        good = f - ph > .1 * pred; say('it', it, 'phi %.3f best %.3f model %.3f' % (f, max(f, ph), mv), 'SERIOUS' if good else 'null', 't %.4g' % t, 'atoms', n, '+%d' % add, 'fista', k, 'gap %.3g' % gp, 'master %.0fs eval %.0fs' % (tm, te), 'dy %.3g' % np.abs(y - yh).sum())
        if good:
            r = (f - ph) / max(pred, 1e-9); t *= 1.6 if r > .5 else 1.; null = 0
        else: null += 1; t *= .6 if f < ph - .5 * pred else (.85 if null > 3 else 1.)
        if f > ph: yh, ph = y, f; val = {v: o[v][0] for v in o}
        At.age = [0 if l > 1e-7 else g + 1 for l, g in zip(lam, At.age)]
        if it % 10 == 0:
            kp = np.array(At.age) < 25; kp[:0] = True; lam = lam[kp]; At.prune(kp); store()
        if pred < .02: say('converged'); break
    store(); say('BEST', ph)
