"""Lagrangian dual with two families of blocks:
 * student components (students linked by groups) with their complete schedules, absence and group costs, solved exactly;
 * courses whose tutorial counts are not fixed: counts, rooms and a copy of the assignments (no groups);
 * for courses with fixed counts only the choice of rooms is left; their slot capacities are priced.
Priced rows (all written as  A x <= h, multipliers y <= 0; equalities free):  slot capacity and minimum size of courses with fixed counts,
room rows, copies x(course) = x(component).  Column space: 0..n-1 the model, n..2n-1 the copies of the x columns in the courses."""
import sys, os, time, json, argparse, traceback, multiprocessing as mp, numpy as np, scipy.sparse as sp
import core, comps, fast, cluster
inf = float('inf')
def rnd(y): y = np.round(y * 2**20) / 2**20; y[np.abs(y) < 2e-6] = 0; return y
def closed(C, lb, ub): q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0; return lb, ub
def worker(conn, C, vs, lb, ub, maxref):
    try:
        D = {v: fast.FastCourse(C, v, lb, ub, False) for v in vs}
        while True:
            k, z = conn.recv(); out = {}
            if k == 'ev':
                for v, c in z.items(): t = time.time(); m, p = D[v].ev(c, maxref=maxref, tol=.005); out[v] = (m, [q for _, q in p], time.time() - t, len(D[v].leaves))
            elif k == 'box':
                lb, ub = z
                for v, K in D.items():
                    J = K.J
                    if (K.lb != lb[J]).any() or (K.ub != ub[J]).any(): K.setbox(lb[J], ub[J])
                    if not K.leaves: K.leaves = [fast.Leaf(K.n0, K.n1, np.zeros(len(K.D.ts)), np.zeros(len(K.D.P)))]
            elif k == 'nr':
                for v, (c, room) in z.items(): out.update(ranges(C, D[v], c, room))
            elif k == 'sb':
                for v, (c, L) in z.items():
                    K = D[v]; pi = {int(K.J[i]): p for p, i in enumerate(K.D.kn)}; b = K.leaves[0]
                    for j, q in L:
                        r = []; p = pi[j]
                        for lo, hi in ((K.n0[p], q), (q + 1, K.n1[p])): n0, n1 = K.n0.copy(), K.n1.copy(); n0[p] = lo; n1[p] = hi; l = fast.Leaf(n0, n1, b.mu, b.nu, .5); K.leaf(c, l, tol=.02, itmax=150); r.append(l.val)
                        out[j, q] = tuple(r)
            else: break
            conn.send(out)
    except Exception: conn.send(traceback.format_exc()); raise
def ranges(C, K, c, room):
    """count ranges of all points of value <= room"""
    b = K.leaves[0]; n0, n1 = K.n0.copy(), K.n1.copy(); out = {}
    def low(p, lo, hi):
        l0, l1 = n0.copy(), n1.copy(); l0[p] = lo; l1[p] = hi; T = K.leaves; K.leaves = [fast.Leaf(l0, l1, b.mu, b.nu, .5)]; r = [np.inf]
        for l in list(K.leaves): K.leaf(c, l, tol=.02, itmax=150, stop=room); r.append(l.val)
        K.leaves = T; return min(r)
    for p in np.flatnonzero(n0 < n1):
        x = int(np.clip(C.inc[K.J[K.D.kn[p]]], n0[p], n1[p])); a = e = x
        while a > n0[p] and low(p, n0[p], a - 1) <= room: a -= 1
        while e < n1[p] and low(p, e + 1, n1[p]) <= room: e += 1
        if a == e == x and low(p, x, x) > room: out[int(K.J[K.D.kn[p]])] = (1, 0); n0[p] = 1; n1[p] = 0; return out
        out[int(K.J[K.D.kn[p]])] = (a, e); n0[p], n1[p] = a, e
    return out
class Engine:
    def __init__(s, C, lb, ub, nw=None, maxref=12, lim=20000):
        s.C = C; s.K = comps.Comps(C, lim); s.nw = nw or os.cpu_count(); s.lb, s.ub = closed(C, lb.copy(), ub.copy()); k = C.typ == 'n'; s.free = sorted({int(v) for v in C.blk[k & (s.lb < s.ub)]}); s.fixed = [v for v in C.vs if v not in set(s.free)]
        ld = [0.] * s.nw; s.part = [[] for _ in ld]
        for v in sorted(s.free, key=lambda v: -len(C.cols[v])): i = int(np.argmin(ld)); s.part[i].append(v); ld[i] += len(C.cols[v]) ** 1.2
        s.p = []
        for vs in s.part: a, b = mp.Pipe(); q = mp.Process(target=worker, args=(b, C, vs, s.lb, s.ub, maxref), daemon=True); q.start(); s.p.append(a)
        s.rows(); s.tim = {}
    def rows(s):
        C = s.C; n = C.n; fx = set(s.fixed); ub = s.ub; isx = C.typ == 'x'; cost = C.cost.copy(); cost[C.typ == 'n'] += 0; nb = np.where((C.typ == 'n') & np.isin(C.blk, s.fixed), s.lb, 0); s.const = float(C.cost @ nb)
        I = [i for i, r in enumerate(C.rn) if r[0] == 'cap' and r[1] in fx]; Mc = C.M[I]; Q = [i for i, r in enumerate(C.rn) if r[0] == 'min' and r[1] in fx]; Mm = C.M[Q]; act = Mm @ nb; assert (C.lo[Q] == 0).all() and (C.lo[I] == 0).all(); keep = -act > 0; Q = [q for q, k in zip(Q, keep) if k]; Mm = C.M[Q]; act = act[keep]
        R = [i for i in np.flatnonzero(C.coup) if C.rn[i][0] == 'room']; s.EJ = np.flatnonzero(isx & np.isin(C.blk, s.free) & (ub > 0)); q = len(s.EJ); Z = lambda a: sp.csr_matrix((a, n)); X = sp.diags(isx.astype(float))
        s.A = sp.vstack([sp.hstack([-Mc, Z(len(I))]), sp.hstack([-(Mm @ X), Z(len(Q))]), sp.hstack([C.M[R], Z(len(R))]), sp.csr_matrix((np.r_[-np.ones(q), np.ones(q)], (np.r_[np.arange(q), np.arange(q)], np.r_[s.EJ, n + s.EJ])), shape=(q, 2 * n))]).tocsr(); s.AT = s.A.T.tocsr()
        s.hi = np.r_[np.zeros(len(I)), act, C.hi[R], np.zeros(q)]; s.ymin = np.r_[np.full(len(I), -inf), np.full(len(Q), -10.), np.full(len(R) + q, -inf)]; s.ymax = np.r_[np.zeros(len(I) + len(Q) + len(R)), np.full(q, inf)]; s.off = np.cumsum([0, len(I), len(Q), len(R), q]); s.key = [('cap',) + C.rn[i][1:] for i in I] + [('min',) + C.rn[i][1:] for i in Q] + [C.rn[i] for i in R]
        s.cost = np.r_[C.cost, np.zeros(n)]; cid = C.cid; s.wb = {}
        for v in s.fixed:
            by = {}
            for j in C.cols[v]:
                if C.cn[j][0] == 'w' and s.ub[j] > 0: by.setdefault(C.cn[j][2], []).append(j)
            need = {}
            for j in C.cols[v]:
                if C.cn[j][0] == 'n' and s.lb[j] > 0:
                    for t in C.slots[C.cn[j][2]]: need[t] = need.get(t, 0) + int(s.lb[j])
            s.wb[v] = [(np.array(by[t]), need[t]) for t in need]
            nt = sum(int(s.lb[j]) for j in C.cols[v] if C.cn[j][0] == 'n'); s.const += float(C.cost[cid['b', v]]) * (C.T[v] - nt); assert C.T[v] >= nt
        s.cJ = {v: C.cols[v] for v in s.free}; s.cX = {v: isx[C.cols[v]] for v in s.free}; s.cA = {v: np.isin(C.typ[C.cols[v]], ['a', 'c', 'm', 'z']) for v in s.free}
    def ask(s, k, z):
        for a, q in zip(s.p, z): a.send((k, q))
        out = {}
        for a in s.p:
            r = a.recv()
            if isinstance(r, str): raise RuntimeError(r)
            out.update(r)
        return out
    def ccost(s, rc, v): J = s.cJ[v]; c = rc[J].copy(); x = s.cX[v]; c[x] = rc[s.C.n + J[x]]; c[s.cA[v]] = 0; return c
    def ev(s, y, atoms=True):
        """value; block values; new atoms [(block, columns, values)]"""
        C, n = s.C, s.C.n; rc = s.cost - s.AT @ y
        for a, vs in zip(s.p, s.part): a.send(('ev', {v: s.ccost(rc, v) for v in vs}))
        t = time.time(); val, pick, ex = s.K.ev(rc[:n], s.ub); s.tk = time.time() - t; s.val = {}; at = []; tot = float(s.hi @ y) + s.const + float(val.sum()); s.kv = val; s.pick = pick; s.ex = ex
        for v, L in s.wb.items():
            m = 0.; col = []
            for J, q in L: c = rc[J] - 1e7 * (s.lb[J] > 0); o = np.argsort(c, kind='stable')[:q]; m += float(rc[J[o]].sum()); col.append(J[o]); assert len(o) == q
            tot += m; s.val['w', v] = m; col = np.concatenate(col) if col else np.zeros(0, int); at.append((('w', v), col, np.ones(len(col))))
        for a in s.p:
            r = a.recv()
            if isinstance(r, str): raise RuntimeError(r)
            for v, (m, P, tm, nl) in r.items():
                tot += m; s.val[v] = m; s.tim[v] = (round(tm, 1), nl)
                for x in P: q = np.flatnonzero((x > 1e-9) & ~s.cA[v]); J = s.cJ[v][q]; at.append((v, np.where(s.cX[v][q], n + J, J), x[q]))
        return tot, at
    def katoms(s, old=None, eps=1e-7):
        """schedules of components that are better than the bundle value old"""
        return [(('k', int(k)), *s.K.point(k, s.pick)) for k in range(s.K.nc) if s.ex[k] and (old is None or s.kv[k] < old[k] - eps)]
    def box(s, lb, ub):
        """tighter bounds; free courses stay blocks even if their counts become fixed"""
        s.lb, s.ub = closed(s.C, lb.copy(), ub.copy()); s.ask('box', [(s.lb, s.ub)] * s.nw)
    def close(s): [a.send(('end', None)) for a in s.p]
def start(E, f, tol=.02):
    """prices from a clique/copy price file (ascend format) or an r4 file"""
    C = E.C; z = np.load(f, allow_pickle=True); y = np.zeros(len(E.hi)); q0, q1, q2, q3, q4 = E.off
    if 'r4' in z.files:
        d = dict(zip(z['keys'].tolist(), z['vals'])); y[:q3] = [d.get('|'.join(map(str, k)), 0.) for k in E.key]; e = np.full(C.n, np.nan); e[z['ej']] = z['ev']; u = e[E.EJ]; assert not np.isnan(u).any(); y[q3:] = u; return y
    yy, U = cluster.load_y(C, f); rc = C.cost - C.M.T @ yy; y[q2:q3] = [yy[i] for i in np.flatnonzero(C.coup) if C.rn[i][0] == 'room']; full = np.zeros(C.n)
    for h, u in U.items(): rc[C.scols[h]] -= u
    pos = {k: i for i, k in enumerate(E.key)}
    for v in C.vs:
        F = fast.FastCourse(C, v, E.lb, E.ub); D = F.D; c = rc[C.cols[v]]
        if v in E.wb:
            l = F.leaves[0]; F.leaf(c, l, tol=tol)
            for t, m in zip(D.ts, l.mu): y[pos['cap', v, t]] = -m
            for P, m in zip(D.P, l.nu):
                if ('min', v, P) in pos: y[pos['min', v, P]] = -m
        else:
            F.ev(c); r = None
            for l in F.leaves: Q = np.where(F.xok & (l.n1 > 0), c[D.X], 1e6) + (D.PT @ l.mu - l.nu); m = np.minimum(Q.min(1), c[D.ka]); r = Q - m[:, None] if r is None else np.minimum(r, Q - m[:, None])
            l = F.leaves[0]; Q = np.where(F.xok & (l.n1 > 0), c[D.X], 1e6) + (D.PT @ l.mu - l.nu); mv = np.minimum(Q.min(1), c[D.ka]); k = D.X >= 0; cc = np.where(k, c[D.X], 0) - np.minimum(r, 600.) - mv[:, None]; full[C.cols[v][D.X[k]]] = -cc[k]
    y[q3:] = full[E.EJ]; return y
def save(f, E, y, **kw): q = E.off[3]; np.savez_compressed('out/tmp.npz', r4=1, keys=np.array(['|'.join(map(str, k)) for k in E.key]), vals=y[:q], ej=E.EJ.astype(np.int32), ev=y[q:], **kw); os.replace('out/tmp.npz', f)
class Bundle:
    def __init__(s, E): s.E = E; s.k = []; s.X = []; s.V = []; s.c = []; s.age = []; s.lam = np.zeros(0); s.seen = {}; s.G = None; s.rows = []
    def add(s, k, J, V):
        key = (k, J.tobytes(), np.round(V, 6).tobytes())
        if key in s.seen: return 0
        s.seen[key] = 1; s.k.append(k); s.X.append(J); s.V.append(V); s.c.append(float(s.E.cost[J] @ V)); s.age.append(0); s.lam = np.r_[s.lam, 0.]; return 1
    def prune(s, amax, amaxk):
        keep = [i for i in range(len(s.k)) if s.age[i] < (amaxk if isinstance(s.k[i], tuple) else amax)]; 
        for f in ('k', 'X', 'V', 'c', 'age'): setattr(s, f, [getattr(s, f)[i] for i in keep])
        s.lam = s.lam[keep]; s.G = s.G[[i for i in keep if i < s.G.shape[0]]] if s.G is not None else None; s.seen = {(k, J.tobytes(), np.round(V, 6).tobytes()): 1 for k, J, V in zip(s.k, s.X, s.V)}
    def mat(s):
        a = 0 if s.G is None else s.G.shape[0]
        if a < len(s.k):
            X = s.X[a:]; ptr = np.cumsum([0] + [len(j) for j in X]); N = sp.csr_matrix((np.concatenate(s.V[a:]), np.concatenate(X), ptr), shape=(len(X), 2 * s.E.C.n)); N = (N @ s.E.AT).tocsr(); s.G = N if a == 0 else sp.vstack([s.G, N]).tocsr()
        return s.G
    def solve(s, yh, T, tol, itmax=3000):
        """max over y of the bundle model minus 1/2 |y - yh|^2 / T (T: step per row)"""
        E = s.E; G = s.mat(); GT = G.T.tocsr(); keys = {}; vv = np.array([keys.setdefault(k, len(keys)) for k in s.k]); nb = len(keys); c = np.array(s.c); n = len(c); cnt = np.bincount(vv, minlength=nb); o = np.argsort(vv, kind='stable'); st = np.r_[0, np.cumsum(cnt)[:-1]]
        lam = s.lam.copy(); w = np.bincount(vv, lam, nb); lam = np.where(w[vv] > 1e-9, lam / np.maximum(w[vv], 1e-9), 1 / cnt[vv]); cla = [(b, o[st[b]:st[b] + cnt[b]]) for b in ()]; proj = Proj(vv, nb, cnt)
        z = np.random.default_rng(1).random(n); SG = sp.diags(np.sqrt(T))
        for _ in range(20): w = G @ (T * (GT @ z)); nr = np.linalg.norm(w); z = w / nr
        Lip = 1.05 * nr; mu = lam.copy(); th = 1.; hi, a, b = E.hi, E.ymin, E.ymax
        for it in range(itmax):
            if it % 25 == 0 or it == itmax - 1:
                yl = np.clip(yh + T * (hi - GT @ lam), a, b); q = c - G @ yl; mn = np.full(nb, np.inf); np.minimum.at(mn, vv, q); pv = hi @ yl + mn.sum(); D = lam @ q + hi @ yl
                if D - pv < tol(pv + E.const): break
            y = np.clip(yh + T * (hi - GT @ mu), a, b); new = proj(mu - (c - G @ y) / Lip); th2 = (1 + (1 + 4 * th * th) ** .5) / 2
            if (mu - new) @ (new - lam) > 0: th2 = 1.; mu = new
            else: mu = new + (th - 1) / th2 * (new - lam)
            lam, th = new, th2
        s.lam = lam; s.age = [0 if l > 1e-7 else g + 1 for l, g in zip(lam, s.age)]; kv = np.full(E.K.nc, np.inf)
        for k, i in keys.items():
            if isinstance(k, tuple) and k[0] == 'k': kv[k[1]] = mn[i]
        return yl, pv + E.const, it, D - pv, kv
    def primal(s): X = np.zeros(2 * s.E.C.n); [np.add.at(X, s.X[i], s.lam[i] * s.V[i]) for i in np.flatnonzero(s.lam > 1e-9)]; return X
class Proj:
    """projection on a product of simplices, blocks grouped by size"""
    def __init__(s, vv, nb, cnt):
        o = np.argsort(vv, kind='stable'); st = np.r_[0, np.cumsum(cnt)[:-1]]; s.g = []; s.n = len(vv); cl = np.where(cnt == 1, 1, 2 ** np.ceil(np.log2(np.maximum(cnt, 1))).astype(int))
        for q in np.unique(cl): b = np.flatnonzero(cl == q); idx = st[b][:, None] + np.arange(q)[None]; ok = np.arange(q)[None] < cnt[b][:, None]; s.g.append((q, np.where(ok, o[np.minimum(idx, len(o) - 1)], -1), ok))
    def __call__(s, L):
        out = np.empty(s.n)
        for q, idx, ok in s.g:
            if q == 1: out[idx[:, 0]] = 1.; continue
            P = np.where(ok, L[idx], -1e30); Z = -np.sort(-P, 1); v = Z > -1e29; cs = np.cumsum(np.where(v, Z, 0), 1) - 1; k = np.arange(1, q + 1); cond = (Z - cs / k > 0) & v; r = q - 1 - np.argmax(cond[:, ::-1], 1); th = cs[np.arange(len(r)), r] / (r + 1); W = np.maximum(P - th[:, None], 0); out[idx[ok]] = W[ok]
        return out
def seed(E, B):
    """the known solution as atoms, if it lies in the box"""
    C = E.C; x = C.inc
    if ((x < E.lb) | (x > E.ub)).any(): return
    pk = np.array([next((j for j in E.K.xcol[i] if x[j] > .5), -1) for i in range(len(E.K.sv))])
    for k in range(E.K.nc): B.add(('k', k), *E.K.point(k, pk))
    for v in E.free: J = E.cJ[v]; q = np.flatnonzero((x[J] > 0) & ~E.cA[v]); B.add(v, np.where(E.cX[v][q], C.n + J[q], J[q]), x[J[q]])
    for v in E.fixed: J = np.concatenate([a for a, _ in E.wb[v]] or [np.zeros(0, int)]); q = J[x[J] > 0]; B.add(('w', v), q, np.ones(len(q)))
def ascend(E, y, B, say, left, t=.05, tm=None, target=inf, stall=.01, store=None, every=1, amax=20, amaxk=8):
    """proximal bundle ascent; T = t on copies, tm on capacity/room prices"""
    q = E.off[3]; T0 = np.ones(len(E.hi)); T0[:q] = tm or 1.; ph, at = E.ev(y); [B.add(*z) for z in at]; [B.add(*z) for z in E.katoms()]; yh = y; val = dict(E.val); null = 0; t1 = time.time(); say('start %.4f' % ph, 'components %.1fs' % E.tk, 'slow', sorted(((a, v, l) for v, (a, l) in E.tim.items()), reverse=True)[:5]); it = 0
    while left() > 60:
        it += 1; tq = time.time(); y, mv, k, gp, kv = B.solve(yh, t * T0, lambda pv: max(.003, .03 * (pv - ph))); y = np.clip(rnd(y), E.ymin, E.ymax); tq = time.time() - tq; pred = mv - ph; te = time.time(); f, at = E.ev(y); te = time.time() - te; nn = sum(B.add(*z) for z in at) + sum(B.add(*z) for z in E.katoms(kv)); good = f - ph > .1 * pred
        if it <= 15 or it % 10 == 0 or good and it % every == 0: say('it', it, 'phi %.3f best %.3f model %.3f' % (f, max(f, ph), mv), 'S' if good else '-', 't %.3g' % t, 'atoms', len(B.k), 'new', nn, 'fista', k, 'gap %.2g' % gp, 'sec %.0f+%.0f (%.0f)' % (tq, te, E.tk))
        if good: t *= 1.6 if f - ph > .5 * pred else 1.; null = 0
        else:
            null += 1
            if null % 8 == 0: t *= .6
        if f > ph: yh, ph = y, f; val = dict(E.val)
        if it % 4 == 0: B.prune(amax, amaxk)
        if store and time.time() - t1 > 240: store(yh, ph, t); t1 = time.time()
        if ph >= target or pred < stall: break
    if store: store(yh, ph, t)
    return yh, ph, val, t
def shrink(E, y, val, L, cut):
    """tighten the counts of the free courses; returns number of changed bounds"""
    C = E.C; rc = E.cost - E.AT @ y; r = E.ask('nr', [{v: (E.ccost(rc, v), cut - L + val[v]) for v in vs if (E.lb[E.cJ[v]] < E.ub[E.cJ[v]])[C.typ[E.cJ[v]] == 'n'].any()} for vs in E.part]); lb, ub = E.lb.copy(), E.ub.copy(); ch = 0
    for j, (a, b) in r.items(): ch += (a > lb[j]) + (b < ub[j]); lb[j] = max(lb[j], a); ub[j] = min(ub[j], b)
    if ch: E.box(lb, ub)
    return int(ch)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float, default=9); ap.add_argument('--resume'); ap.add_argument('--start', default='best_b.npz'); ap.add_argument('--t', type=float, default=.05); ap.add_argument('--tm', type=float, default=1.); ap.add_argument('--fix', default=''); ap.add_argument('--cut', type=float, default=121063); ap.add_argument('--every', type=float, default=1500); ap.add_argument('--maxref', type=int, default=12); ap.add_argument('--t1', type=float, default=0)
    a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); os.makedirs('out', exist_ok=True)
    sys.path.insert(0, os.path.join(comps.HERE, '..', '..', 'tools')); C = core.slim(core.strengthen(core.get(a.model))); f = a.start
    if os.path.exists('prev/core.xz') and not os.path.exists('out/core.xz'): __import__('shutil').copy('prev/core.xz', 'out/core.xz')
    if os.path.exists('prev/r4.npz'): f = 'prev/r4.npz'
    elif os.path.exists('prev/best_y.npz'): f = 'prev/best_y.npz'
    elif not os.path.exists(f): f = os.path.join(comps.HERE, f)
    if os.path.exists(a.model): import mps; json.dump({'model_sha256': mps.sha256(a.model), 'cuts': [], 'tree': {'mult': {}}}, open('out/out.json', 'w'))      # placeholder so that follow-up runs start
    lb, ub = C.lb.copy(), C.ub.copy(); z = np.load(f, allow_pickle=True); k = np.flatnonzero(C.typ == 'n')
    if a.fix: q = np.isin(C.typ, list(a.fix)); lb[q] = ub[q] = C.inc[q]
    if 'n0' in z.files: lb[k] = np.maximum(lb[k], z['n0']); ub[k] = np.minimum(ub[k], z['n1'])
    if 'r4' in z.files: a.t = a.t1 or float(z['t'])
    E = Engine(C, lb, ub, maxref=a.maxref); say('free courses', len(E.free), 'rows', E.off.tolist(), 'parts', [[(v, len(C.cols[v])) for v in p][:6] for p in E.part]); y = np.clip(rnd(start(E, f)), E.ymin, E.ymax); say('prices ready')
    def store(y, ph, t): save('out/r4.npz', E, y, phi=ph, t=t, n0=E.lb[k], n1=E.ub[k]); X = B.primal(); q = np.flatnonzero(X > 1e-6); np.savez_compressed('out/primal4.npz', j=q.astype(np.int32), x=X[q].astype(np.float32)); json.dump({'best_float_bound': ph, 't': t}, open('out/progress.json', 'w'))
    B = Bundle(E); seed(E, B); t = a.t
    while left() > 120:
        end = time.time() + a.every; y, ph, val, t = ascend(E, y, B, say, lambda: min(left(), end - time.time() + 60), t, a.tm, target=a.cut + .02, store=store, stall=.003); say('BEST', ph, 'slow', sorted(((q, v, l) for v, (q, l) in E.tim.items()), reverse=True)[:6])
        if ph > a.cut or not E.free: break
        E.ev(y); ch = shrink(E, y, E.val, ph, a.cut + .01); m = (E.lb[k] < E.ub[k]); say('n bounds changed', ch, 'free n', int(m.sum()), 'courses', len(set(C.blk[k[m]].tolist())))
        if ch: C2 = [i for i in range(len(B.k)) if not ((B.V[i] > np.r_[E.ub, E.ub][B.X[i]] + 1e-9).any() or (B.V[i] < np.r_[E.lb, np.zeros(C.n)][B.X[i]] - 1e-9).any())]; B.age = [0 if i in set(C2) else 99 for i in range(len(B.k))] if 0 else [B.age[i] for i in range(len(B.k))]; bad = set(range(len(B.k))) - set(C2); [B.age.__setitem__(i, 10**6) for i in bad]; B.prune(10**5, 10**5)
    say('RESULT', ph); store(y, ph, t); E.close()
