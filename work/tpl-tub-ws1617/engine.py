"""Fast evaluation of the Lagrangian dual: persistent LPs per course, warm started; courses with free times keep a
partition of their time vectors (leaves), refined where the minimum is fractional."""
import time, numpy as np, scipy.sparse as sp, highspy, multiprocessing as mp, traceback
import core, blocks
inf = float('inf')

class Course:
    def __init__(s, C, v, lb, ub):
        s.v = v; J = C.cols[v]; s.B = B = blocks.Block(C, v); s.J = J; s.typ = B.typ; s.int = np.flatnonzero((B.typ == 'n') | (B.typ == 'w')); s.C = C; s.h = None; s.setbox(lb[J], ub[J])
    def setbox(s, lb, ub):
        B = s.B; s.lb, s.ub = lb.copy(), ub.copy(); s.free, need, R, lo, hi, bad = blocks.reduce(B.M, B.lo, B.hi, lb, ub); s.base = np.where(lb < ub, 0, lb); s.bad = bad; s.leaves = [(None, None, None)]    # (lb, ub, basis) on free int columns
        if bad: return
        s.need = need; pos = -np.ones(len(lb), int); pos[s.free] = np.arange(len(s.free)); s.pos = pos; s.h = blocks.passlp(R[need], np.zeros(len(s.free)), lo[need], hi[need], lb[s.free], ub[s.free]); s.h.setOptionValue('simplex_strategy', 1)
        lk = B.lk; s.lk = lk[(ub[lk[:, 0]] > 0) & (lb[lk[:, 1]] < 1)] if len(lk) else lk.reshape(-1, 2); s.on = np.zeros(len(s.lk), bool); s.act = []
        s.iv = np.array([j for j in s.int if pos[j] >= 0], int); s.ip = pos[s.iv].astype(np.int32); s.L0 = lb[s.iv].copy(); s.U0 = ub[s.iv].copy(); s.leaves = [(s.L0.copy(), s.U0.copy(), None)]; s.nr0 = len(need)
    def lp(s, l, u, bas):
        if len(s.ip): s.h.changeColsBounds(len(s.ip), s.ip, l, u)
        if bas is not None:
            nr = s.h.getNumRow()
            if len(bas.row_status) < nr: bas.row_status = list(bas.row_status) + [highspy.HighsBasisStatus.kBasic] * (nr - len(bas.row_status))
            s.h.setBasis(bas)
        while True:
            s.h.run(); st = str(s.h.getModelStatus())
            if 'kInfeasible' in st: return inf, None, None
            if 'kOptimal' not in st: s.h.clearSolver(); s.h.run(); st = str(s.h.getModelStatus())
            if 'kInfeasible' in st: return inf, None, None
            assert 'kOptimal' in st, (s.v, st); x = s.base.copy(); x[s.free] = np.array(s.h.getSolution().col_value)
            if not len(s.lk): break
            add = np.flatnonzero((x[s.lk[:, 0]] - x[s.lk[:, 1]] > 1e-6) & ~s.on)
            if not len(add): break
            for q in add:
                i, k = s.lk[q]; r = [(s.pos[i], -1.), (s.pos[k], 1.)]; b = 0.
                if s.pos[i] < 0: b += s.lb[i]
                if s.pos[k] < 0: b -= s.lb[k]
                r = [t for t in r if t[0] >= 0]; s.h.addRow(b, inf, len(r), np.array([t[0] for t in r], np.int32), np.array([t[1] for t in r])); s.act.append(q)
            s.on[add] = True
        return s.h.getInfo().objective_function_value + s.const, x, s.h.getBasis()
    def ev(s, c, tol=.01, maxref=12, near=1.):
        """lower bound and points (value, x) for costs c"""
        if s.bad: return inf, []
        s.h.setOptionValue('simplex_strategy', 4); big = len(s.J) > 50000; tol, maxref = (.25, 2) if big else (tol, maxref)
        s.const = float(c @ s.base); s.h.changeColsCost(len(s.free), np.arange(len(s.free), dtype=np.int32), c[s.free]); out = []
        for l, u, b in s.leaves:
            r = s.lp(l, u, b); 
            if r[1] is not None: out.append([r[0], l, u, r[2], r[1]])
        ref = 0; s.h.setOptionValue('simplex_strategy', 1)
        while out:
            out.sort(key=lambda z: z[0]); hit = None
            for q in range(len(out)):
                if out[q][0] > out[0][0] + tol: break
                x = out[q][4][s.iv]; f = np.abs(x - np.rint(x))
                if len(f) and f.max() > 1e-5: hit = q; break
            if hit is None or ref >= maxref: break
            val, l, u, b, xx = out.pop(hit); n = s.typ[s.iv] == 'n'; w = f * np.where(n, 10, 1) if f[n].max(initial=0) > 1e-5 else f; k = int(np.argmax(w)); fl = np.floor(x[k]); ref += 1
            for d in (0, 1):
                l2, u2 = l.copy(), u.copy()
                if d: l2[k] = fl + 1
                else: u2[k] = fl
                r = s.lp(l2, u2, b)
                if r[1] is not None: out.append([r[0], l2, u2, r[2], r[1]])
        s.leaves = [(z[1], z[2], z[3]) for z in out]
        if not out: s.bad = True; return inf, []
        m = out[0][0]; pts = [(z[0], z[4]) for z in out[:6] if z[0] <= m + near]
        if len(s.leaves) > 150: s.leaves = [(s.L0.copy(), s.U0.copy(), None)]
        return m, pts

class Student:
    """exact minimum of u.x over conflict-free assignments (at most one option per course)"""
    def __init__(s, C, st, rows, ub):
        s.J = C.scols[st]; pos = {j: i for i, j in enumerate(s.J)}; n = len(s.J); s.adj = [0] * n
        for i in rows:
            K = [pos[j] for j in C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]]]; m = sum(1 << k for k in K)
            for k in K: s.adj[k] |= m
        G = {}
        for i, j in enumerate(s.J): G.setdefault(C.cn[j][2], []).append(i)
        s.G = list(G.values()); s.setub(ub); s.h = None; s.rows = [[pos[j] for j in C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]]] for i in rows] + s.G
        for g in s.G:
            m = sum(1 << k for k in g)
            for k in g: s.adj[k] |= m
    def setub(s, ub): s.ok = ub[s.J] > 0
    def ev(s, u, lim=1500):
        """u in any exactly comparable numbers; returns (min, chosen option indices)"""
        gs = []
        for g in s.G:
            o = sorted((u[k], k) for k in g if s.ok[k] and u[k] < 0)
            if o: gs.append(o)
        gs.sort(key=lambda o: o[0][0]); n = len(gs); suf = [0] * (n + 1)
        for i in range(n - 1, -1, -1): suf[i] = suf[i + 1] + gs[i][0][0]
        best = [0, ()]; cnt = [0]
        def rec(i, val, ban, ch):
            cnt[0] += 1
            if val < best[0]: best[0] = val; best[1] = ch
            if i == n or val + suf[i] >= best[0] or cnt[0] > lim: return
            for c, k in gs[i]:
                if val + c + suf[i + 1] >= best[0]: break
                if not ban >> k & 1: rec(i + 1, val + c, ban | s.adj[k], ch + (k,))
            if val + suf[i + 1] < best[0]: rec(i + 1, val, ban, ch)
        rec(0, 0, 0, ())
        if cnt[0] <= lim: return best[0], best[1]
        n = len(s.J); M = sp.csr_matrix((np.ones(sum(map(len, s.rows))), (np.repeat(np.arange(len(s.rows)), [len(r) for r in s.rows]), np.concatenate(s.rows))), shape=(len(s.rows), n))
        h = blocks.passlp(M, np.array(u, float), np.full(len(s.rows), -inf), np.ones(len(s.rows)), np.zeros(n), s.ok.astype(float), np.ones(n, bool), mip_rel_gap=0., mip_abs_gap=1e-7); h.run(); I = h.getInfo()
        return min(I.mip_dual_bound, 0.), tuple(int(k) for k in np.flatnonzero(np.array(h.getSolution().col_value) > .5))

def redcost(K):
    """reduced costs at the best leaf of the last evaluation (columns removed from the LP get 0, removed a columns 1000)"""
    l, u, b = K.leaves[0]; K.lp(l, u, b); r = np.zeros(len(K.J)); r[K.typ == 'a'] = 1000.; r[K.free] = np.array(K.h.getSolution().col_dual); return r

def worker(conn, C, vs, lb, ub):
    try:
        D = {v: Course(C, v, lb, ub) for v in vs}; H = {}
        while True:
            k, z = conn.recv()
            if k == 'ev':
                out = {}
                for v in vs: t = time.time(); m, p = D[v].ev(z[v]); out[v] = (m, p, time.time() - t, len(D[v].leaves))
                conn.send(out)
            elif k == 'rc': conn.send({v: redcost(D[v]) for v in vs})
            elif k == 'st':            # exact student values: {student: u}
                out = {}
                for st, u in z.items():
                    if st not in H: H[st] = Student(C, st, C.srows.get(st, ()), ub)
                    m, ch = H[st].ev([float(q) for q in u]); out[st] = (m, ch)
                conn.send(out)
            elif k == 'box': 
                ub = ub.copy()
                for v, (l, u) in z.items(): ub[C.cols[v]] = u
                for h in H.values(): h.setub(ub)
                for v, (l, u) in z.items():
                    if v in D and ((D[v].lb != l).any() or (D[v].ub != u).any()): D[v].setbox(l, u)
                conn.send(1)
            else: break
    except Exception: conn.send(traceback.format_exc()); raise

class Engine:
    """Coupling: room rows and cliques of ordinary students (multipliers <= 0); for hard students x_course = x_student (free multipliers)."""
    def __init__(s, C, lb, ub, nw=4, hard=()):
        s.C = C; s.J = C.cols; load = [0.] * nw; s.part = [[] for _ in range(nw)]; s.nw = nw; s.hard = []
        for v in sorted(C.vs, key=lambda v: -w8(C, v)): i = int(np.argmin(load)); s.part[i].append(v); load[i] += w8(C, v)
        s.p = []
        for vs in s.part: a, b = mp.Pipe(); q = mp.Process(target=worker, args=(b, C, vs, lb, ub), daemon=True); q.start(); s.p.append(a)
        s.tim = {}; s.nl = {}; s.setup(list(hard))
    def setup(s, hard):
        """(re)build the coupling system for a list of hard students"""
        C = s.C; s.hard = sorted(hard); hs = set(s.hard); s.R = np.array([i for i in np.flatnonzero(C.coup) if not (C.rn[i][0] == 'clq' and C.rn[i][1] in hs)], int)
        s.EJ = np.concatenate([C.scols[h] for h in s.hard]).astype(int) if s.hard else np.zeros(0, int); q = len(s.EJ); s.nR = len(s.R); s.ep = {}; k = s.nR
        for h in s.hard: s.ep[h] = (k, k + len(C.scols[h])); k += len(C.scols[h])
        s.A = sp.vstack([C.M[s.R], sp.csr_matrix((np.ones(q), (np.arange(q), s.EJ)), shape=(q, C.n))]).tocsr(); s.AT = s.A.T.tocsr(); s.hi = np.r_[C.hi[s.R], np.zeros(q)]; s.ymax = np.r_[np.zeros(s.nR), np.full(q, inf)]
    def ask(s, k, z):
        for a, q in zip(s.p, z): a.send((k, q))
        out = {}
        for a in s.p:
            r = a.recv()
            if isinstance(r, str): raise RuntimeError(r)
            if isinstance(r, dict): out.update(r)
        return out
    def students(s, U):
        ks = sorted(U); return s.ask('st', [{h: U[h] for h in ks[i::s.nw]} for i in range(s.nw)])
    def ev(s, y):
        """value and points; key v = course (value, [(value, x)]), key ('s', h) = hard student (value, [(value, chosen columns)])"""
        rc = s.C.cost - s.AT @ y; out = {}
        for v, (m, p, t, nl) in s.ask('ev', [{v: rc[s.C.cols[v]] for v in vs} for vs in s.part]).items(): out[v] = (m, p); s.tim[v] = t; s.nl[v] = nl
        if s.hard:
            for h, (m, ch) in s.students({h: y[s.ep[h][0]:s.ep[h][1]] for h in s.hard}).items(): out['s', h] = (m, [(m, ch)])
        return float(s.hi @ y) + sum(o[0] for o in out.values()), out
    def price(s, y):
        """cost seen by each ordinary student: clique prices plus the reduced costs left over in the course problems at y
        (call right after ev(y)); unassigned = 0.  Second value: what the clique prices alone give in this normalisation."""
        C = s.C; full = np.zeros(C.m); full[s.R] = y[:s.nR]; rf = np.zeros(C.n); U = {}; val = {}; hs = set(s.hard)
        for v, r in s.ask('rc', [None] * s.nw).items(): rf[C.cols[v]] = r
        w = rf + C.M[s.R].T @ y[:s.nR]
        for h, rows in C.srows.items():
            if h in hs: continue
            K = np.array(C.scols[h]); vs = [C.cn[j][2] for j in K]; ra = {v: max(rf[C.cid['a', h, v]], 0.) for v in set(vs)}; U[h] = w[K] - np.array([ra[v] for v in vs]) ; val[h] = full[rows].sum() - sum(ra.values())
        return U, val
    def exact(s, y):
        """students whose integer minimum exceeds the clique bound: {h: gain}, {h: u}"""
        U, val = s.price(y); o = s.students(U); g = {h: o[h][0] - val[h] for h in o if o[h][0] - val[h] > 1e-6}; return g, {h: U[h] for h in g}
    def harden(s, y, new):
        """move students (h -> u) to the hard set; returns the new multiplier vector"""
        full = np.zeros(s.C.m); full[s.R] = y[:s.nR]; u = {h: y[a:b].copy() for h, (a, b) in s.ep.items()}; u.update(new)
        s.setup(s.hard + list(new)); z = np.zeros(len(s.hi)); z[:s.nR] = full[s.R]
        for h, (a, b) in s.ep.items(): z[a:b] = u[h]
        return z
    def box(s, lb, ub):
        z = {v: (lb[J], ub[J]) for v, J in s.C.cols.items()}; s.ask('box', [z] * s.nw)
    def close(s):
        for a in s.p: a.send(('end', None))
def w8(C, v):
    n = len(C.cols[v]); f = ((C.typ[C.cols[v]] == 'n') & (C.lb[C.cols[v]] < C.ub[C.cols[v]])).sum(); return n ** 1.2 * (1 + (f > 5) * 3)
