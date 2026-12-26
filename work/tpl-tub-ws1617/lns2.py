"""Neighbourhood search on the strengthened aggregated model: whole clusters of courses that share students are freed together."""
import sys, os, time, json, argparse, random, collections, multiprocessing as mp, numpy as np, scipy.sparse as sp, highspy
import core, blocks
SIZES = [40000, 80000, 140000]
inf = float('inf'); dd = collections.defaultdict
def derive(C, x):
    """complete a point from x, n, w: a, z, m, c, d, b"""
    z = np.zeros(C.n); k = np.isin(C.typ, ['x', 'n', 'w']); z[k] = np.round(x[k]); on = {}
    for j in np.flatnonzero((C.typ == 'x') & (z > .5)): on[C.cn[j][1], C.cn[j][2]] = C.cn[j][3]
    for j in np.flatnonzero(C.typ == 'a'): z[j] = (C.cn[j][1], C.cn[j][2]) not in on
    for g, ms in C.mem.items():
        P = {on.get((s, C.gv[g])) for s in ms}; Q = P - {None}
        for p in Q: z[C.cid['z', g, p]] = 1 if C.ub[C.cid['z', g, p]] > 0 else 0
        if len(P) == 1 and Q and ('m', g, next(iter(P))) in C.cid: z[C.cid['m', g, next(iter(P))]] = 1
        z[C.cid['c', g]] = max(len(Q) - 1, 1 if None in P else 0)
    cnt = collections.Counter((v, P) for (s, v), P in on.items())
    for i, r in enumerate(C.rn):
        if r[0] == 'min':
            v, P = r[1], r[2]; J = C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]]; a = C.M.data[C.M.indptr[i]:C.M.indptr[i + 1]]; q = [(j, t) for j, t in zip(J, a) if C.typ[j] == 'n']; z[C.cid['d', v, P]] = max(0, C.lo[i] - cnt[v, P] - sum(t * z[j] for j, t in q))
    for v in C.vs: J = C.cols[v]; z[C.cid['b', v]] = C.T[v] - z[J[C.typ[J] == 'n']].sum()
    return z
def feasible(C, z): act = C.M @ z; return (act >= C.lo - 1e-6).all() and (act <= C.hi + 1e-6).all() and (z >= C.lb - 1e-9).all() and (z <= C.ub + 1e-9).all()
def setup(C):
    C.mem = dd(set)
    for r in C.rn:
        if r[0] == 'gm': C.mem[r[1]].add(r[2])
    C.gof = {(s, C.gv[g]): g for g, ms in C.mem.items() for s in ms}; C.gc = dd(list); C.pc = dd(list); C.bc = dd(list); C.sv = dd(set); C.vs_s = dd(set)
    for j, n in enumerate(C.cn):
        if n[0] in 'czm': C.gc[n[1]].append(j)
        elif n[0] in 'xa': C.pc[n[1], n[2]].append(j); C.sv[n[2]].add(n[1]); C.vs_s[n[1]].add(n[2])
        else: C.bc[n[1]].append(j)
    C.ov = {v: collections.Counter(w for s in C.sv[v] for w in C.vs_s[s] if w != v) for v in C.vs}; C.MC = C.M.tocsc(); C.big = {v for v in C.vs if len(C.sv[v]) > 1500}
def hood(C, seed, wt):
    r = random.Random(seed); lim = r.choice(SIZES); vs = [v for v in C.vs if v not in C.big]; V = [r.choices(vs, [wt.get(v, 0) + .1 for v in vs])[0]]; sz = lambda ps: sum(len(C.pc[p]) for p in ps); pairs = {(s, V[0]) for s in C.sv[V[0]]}; n = sz(pairs)
    while n < lim:
        c = collections.Counter()
        for v in V:
            for w, k in C.ov[v].items():
                if w not in V and w not in C.big: c[w] += k / (30 + len(C.sv[w])) ** .5
        if not c: break
        w = r.choices(list(c), [q ** 1.5 for q in c.values()])[0]; q = {(s, w) for s in C.sv[w]}; k = sz(q)
        if n + k > 1.3 * lim: break
        V.append(w); pairs |= q; n += k
    if r.random() < .6:       # other courses of the same students
        ex = [(s, w) for s in {s for s, v in pairs} for w in C.vs_s[s] if (s, w) not in pairs]; r.shuffle(ex)
        for p in ex:
            if n > 1.5 * lim: break
            pairs.add(p); n += len(C.pc[p])
    J = set()
    for v in V: J.update(C.bc[v])
    for p in pairs:
        J.update(C.pc[p]); J.update(C.gc[C.gof[p]] if p in C.gof else ())
    for v in {v for s, v in pairs}: J.update(j for j in C.bc[v] if C.typ[j] == 'd')
    return V, np.array(sorted(J))
def task(q):
    seed, y, wt, tl = q; V, J = hood(C, seed, wt); t = time.time(); lb, ub = y.copy(), y.copy(); lb[J] = C.lb[J]; ub[J] = C.ub[J]; f = np.zeros(C.n, bool); f[J] = True; R = np.unique(C.MC[:, J].indices)
    L = C.links[(C.typ[C.links[:, 0]] == 'x') & f[C.links[:, 0]]]; L = L[(ub[L[:, 0]] > 0) & (lb[L[:, 1]] < 1)]; z = L[ub[L[:, 1]] == 0, 0]; ub[z] = 0; L = L[ub[L[:, 1]] > 0]; k = len(L); M = C.M[R]; lo, hi = C.lo[R], C.hi[R]
    if k: M = sp.vstack([M, sp.csr_matrix((np.r_[-np.ones(k), np.ones(k)], (np.r_[np.arange(k), np.arange(k)], np.r_[L[:, 0], L[:, 1]])), shape=(k, C.n))]).tocsr(); lo = np.r_[lo, np.zeros(k)]; hi = np.r_[hi, np.full(k, inf)]
    fr, need, A, lo, hi, bad = blocks.reduce(M, lo, hi, lb, ub)
    if bad or not len(fr): return seed, V, len(J), None, 0, 0
    h = blocks.passlp(A[need], C.cost[fr], lo[need], hi[need], lb[fr], ub[fr], C.isint[fr], time_limit=float(tl), mip_rel_gap=0., mip_abs_gap=.99); s = highspy.HighsSolution(); s.col_value = [float(t) for t in y[fr]]; h.setSolution(s); h.run(); I = h.getInfo(); c0 = float(C.cost[fr] @ y[fr])
    if I.primal_solution_status != 2: return seed, V, len(fr), None, I.mip_dual_bound - c0, time.time() - t
    x = y.copy(); x[fr] = np.array(h.getSolution().col_value); return seed, V, len(fr), x, I.mip_dual_bound - c0, time.time() - t
def lift(path, C, y, f):
    """write the original solution"""
    import agg, check_primal; from fractions import Fraction as F
    A = agg.load(path); m = A.m; xo = check_primal.read_sol(m, path.replace('.mps.gz', '.sol.gz')); inc = C.inc; ch = {v for v in C.vs if any(y[j] != inc[j] for j in C.bc[v] if C.typ[j] in 'nw')}; x = [F(0)] * len(xo); on = {(C.cn[j][1], C.cn[j][2]): C.cn[j][3] for j in np.flatnonzero((C.typ == 'x') & (y > .5))}
    for j, v in enumerate(xo):
        if A.kind[j] in 'NYb' and A.key[j][0] not in ch: x[j] = v
    for j in np.flatnonzero(y):
        n = C.cn[j]
        if n[0] == 'x': x[A.xj[n[1:]]] = F(1)
        elif n[0] == 'a': x[A.aj[n[1:]]] = F(1)
        elif n[0] == 'c': x[m.cid['c_g-%d' % n[1]]] = F(int(y[j]))
        elif n[0] == 'd': x[m.cid['d_v-%d_per-%s' % n[1:]]] = F(int(y[j]))
    for g, ms in C.mem.items():
        for P in {on.get((s, C.gv[g])) for s in ms} - {None}: x[m.cid['Z_g-%d_per-%s' % (g, P)]] = F(1)
    for v in ch:
        ks = sorted(A.T[v])
        for j in C.bc[v]:
            if C.typ[j] == 'n' and y[j] > 0:
                P = C.cn[j][2]; S = A.slots(P); rs = {t: [C.cn[i][3] for i in C.bc[v] if C.typ[i] == 'w' and C.cn[i][2] == t for _ in range(int(y[i]))] for t in S}
                for q in range(int(y[j])):
                    k = ks.pop(); x[A.Nj[v, k, P]] = F(1)
                    for t in S: x[A.Yj[v, k, t, rs[t].pop()]] = F(1)
        for k in ks: x[m.cid['b#_tut-v-%d-%d' % (v, k)]] = F(1)
    ob, bad = check_primal.check(m, x); print('EXACT U', ob, 'violations', len(bad), bad[:3], flush=True)
    if not bad:
        with open(f, 'w') as g: g.write('=obj= %s\n' % ob + ''.join('%s %s\n' % (m.cname[j], v) for j, v in enumerate(x) if v))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--sub', type=float, default=900); ap.add_argument('--seed', type=int, default=1); a = ap.parse_args(); t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); os.makedirs('out', exist_ok=True)
    say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True); C = core.slim(core.strengthen(core.get(a.model))); setup(C); y = derive(C, C.inc); assert feasible(C, y) and C.cost @ y == C.U, (C.cost @ y, C.U)
    wt = {161: 3, 152: 1.9, 176: 1.5, 159: 1, 156: .9, 165: .9, 134: .8, 133: .8, 185: .7, 166: .6, 120: .6, 177: .5, 206: .5, 180: .4, 174: .4, 196: .4, 187: .4, 195: .4, 153: .3, 169: .3, 135: .2, 136: .2}; seed = a.seed * 10000; k = pr = 0; pool = mp.Pool(4); jobs = []; u0 = C.U
    if left() < 0: lift(a.model, C, y, 'out/best.sol'); sys.exit()
    lift(a.model, C, y, 'out/test.sol')
    while left() > a.sub + 400 or (jobs and left() > 300):
        while len(jobs) < 4 and left() > a.sub + 400: seed += 1; jobs.append(pool.apply_async(task, ((seed, y, wt, a.sub),)))
        time.sleep(1)
        for q in [q for q in jobs if q.ready()]:
            jobs.remove(q); sd, V, n, x, db, tt = q.get(); k += 1; pr += db > -1 + 1e-6; say('task', sd, V, 'cols', n, 'dual %.2f' % db, '%.0fs' % tt)
            if x is None: continue
            z = np.where(x != C.inc, x, y) if 0 else x; z = derive(C, z); g = C.cost @ z - C.cost @ y
            if g <= 0 and feasible(C, z):
                y = z
                if g < 0: say('GAIN', g, 'now', C.cost @ y); np.savez_compressed('out/best_agg.npz', y=y); lift(a.model, C, y, 'out/best.sol')
    say('tasks', k, 'proved', pr, 'U', C.cost @ y); pool.terminate()
