"""Large neighbourhood search on the aggregated model; improvements are lifted to the original columns and checked exactly."""
import sys, os, time, argparse, random, collections, multiprocessing as mp
import numpy as np, scipy.sparse as sp, highspy
import agg, lpm, check_primal
from fractions import Fraction as F
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--sub', type=float, default=240); a = ap.parse_args()
t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); dd = collections.defaultdict
A = agg.load(a.model); L = lpm.build(A); m = A.m
src = a.model.replace('.mps.gz', '.sol.gz'); src = 'prev/best.sol' if os.path.exists('prev/best.sol') else src; xo = check_primal.read_sol(m, src)
y = np.round(lpm.project(A, L, xo)); c = np.array(L.c, float); M = sp.csr_matrix((np.array(L.rv, float), (L.ri, L.rj)), shape=(len(L.rn), len(L.cn))); MC = M.tocsc()
lo, hi, lb, ub, it = (np.array(z, float) for z in (L.lo, L.hi, L.l, L.u, L.int)); print('start', c @ y, len(L.cn), flush=True)
free = [v for v in sorted(A.T) if not any(q[0] == v for q in A.preN)]; multi = {v for (v, k), o in A.optN.items() for P in o if len(A.slots(P)) > 1}; free = [v for v in free if v not in multi]
blk = dd(list); stu = dd(list); cs = dd(set); sts = dd(list); gof = dd(list)
for j, n in enumerate(L.cn):
    if n[0] in 'nwbd': blk[n[1]].append(j)
    elif n[0] in 'xa': stu[n[1], n[2]].append(j); 
for s, v in A.sv: cs[s].add(v); sts[v].append(s)
gc = {g: [L.cid['c', g]] + [L.cid['z', g, P] for P in A.gz[g]] for g in A.gz}
sg = {(s, A.gv[g]): g for g, mem in A.grp.items() for s, P in mem}
def hood(seed):
    r = random.Random(seed); S = set(); J = set(); mode = r.random()
    if mode < .75:
        vs = [r.choice(free)]
        while r.random() < .5 and len(vs) < 4: vs.append(r.choice(free))
    else: vs = []
    for v in vs: J.update(blk[v])
    lim = r.choice([1500, 3000, 6000]); pairs = set()
    for v in vs:
        for s in sts[v]: pairs.add((s, v))
    base = {s for s, v in pairs} or set(r.sample(sts[r.choice(list(sts))] , 1))
    extra = [(s, v) for s in base for v in cs[s]]; r.shuffle(extra); pairs.update(extra[:lim])
    if len(pairs) < lim:            # dense set of students on random courses to move seats around
        ws = r.sample(sorted(A.T), 6)
        ex = [(s, w) for v in ws for s in sts[v] for w in cs[s]]; r.shuffle(ex); pairs.update(ex[:lim - len(pairs)])
    for p in pairs:
        J.update(stu[p])
        if p in sg: J.update(gc[sg[p]])
    for s, v in pairs: J.update(j for j in blk[v] if L.cn[j][0] == 'd')
    return np.array(sorted(J))
def task(q):
    seed, y, tl = q; J = hood(seed); R = np.unique(MC[:, J].indices); z = y.copy(); z[J] = 0; f = M[R] @ z; B = M[R][:, J].tocsc()
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.setOptionValue('time_limit', tl); h.setOptionValue('mip_abs_gap', .5)
    lp = highspy.HighsLp(); lp.num_col_ = len(J); lp.num_row_ = len(R); lp.col_cost_ = c[J]; lp.col_lower_ = lb[J]; lp.col_upper_ = ub[J]; lp.row_lower_ = lo[R] - f; lp.row_upper_ = hi[R] - f
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = B.indptr; lp.a_matrix_.index_ = B.indices; lp.a_matrix_.value_ = B.data
    lp.integrality_ = [highspy.HighsVarType.kInteger if it[j] else highspy.HighsVarType.kContinuous for j in J]; h.passModel(lp)
    s0 = highspy.HighsSolution(); s0.col_value = list(y[J]); h.setSolution(s0); t = time.time(); h.run()
    v = np.round(np.array(h.getSolution().col_value)); ok = h.getInfo().primal_solution_status == 2
    return seed, J, v if ok else None, h.getInfo().mip_dual_bound - c[J] @ y[J], time.time() - t
def lift(y):
    x = [F(0)] * len(xo); changed = {v for v in free}
    for j, v in enumerate(xo):
        k, q = A.kind[j], A.key[j]
        if k in 'NYb' and q[0] not in changed: x[j] = v
    for n, val in zip(L.cn, y):
        if not val or n[0] in 'nwb' and (n[1] not in changed): continue
        i = int(val)
        if n[0] == 'x': x[A.xj[n[1:]]] = F(i)
        elif n[0] == 'a': x[A.aj[n[1:]]] = F(i)
        elif n[0] == 'c': x[m.cid['c_g-%d' % n[1]]] = F(i)
        elif n[0] == 'z': x[m.cid['Z_g-%d_per-%s' % n[1:]]] = F(i)
        elif n[0] == 'd': x[m.cid['d_v-%d_per-%s' % n[1:]]] = F(i)
    for v in changed:
        ks = sorted(A.T[v])
        for P in L.byP[v]:
            t = A.slots(P)[0]; rs = [r for r in L.wr[v, t] for _ in range(int(y[L.cid['w', v, t, r]]))]
            for r in rs: k = ks.pop(); x[A.Nj[v, k, P]] = F(1); x[A.Yj[v, k, t, r]] = F(1)
        for k in ks: x[m.cid['b#_tut-v-%d-%d' % (v, k)]] = F(1)
    return x
def save(y):
    x = lift(y); ob, bad = check_primal.check(m, x); print('%.0fs EXACT U' % (time.time() - t0), ob, 'violations', len(bad), bad[:2], flush=True)
    if bad: return
    with open('out/best.tmp', 'w') as f: f.write('=obj= %s\n' % ob + ''.join('%s %s\n' % (m.cname[j], v) for j, v in enumerate(x) if v))
    os.replace('out/best.tmp', 'out/best.sol')
save(y); seed = int(time.time()); k = 0; proved = 0; last = time.time()
with mp.Pool(4) as pool:
    jobs = []
    while left() > a.sub + 200:
        while len(jobs) < 4: seed += 1; jobs.append(pool.apply_async(task, ((seed, y, a.sub),)))
        time.sleep(1)
        for q in [q for q in jobs if q.ready()]:
            jobs.remove(q); sd, J, v, db, tt = q.get(); k += 1; proved += db > -1 + 1e-6
            if v is None: continue
            z = y.copy(); z[J] = v; act = M @ z; g = c @ z - c @ y
            if g <= 0 and (act >= lo - 1e-9).all() and (act <= hi + 1e-9).all() and (z >= lb).all() and (z <= ub).all():
                y = z
                if g < 0: print('%.0fs' % (time.time() - t0), 'gain', g, 'now', c @ y, flush=True); save(y)
        if time.time() - last > 1800: last = time.time(); print('%.0fs' % (time.time() - t0), 'tasks', k, 'proved local optimum', proved, 'U', c @ y, flush=True); save(y)
    pool.terminate()
print('tasks', k, 'proved', proved, 'U', c @ y)
