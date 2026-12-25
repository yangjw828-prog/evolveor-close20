"""Turn a pool of covers into an exactly checkable certificate that the optimum is >= T+1.

1. every cover used gets exact row multipliers on the original MPS (one Chvatal-Gomory cut per cover);
2. zero-half cuts of covers strengthen the covering LP;
3. branch and bound on the covering LP. A column e whose covers are a subset of the covers of f is
   represented by f: branch on the sum over the group {f}+dominated columns, which keeps leaf duals valid.
"""
import argparse, json, gzip, time, math, os, random, multiprocessing as mp
from core import *

def core_rows(sets):
    """reductions keeping indices of the original covers and a representative for dropped columns"""
    S = {i: frozenset(q) for i, q in enumerate(sets)}; rep = {}
    while True:
        keep = {}; occ = collections.defaultdict(list); seen = set()
        for i in sorted(S, key=lambda i: (len(S[i]), i)):
            s = S[i]
            if s in seen or any(keep[r] <= s for e in s for r in occ[e]): continue
            seen.add(s); keep[i] = s
            for e in s: occ[e].append(i)
        S = keep; cols = {e: set(r) for e, r in occ.items() if r}; dead = {}
        for e in sorted(cols, key=lambda e: (len(cols[e]), e)):
            for f in S[next(iter(cols[e]))]:
                if f != e and f not in dead and cols[e] <= cols[f] and (len(cols[e]) < len(cols[f]) or e > f): dead[e] = f; break
        if not dead: break
        rep.update(dead); S = {i: s - set(dead) for i, s in S.items()}
    def r(e):
        while e in rep: e = rep[e]
        return e
    return S, {e: r(e) for e in rep}

class LP:
    """min sum x over reps, rows a x >= b, x >= 0 with node bounds"""
    def __init__(s, cols, rows):
        s.cols = cols; s.ix = {e: i for i, e in enumerate(cols)}; n = len(cols); s.n = n; s.rows = []; s.h = highspy.Highs()
        s.h.setOptionValue('output_flag', False); s.h.setOptionValue('threads', 1); s.h.setOptionValue('presolve', 'off'); s.h.setOptionValue('dual_feasibility_tolerance', 1e-9); s.h.setOptionValue('primal_feasibility_tolerance', 1e-9)
        s.h.addVars(n, np.zeros(n), np.full(n, inf)); s.l = np.zeros(n); s.up = np.full(n, inf)
        for i in range(n): s.h.changeColCost(i, 1.0)
        for r in rows: s.add(*r)
    def add(s, name, co, b):
        i = sorted(co); s.rows.append((name, co, b)); s.h.addRow(float(b), inf, len(i), np.array([s.ix[e] for e in i], np.int32), np.array([float(co[e]) for e in i]))
    def solve(s, box, itlim=None):
        l = np.zeros(s.n); up = np.full(s.n, inf)
        for i, (a, b) in box.items(): l[i] = a; up[i] = b
        d = np.flatnonzero((l != s.l) | (up != s.up))
        if len(d): s.h.changeColsBounds(len(d), d.astype(np.int32), l[d], up[d]); s.l = l; s.up = up
        s.h.setOptionValue('simplex_iteration_limit', itlim or 2147483647); s.h.run(); st = s.h.getModelStatus(); S = highspy.HighsModelStatus
        if st == S.kInfeasible: return math.inf, None, None, None
        if st not in (S.kOptimal, S.kIterationLimit): s.h.clearSolver(); s.h.run(); st = s.h.getModelStatus()
        if st == S.kInfeasible: return math.inf, None, None, None
        q = s.h.getSolution(); y = np.array(q.row_dual); return s.h.getInfo().objective_function_value, np.array(q.col_value), y, np.array(q.col_dual)

def zero_half(lp, x, done, want=60):
    """0-1/2 cuts by elimination mod 2 on the tight rows; returns {row index set} lists"""
    R = lp.rows; act = [float(b) and sum(v * x[lp.ix[e]] for e, v in co.items()) - float(b) for _, co, b in R]; cand = [i for i in range(len(R)) if act[i] < 0.99]
    fr = [j for j in range(lp.n) if x[j] > 1e-7]; pos = {j: k for k, j in enumerate(fr)}; M = np.zeros((len(cand), len(fr)), bool); sl = np.array([max(act[i], 0) for i in cand]); rh = np.array([int(R[i][2]) & 1 for i in cand], bool)
    for r, i in enumerate(cand):
        for e, v in R[i][1].items():
            j = lp.ix[e]
            if j in pos and int(v) & 1: M[r, pos[j]] = True
    comb = [{i} for i in cand]; xf = np.array([x[j] for j in fr]); out = {}; alive = np.ones(len(cand), bool)
    def collect():
        v = sl + M @ xf
        for r in np.flatnonzero((v < 0.98) & rh & alive):
            k = frozenset(comb[r])
            if len(k) > 1: out.setdefault(k, float(v[r]))
    order = np.argsort(-xf + 1e-3 * np.random.rand(len(xf)))
    for j in order:
        rows = np.flatnonzero(M[:, j] & alive)
        if not len(rows): continue
        p = rows[np.argmin(sl[rows] + 1e-6 * np.random.rand(len(rows)))]
        for r in rows:
            if r != p: M[r] ^= M[p]; rh[r] ^= rh[p]; sl[r] += sl[p]; comb[r] = comb[r] ^ comb[p]
        alive &= sl < 0.99; alive[p] = False; collect()
        if len(out) > 40 * want: break
    return sorted(out, key=lambda k: out[k])[:want]

def half_cut(lp, idx):
    co = collections.Counter(); b = 0
    for i in idx:
        _, c, r = lp.rows[i]; b += r
        for e, v in c.items(): co[e] += v
    return {e: (v + 1) // 2 for e, v in co.items() if v}, (b + 1) // 2

def rr(v): return F(round(v * 2**20), 2**20)

class Search:
    def __init__(s, cols, rows, T): s.lp = LP(cols, rows); s.T = T; s.eps = 2e-3; s.nodes = 0
    def done(s, b): return b > s.T + s.eps
    def leaf(s, y, path):
        """path: [(col, dir, floor)]; multipliers on cuts and on branching rows"""
        mu = {}; agg = np.zeros(s.lp.n)
        for i in np.flatnonzero(y > 1e-7):
            v = rr(float(y[i])); 
            if v:
                name, co, _ = s.lp.rows[i]; mu[name] = str(v)
                for e, a in co.items(): agg[s.lp.ix[e]] += float(v) * float(a)
        for d, (j, dr, k) in enumerate(path):
            q = rr(1 - agg[j])
            if dr == 'R' and q > 0: mu['@%d' % d] = str(q); agg[j] += float(q)
            if dr == 'L' and q < 0: mu['@%d' % d] = str(q); agg[j] += float(q)
        return {'mult': mu}
    def box(s, path):
        b = {}
        for j, dr, k in path:
            l, u = b.get(j, (0.0, inf)); b[j] = (l, min(u, k)) if dr == 'L' else (max(l, k + 1), u)
        return b
    def branch(s, path, x, ob, ncand=8):
        """strong branching. returns (j, k, resL, resR)"""
        f = x - np.floor(x + 1e-7); c = [int(j) for j in np.argsort(np.abs(f - 0.5)) if f[j] > 1e-5 and f[j] < 1 - 1e-5]; best = None
        c.sort(key=lambda j: -min(f[j], 1 - f[j]) * (1 + 0.05 * s.cnt[j])); B = s.box(path)
        for t, j in enumerate(c[:ncand]):
            k = int(math.floor(x[j] + 1e-7)); r = []
            for p in ((j, 'L', k), (j, 'R', k)):
                l, u = B.get(j, (0.0, inf)); nb = dict(B); nb[j] = (l, min(u, k)) if p[1] == 'L' else (max(l, k + 1), u)
                r.append(s.lp.solve(nb)) ; s.nodes += 1
            a, b = (min(q[0], s.T + 1) - ob for q in r); sc = max(a, 1e-4) * max(b, 1e-4) + (1e3 if s.done(r[0][0]) or s.done(r[1][0]) else 0) + (1e4 if s.done(r[0][0]) and s.done(r[1][0]) else 0)
            if best is None or sc > best[0]: best = (sc, j, k, r)
            if sc > 1e3: break
        return best
    @property
    def cnt(s):
        if not hasattr(s, '_c'):
            s._c = np.zeros(s.lp.n)
            for _, co, _ in s.lp.rows:
                for e in co: s._c[s.lp.ix[e]] += 1
        return s._c
    def dfs(s, path, limit=math.inf, tlim=math.inf):
        """returns tree (nested dict with rep column names) or raises Found(x)"""
        res = s.lp.solve(s.box(path)); root = {}; st = [(root, path, res)]; leaves = 0; t0 = time.time(); opened = []
        while st:
            nd, p, (ob, x, y, _) = st.pop()
            if s.done(ob):
                if y is None: raise RuntimeError('covering LP infeasible')
                nd.update(s.leaf(y, p)); leaves += 1; continue
            if leaves + len(st) >= limit or time.time() - t0 > tlim: opened.append((nd, p, ob)); continue
            b = s.branch(p, x, ob)
            if b is None: raise Found([s.lp.cols[j] for j in range(s.lp.n) if x[j] > 0.5], ob)
            _, j, k, r = b; nd.update({'expr': s.lp.cols[j], 'floor': k, 'left': {}, 'right': {}})
            st += [(nd['left'], p + [(j, 'L', k)], r[0]), (nd['right'], p + [(j, 'R', k)], r[1])]
        return root, leaves, opened

class Found(Exception): pass
SS = {}
def sub(a):
    cols, rows, T, path, tlim = a
    if 's' not in SS: SS['s'] = Search(cols, rows, T)
    t = time.time()
    try: tree, lv, op = SS['s'].dfs(path, tlim=tlim)
    except Found as e: return path, None, e.args, 0, time.time() - t
    return path, tree, [(p, ob) for _, p, ob in op], lv, time.time() - t

def exact_cover(net, TL, Pset):
    """exact multipliers on original rows for  sum_{Pset} x >= 1"""
    ub = np.full(net.m, inf); ub[list(Pset)] = 0; ok, y = TL.feas(ub)
    if ok: raise RuntimeError('cover is not valid')
    i = np.flatnonzero(np.abs(y) > 1e-9); y = np.abs(y[i]); y = y / y.min()
    for den in (1, 12, 1000, 10**6):
        q = [F(float(v)).limit_denominator(den) for v in y]; agg = collections.defaultdict(F); g = F(0); mult = collections.defaultdict(F)
        for r, v in zip(i, q):
            k, cyc, co, gap = TL.rows[r]; g += v * F(gap, SC)
            for a, c in co.items(): agg[a] += v * c
            for c in cyc:
                a = c >> 1
                if c & 1: mult[net.rowL[k, a]] -= v
                else: mult[net.rowG[k, a]] += v
        if g > 0 and all(c <= 0 or a in Pset for a, c in agg.items()): break
    else: raise RuntimeError('no exact multipliers')
    pos = {a: c for a, c in agg.items() if c > 0}; sc = F(1, 1000) / max(pos.values()); names = net.M.rname; out = {names[i]: str(v * sc) for i, v in mult.items() if v}
    for a, c in pos.items(): out[net.canname[a]] = str(-c * sc)
    return out, frozenset(pos)

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--pool'); a.add_argument('--target', type=int); a.add_argument('--rounds', type=int, default=30); a.add_argument('--procs', type=int, default=4); a.add_argument('--split', type=int, default=64); a.add_argument('--resume'); a = a.parse_args(); t0 = time.time(); os.makedirs('out', exist_ok=True)
    sets = json.load(gzip.open(a.pool, 'rt')); net = Net(a.model); TL = Toll(net); S, rep = core_rows(sets); T = a.target
    print('pool', len(sets), 'core rows', len(S), 'dropped columns', len(rep), flush=True)
    cuts = []; full = {}
    for i in sorted(S, key=lambda i: len(S[i])):
        mu, sup = exact_cover(net, TL, frozenset(sets[i])); assert sup <= frozenset(sets[i]); full[i] = sup; cuts.append(('c%d' % i, mu))
    # redo the reduction with the exact supports (they can be smaller)
    ids = sorted(full); S2, rep = core_rows([sorted(full[i]) for i in ids]); S = {ids[i]: s for i, s in S2.items()}
    cols = sorted({e for s in S.values() for e in s}); lp = LP(cols, [('c%d' % i, {e: 1 for e in s}, 1) for i, s in S.items()]); print('exact covers done %.0fs, rows %d cols %d' % (time.time() - t0, len(S), len(cols)), flush=True)
    cg = []; ob = 0; done = set()
    for r in range(a.rounds):
        ob, x, y, _ = lp.solve({}); n = 0
        for _ in range(4):
            for k in zero_half(lp, x, done):
                co, b = half_cut(lp, k)
                key = (tuple(sorted(co.items())), b)
                if key in done or sum(v * x[lp.ix[e]] for e, v in co.items()) > b - 0.01: continue
                done.add(key); name = 'z%d' % len(cg); cg.append((name, {lp.rows[i][0]: '1/2' for i in k})); lp.add(name, co, b); n += 1
        print('round', r, 'obj %.4f' % ob, 'cuts', n, 'rows', len(lp.rows), '%.0fs' % (time.time() - t0), flush=True)
        if not n: break
        if r % 5 == 4:             # drop slack zero-half rows from the LP (parents stay available by name)
            ob, x, y, _ = lp.solve({}); lp = LP(cols, [q for i, q in enumerate(lp.rows) if q[0][0] == 'c' or y[i] > 1e-9 or sum(v * x[lp.ix[e]] for e, v in q[1].items()) < q[2] + 0.05])
    ob = lp.solve({})[0]; print('root bound %.4f' % ob, flush=True)
    s = Search(cols, lp.rows, T)
    try: tree, lv, op = s.dfs([], limit=a.split)
    except Found as e: print('integer point', e.args); return
    print('split into', len(op), 'open nodes', 'bounds %.2f..%.2f' % (min([o for _, _, o in op] or [0]), max([o for _, _, o in op] or [0])), '%.0fs' % (time.time() - t0), flush=True)
    byp = {tuple(p): nd for nd, p, _ in op}; q = sorted([(o, p) for _, p, o in op], key=lambda t: t[0]); lv0 = lv
    if q:
        with mp.Pool(a.procs) as W:
            jobs = [W.apply_async(sub, ((cols, lp.rows, T, p, 600.0),)) for _, p in q]; last = time.time(); nd_done = 0
            while jobs and time.time() - t0 < a.minutes * 60:
                for J in jobs[:]:
                    if not J.ready(): continue
                    jobs.remove(J); path, tr, more, l, sec = J.get(); nd = byp.pop(tuple(path))
                    if tr is None: print('integer point of value <= target', more, flush=True); W.terminate(); return
                    nd.update(tr); lv += l; nd_done += 1
                    # reopen what timed out
                    if more:
                        def walk(n, p, table):
                            if 'expr' in n:
                                j = lp.ix[n['expr']]; walk(n['left'], p + [(j, 'L', n['floor'])], table); walk(n['right'], p + [(j, 'R', n['floor'])], table)
                            elif 'mult' not in n: table[tuple(p)] = n
                        tb = {}; walk(nd, path, tb); assert len(tb) == len(more)
                        for p, _ in more: byp[tuple(p)] = tb[tuple(p)]; jobs.append(W.apply_async(sub, ((cols, lp.rows, T, p, 600.0),)))
                    if time.time() - last > 30 or not jobs: print('%.0fs leaves %d open jobs %d last %.0fs' % (time.time() - t0, lv, len(jobs), sec), flush=True); last = time.time()
                time.sleep(0.02)
            W.terminate()
    if byp: print('UNFINISHED', len(byp)); return
    # names: representative -> sum over its group
    grp = collections.defaultdict(list)
    for e in cols: grp[e].append(e)
    for e, f in rep.items():
        if f in grp: grp[f].append(e)
    usedc = set()
    def conv(n):
        if 'expr' in n:
            n['expr'] = {net.xname[e]: 1 for e in grp[n['expr']]}; conv(n['left']); conv(n['right'])
        else: usedc.update(k for k in n['mult'] if k[0] != '@')
    conv(tree); par = dict(cg)
    for name, mu in reversed(cg):
        if name in usedc: usedc.update(mu)
    out = [{'name': n, 'mult': mu} for n, mu in cuts if n in usedc] + [{'name': n, 'mult': mu} for n, mu in cg if n in usedc]
    json.dump({'model_sha256': net.M.sha256, 'cuts': out, 'tree': tree}, open(a.out, 'w')); print('certificate: cuts', len(out), 'leaves', lv, 'bytes', os.path.getsize(a.out), '%.0fs' % (time.time() - t0), flush=True)
main() if __name__ == '__main__' else None
