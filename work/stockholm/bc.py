"""Branch and cut on the covering projection.

Store: covers (exact rows of the projection) and zero-half / mod-k cuts of earlier rows, all kept with full
column support, so every one can be written as a Chvatal-Gomory cut over the original MPS rows.
Loop: strong LP (zero-half + cover separation) -> tree pass -> integer leaves give new covers -> repeat
until a tree pass finishes with every leaf bound > target, then write the certificate.
"""
import argparse, json, gzip, time, math, os, random, multiprocessing as mp
from core import *
from cover_tree import exact_cover, rr
import witness

class Store:
    def __init__(s): s.co = []; s.b = []; s.par = []; s.key = {}
    def cover(s, P):
        P = frozenset(P); k = ('c', P)
        if k in s.key: return None
        s.key[k] = len(s.co); s.co.append({e: 1 for e in P}); s.b.append(1); s.par.append(None); return len(s.co) - 1
    def comb(s, mult, den):
        """ceil( sum mult_i row_i / den )"""
        agg = collections.Counter(); b = 0
        for i, v in mult.items():
            b += v * s.b[i]
            for e, c in s.co[i].items(): agg[e] += v * c
        co = {e: -(-c // den) for e, c in agg.items() if c}; b = -(-b // den); k = (tuple(sorted(co.items())), b)
        if k in s.key: return None
        s.key[k] = len(s.co); s.co.append(co); s.b.append(b); s.par.append((dict(mult), den)); return len(s.co) - 1

def activate(st, ids):
    """drop implied covers, then dominated columns. rows: id -> restricted coefficients"""
    R = {i: st.co[i] for i in ids}; rep = {}
    while True:
        cov = sorted([i for i in R if st.par[i] is None], key=lambda i: (len(R[i]), i)); keep = []; occ = collections.defaultdict(list); fs = {}
        for i in cov:
            s = frozenset(R[i])
            if any(fs[r] <= s for e in s for r in occ[e]): continue
            fs[i] = s; keep.append(i)
            for e in s: occ[e].append(i)
        R = {i: R[i] for i in keep + [i for i in R if st.par[i] is not None]}
        cols = collections.defaultdict(dict)
        for i, c in R.items():
            for e, v in c.items(): cols[e][i] = v
        dead = {}
        for e in sorted(cols, key=lambda e: (len(cols[e]), sum(cols[e].values()), e)):
            ce = cols[e]; i0 = min(ce, key=lambda i: len(R[i]))
            for f in R[i0]:
                if f == e or f in dead: continue
                cf = cols[f]
                if len(ce) <= len(cf) and all(cf.get(i, 0) >= v for i, v in ce.items()) and (e > f or ce != cf): dead[e] = f; break
        if not dead: break
        rep.update(dead); R = {i: {e: v for e, v in c.items() if e not in dead} for i, c in R.items()}
    def r(e):
        while e in rep: e = rep[e]
        return e
    return R, {e: r(e) for e in rep}

class LP:
    def __init__(s, st, R):
        s.st = st; s.cols = sorted({e for c in R.values() for e in c}); s.ix = {e: i for i, e in enumerate(s.cols)}; n = s.n = len(s.cols); s.ids = []; s.rows = []
        s.h = highspy.Highs()
        for k, v in dict(output_flag=False, threads=1, presolve='off', dual_feasibility_tolerance=1e-9, primal_feasibility_tolerance=1e-9).items(): s.h.setOptionValue(k, v)
        s.h.addVars(n, np.zeros(n), np.full(n, inf)); s.l = np.zeros(n); s.up = np.full(n, inf)
        for i in range(n): s.h.changeColCost(i, 1.0)
        for i, c in R.items(): s.add(i, c)
    def add(s, i, c=None):
        if c is None: c = {e: v for e, v in s.st.co[i].items() if e in s.ix}
        s.ids.append(i); idx = np.array([s.ix[e] for e in c], np.int32); v = np.array(list(c.values()), float); s.rows.append((idx, v, s.st.b[i])); s.h.addRow(float(s.st.b[i]), inf, len(idx), idx, v)
    def solve(s, box={}):
        l = np.zeros(s.n); up = np.full(s.n, inf)
        for i, (a, b) in box.items(): l[i] = a; up[i] = b
        d = np.flatnonzero((l != s.l) | (up != s.up))
        if len(d): s.h.changeColsBounds(len(d), d.astype(np.int32), l[d], up[d]); s.l = l; s.up = up
        s.h.run(); st = s.h.getModelStatus(); S = highspy.HighsModelStatus
        if st not in (S.kOptimal, S.kInfeasible): s.h.clearSolver(); s.h.run(); st = s.h.getModelStatus()
        if st == S.kInfeasible: return math.inf, None, None
        if st != S.kOptimal: raise RuntimeError(str(st))
        q = s.h.getSolution(); return s.h.getInfo().objective_function_value, np.array(q.col_value), np.array(q.row_dual)
    def act(s, x): return np.array([v @ x[i] - b for i, v, b in s.rows])

def modk(lp, x, k, want, nr):
    """elimination mod k (k prime) over nearly tight rows -> {row index: multiplier}"""
    sl = np.maximum(lp.act(x), 0); cand = np.flatnonzero(sl < 0.95); cand = cand[nr.permutation(len(cand))]; sl = sl[cand].copy(); fr = np.flatnonzero(x > 1e-7); pos = -np.ones(lp.n, int); pos[fr] = np.arange(len(fr)); xf = x[fr]
    M = np.zeros((len(cand), len(fr)), np.int8); rh = np.array([lp.rows[i][2] % k for i in cand], int); C = np.eye(len(cand), dtype=np.int8)
    for r, i in enumerate(cand):
        idx, v, _ = lp.rows[i]; p = pos[idx]; q = p >= 0; M[r, p[q]] = v[q].astype(int) % k
    out = {}; alive = np.ones(len(cand), bool); sl0 = sl.copy()
    # cut violation: sum m_i row_i / k rounded up;  k*viol = (-rh mod k) - sum m_i slack_i - sum ((-M) mod k) x
    for j in np.argsort(-xf + 1e-2 * nr.random(len(xf))):
        rows = np.flatnonzero((M[:, j] != 0) & alive)
        if len(rows):
            p = rows[np.argmin(sl[rows] + 1e-6 * nr.random(len(rows)))]; inv = pow(int(M[p, j]), -1, k)
            for r in rows:
                if r == p: continue
                f = (-int(M[r, j]) * inv) % k; M[r] = (M[r] + f * M[p]) % k; C[r] = (C[r] + f * C[p]) % k; rh[r] = (rh[r] + f * rh[p]) % k; sl[r] = C[r] @ sl0
            alive[p] = False; alive &= sl < k - 1
        for g in range(1, k):
            sg = sl if g == 1 else ((C * g) % k) @ sl0
            v = ((-rh * g) % k) - sg - ((-(M.astype(int) * g)) % k) @ xf
            for r in np.flatnonzero((v > 0.03 * k) & alive):
                m = (C[r].astype(int) * g) % k; q = tuple((int(cand[t]), int(m[t])) for t in np.flatnonzero(m))
                if len(q) > 1: out[q] = max(out.get(q, 0), float(v[r]) / k)
        if len(out) > 20 * want: break
    return [dict(q) for q in sorted(out, key=lambda q: -out[q])[:want]]

W = {}
def wnet(model, sol):
    if 'net' not in W:
        W['net'] = Net(model); W['net'].incumbent(sol); W['toll'] = Toll(W['net']); W['toll'].feas(np.full(W['net'].m, inf))
    return W['net'], W['toll']

def sepjob(a):
    """covers violated by a fractional point"""
    model, sol, x, seed, T, cyc = a; net, TL = wnet(model, sol); rnd = random.Random(seed); nr = np.random.default_rng(seed); t0 = time.time(); out = set()
    if cyc: out.update(net.cycles(x + 1e-9, 0.98, 2, 5000))
    n = 0
    while time.time() - t0 < T:
        n += 1; tau = rnd.choice([1.0, 0.9, 0.7, 0.5, 0.34, 0.2, 0.1, 0.05]); z = x + nr.random(net.m) * rnd.choice([0, 0.01, 0.05, 0.2]); ok, y = TL.feas(np.where(z >= tau, inf, 0.0))
        if ok: continue
        P0 = TL.cut(y); Q = TL.minimal(P0, sorted(P0, key=lambda a: -z[a]))
        if x[list(Q)].sum() < 0.98: out.add(Q)
    return [sorted(int(e) for e in q) for q in out], n

def int_covers(TL, net, S, rnd, reps=6):
    """S = support of an integer point. (feasible?, covers)"""
    out = set(); base = np.zeros(net.m); base[list(S)] = 1
    for _ in range(reps):
        cur = base.copy()
        while True:
            ok, y = TL.feas(np.where(cur > 0, inf, 0.0))
            if ok:
                if cur.sum() == base.sum(): return True, out
                break
            P0 = TL.cut(y); Q = TL.minimal(P0, sorted(P0, key=lambda a: rnd.random())); out.add(Q); cur[rnd.choice(sorted(Q))] = 1
    return False, out

class Search:
    def __init__(s, lp, T, net, TL):
        s.lp = lp; s.T = T; s.eps = 2e-3; s.net = net; s.TL = TL; s.rnd = random.Random(1); s.covers = set(); s.wit = []; s.pcs = collections.defaultdict(lambda: [0.0, 0, 0.0, 0])
    def done(s, b): return b > s.T + s.eps
    def leaf(s, y, path):
        mu = {}; agg = np.zeros(s.lp.n)
        for i in np.flatnonzero(y > 1e-7):
            v = rr(float(y[i]))
            if v: idx, c, _ = s.lp.rows[i]; mu[s.lp.ids[i]] = str(v); agg[idx] += float(v) * c
        for d, (j, dr, k) in enumerate(path):
            q = rr(1 - agg[j])
            if (dr == 'R' and q > 0) or (dr == 'L' and q < 0): mu['@%d' % d] = str(q); agg[j] += float(q)
        return mu
    def box(s, path):
        b = {}
        for j, dr, k in path:
            l, u = b.get(j, (0.0, inf)); b[j] = (l, min(u, k)) if dr == 'L' else (max(l, k + 1), u)
        return b
    def branch(s, path, x, ob, full=10):
        f = x - np.floor(x + 1e-7); c = [int(j) for j in np.flatnonzero((f > 1e-5) & (f < 1 - 1e-5))]
        if not c: return None
        def est(j):
            p = s.pcs[j]; a = p[0] / p[1] if p[1] else s.avg[0]; b = p[2] / p[3] if p[3] else s.avg[1]; return max(a * f[j], 1e-3) * max(b * (1 - f[j]), 1e-3)
        w = [v for v in s.pcs.values()]; s.avg = (sum(v[0] for v in w) / max(1, sum(v[1] for v in w)) or 1, sum(v[2] for v in w) / max(1, sum(v[3] for v in w)) or 1)
        c.sort(key=lambda j: -est(j)); B = s.box(path); best = None; miss = 0
        for j in c[:3 * full]:
            k = int(math.floor(x[j] + 1e-7)); r = []; l, u = B.get(j, (0.0, inf))
            for nb in ((l, min(u, k)), (max(l, k + 1), u)):
                q = s.lp.solve({**B, j: nb}); r.append(q)
            p = s.pcs[j]; g = [min(q[0], s.T + 1) - ob for q in r]; p[0] += g[0] / f[j]; p[1] += 1; p[2] += g[1] / (1 - f[j]); p[3] += 1; dn = s.done(r[0][0]) + s.done(r[1][0])
            sc = max(g[0], 1e-3) * max(g[1], 1e-3) + 1e3 * dn; miss += 1
            if best is None or sc > best[0]: best = (sc, j, k, r); miss = 0
            if dn or miss >= full: break
        return best
    def dfs(s, path, limit=math.inf, tlim=math.inf, best_first=False):
        import heapq, itertools
        res = s.lp.solve(s.box(path)); root = {}; cnt = itertools.count(); st = [(res[0], next(cnt), root, path, res)]; lv = 0; t0 = time.time(); opened = []; ints = 0; nn = 0
        while st:
            ob, _, nd, p, (ob, x, y) = heapq.heappop(st) if best_first else st.pop()
            if s.done(ob):
                if y is None: raise RuntimeError('covering LP infeasible')
                nd['mult'] = s.leaf(y, p); lv += 1; continue
            if len(st) >= limit or time.time() - t0 > tlim: nd['open'] = 'time'; opened.append((nd, p, ob)); continue
            nn += 1; b = s.branch(p, x, ob)
            if b is None:
                S = [s.lp.cols[j] for j in range(s.lp.n) if x[j] > 0.5]; ok, cv = int_covers(s.TL, s.net, S, s.rnd); ints += 1; nd['open'] = 'int'
                if ok: s.wit.append(S)
                s.covers |= cv; continue
            _, j, k, r = b; nd.update({'expr': j, 'floor': k, 'left': {}, 'right': {}}); kids = [(nd['left'], p + [(j, 'L', k)], r[0]), (nd['right'], p + [(j, 'R', k)], r[1])]
            for a in kids:
                e = (a[2][0], next(cnt)) + a
                heapq.heappush(st, e) if best_first else st.append(e)
        return root, lv, opened, ints, nn

def subjob(a):
    model, sol, key, data, T, path, tlim = a; net, TL = wnet(model, sol); t = time.time()
    if W.get('key') != key:
        st = Store(); st.co, st.b, st.par, R = data; W['s'] = Search(LP(st, R), T, net, TL); W['key'] = key
    s = W['s']; s.covers = set(); s.wit = []; tree, lv, op, ints, nn = s.dfs(path, tlim=tlim)
    return path, tree, [(p, ob) for _, p, ob in op], lv, ints, nn, [sorted(int(e) for e in q) for q in s.covers], s.wit, time.time() - t

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--pool'); a.add_argument('--target', type=int, default=119); a.add_argument('--procs', type=int, default=4); a.add_argument('--split', type=int, default=80)
    a.add_argument('--stall', type=float, default=0.02); a.add_argument('--sept', type=float, default=5); a.add_argument('--sub', type=float, default=300); a.add_argument('--rounds', type=int, default=400); a.add_argument('--rootonly', type=int, default=0); a.add_argument('--k', default='2,2,3'); a.add_argument('--resume'); a = a.parse_args()
    t0 = time.time(); os.makedirs('out', exist_ok=True); sol = a.model.replace('.mps.gz', '.sol.gz'); lib('neg'); lib('sep'); st = Store(); nr = np.random.default_rng(1); P0 = mp.Pool(a.procs); seed = 0; ks = [int(v) for v in a.k.split(',')]; end = t0 + a.minutes * 60; log = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
    d = json.load(gzip.open(a.pool, 'rt'))
    if isinstance(d, dict):
        for c, b, p in zip(d['co'], d['b'], d['par']): st.co.append({int(e): v for e, v in c}); st.b.append(b); st.par.append(None if p is None else ({int(i): v for i, v in p[0]}, p[1])); st.key[('c', frozenset(st.co[-1])) if p is None else (tuple(sorted(st.co[-1].items())), b)] = len(st.co) - 1
        act = d['act']
    else:
        for q in d: st.cover(q)
        act = list(range(len(st.co)))
    def save(ids):
        # keep only covers in use / referenced plus active cuts
        with gzip.open('out/store.json.gz.tmp', 'wt') as f: json.dump({'co': [sorted((int(e), int(v)) for e, v in c.items()) for c in st.co], 'b': st.b, 'par': [None if p is None else (sorted((int(i), int(v)) for i, v in p[0].items()), p[1]) for p in st.par], 'act': [int(i) for i in ids]}, f)
        os.replace('out/store.json.gz.tmp', 'out/store.json.gz')
    npass = 0; wit = None
    while time.time() < end:
        # ---- root: covers + mod-k cuts
        hist = []; ob = 0
        for r in range(a.rounds):
            R, rep = activate(st, act); lp = LP(st, R); ob, x, y = lp.solve(); X = np.zeros(962); X[lp.cols] = x; seed += 4
            jobs = [P0.apply_async(sepjob, ((a.model, sol, X, seed + i, a.sept, i == 0),)) for i in range(a.procs)]; ncut = 0; o1 = ob
            while not all(J.ready() for J in jobs) and ncut < 3000:
                got = 0
                for k in ks:
                    for q in modk(lp, x, k, 80, nr):
                        i = st.comb({lp.ids[t]: v for t, v in q.items()}, k)
                        if i is not None: lp.add(i); got += 1
                ncut += got
                if not got: break
                o1, x, y = lp.solve()
                if len(lp.rows) > len(R) + 1500: break
            sl = lp.act(x); act = [i for t, i in enumerate(lp.ids) if st.par[i] is None or y[t] > 1e-9 or sl[t] < 0.02]; X = np.zeros(962); X[lp.cols] = x; new = 0; tr = 0; viol = 0
            for J in jobs:
                cs, n = J.get(); tr += n
                for q in cs:
                    i = st.cover(q)
                    if i is not None: act.append(i); new += 1; viol += X[q].sum() < 0.98
            hist.append(o1)
            if r % 5 == 0 or not new: log('root %d.%d LP %.4f -> %.4f rows %d cols %d modk %d covers %d (tried %d, still cut %d) store %d' % (npass, r, ob, o1, len(R), lp.n, ncut, new, tr, viol, len(st.co)))
            if time.time() > end or o1 > a.target + 2e-3 or (len(hist) > 12 and hist[-1] - hist[-10] < a.stall): break
            if r % 20 == 19: save(act)
        save(act)
        if a.rootonly: break
        # ---- tree pass
        R, rep = activate(st, act); lp = LP(st, R); net, TL = wnet(a.model, sol); S = Search(lp, a.target, net, TL); tree, lv, op, ints, nn = S.dfs([], limit=a.split, best_first=True); covers = set(S.covers); W_ = list(S.wit); npass += 1
        log('pass %d root %.4f split into %d, leaves %d, int %d, bounds %.2f..%.2f' % (npass, lp.solve()[0], len(op), lv, ints, min([o for *_, o in op] or [0]), max([o for *_, o in op] or [0])))
        data = (st.co, st.b, st.par, R); byp = {tuple(p): nd for nd, p, _ in op}; jobs = [P0.apply_async(subjob, ((a.model, sol, npass, data, a.target, p, a.sub),)) for o, p in sorted([(o, p) for _, p, o in op], key=lambda t: t[0])]; nj = 0; last = time.time(); tints = ints; abort = False
        while jobs and time.time() < end and not abort:
            for J in jobs[:]:
                if not J.ready(): continue
                jobs.remove(J); path, tr, more, l, it, n2, cv, wt, sec = J.get(); nd = byp.pop(tuple(path)); nd.clear(); nd.update(tr); lv += l; nn += n2; tints += it; nj += 1; W_ += wt; covers |= {frozenset(q) for q in cv}
                if more:
                    tb = {}
                    def walk(n, p):
                        if 'expr' in n: walk(n['left'], p + [(n['expr'], 'L', n['floor'])]); walk(n['right'], p + [(n['expr'], 'R', n['floor'])])
                        elif n.get('open') == 'time': tb[tuple(p)] = n
                    walk(nd, list(path)); assert len(tb) == len(more)
                    for p, _ in more: byp[tuple(p)] = tb[tuple(p)]
                    if not tints: jobs += [P0.apply_async(subjob, ((a.model, sol, npass, data, a.target, p, a.sub),)) for p, _ in more]
                if time.time() - last > 60 or not jobs: log('  pass %d: jobs done %d open %d leaves %d nodes %d int points %d new covers %d' % (npass, nj, len(jobs), lv, nn, tints, len(covers))); last = time.time()
            if len(covers) > 1500: abort = True
            time.sleep(0.02)
        if W_:
            for s_ in W_:
                if len(s_) < 120: log('*** toll-feasible support of size', len(s_), s_); witness.exact_witness(net, TL, s_, 'out/best.sol'); wit = s_
        if abort or jobs: P0.terminate(); P0 = mp.Pool(a.procs)
        if not byp and not tints:
            log('tree complete: every leaf > %d, leaves %d' % (a.target, lv)); write(a.out, st, tree, lp, rep, net, TL, lv, log); break
        nw = 0
        for q in covers:
            i = st.cover(q)
            if i is not None: act.append(i); nw += 1
        log('pass %d ended: %d new covers, open %d' % (npass, nw, len(byp))); save(act)
        if W_ and wit: break
    P0.terminate()

def write(out, st, tree, lp, rep, net, TL, lv, log):
    grp = collections.defaultdict(list)
    for e in lp.cols: grp[e].append(e)
    for e, f in rep.items():
        if f in grp: grp[f].append(e)
    used = set()
    def conv(n):
        if 'expr' in n: n['expr'] = {net.xname[e]: 1 for e in grp[lp.cols[n['expr']]]}; conv(n['left']); conv(n['right'])
        else: used.update(i for i in n['mult'] if type(i) is not str); n['mult'] = {i if type(i) is str else 'q%d' % i: v for i, v in n['mult'].items()}
    conv(tree); cuts = []
    for i in range(len(st.co) - 1, -1, -1):
        if i not in used: continue
        if st.par[i] is None:
            mu, sup = exact_cover(net, TL, frozenset(st.co[i])); assert sup <= set(st.co[i])
        else: m_, den = st.par[i]; used.update(m_); mu = {'q%d' % t: str(F(v, den)) for t, v in m_.items()}
        cuts.append({'name': 'q%d' % i, 'mult': mu})
    json.dump({'model_sha256': net.M.sha256, 'cuts': cuts[::-1], 'tree': tree}, open(out, 'w')); log('certificate: cuts', len(cuts), 'leaves', lv, 'bytes', os.path.getsize(out))
main() if __name__ == '__main__' else None
