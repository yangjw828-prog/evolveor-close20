"""Branch and cut with local cuts.

A lemma a.x >= b (a >= 0 integer) is a facet-like inequality of the integer hull of the covers lying inside a small
region. In the certificate it is a branching  a.x <= b-1 | a.x >= b  whose left side is refuted by a small tree.
"""
import argparse, itertools
import bc
from bc import *
import scipy.sparse as sp
S_ = highspy.HighsModelStatus

class LP:
    """min c x over representatives; rows are activated lazily"""
    def __init__(s, st, R, cost=None):
        s.st = st; s.cols = sorted({e for c in R.values() for e in c}); s.ix = {e: i for i, e in enumerate(s.cols)}; n = s.n = len(s.cols); s.ids = []; s.rows = []; s.inr = {}; s.A = None
        s.c = np.ones(n) if cost is None else np.array([float(cost[e]) for e in s.cols]); s.l = np.zeros(n); s.up = np.full(n, inf); s.fresh()
        for i, c in R.items(): s.add(i, c)
    def fresh(s, keep=()):
        h = s.h = highspy.Highs(); n = s.n
        for k, v in dict(output_flag=False, threads=1, presolve='off', dual_feasibility_tolerance=1e-9, primal_feasibility_tolerance=1e-9).items(): h.setOptionValue(k, v)
        h.addVars(n, s.l, s.up)
        for i in range(n): h.changeColCost(i, s.c[i])
        s.inr = {}; s.order = []
        for r in keep: s.push(r)
    def push(s, r):
        i, v, b = s.rows[r]; s.inr[r] = len(s.order); s.order.append(r); s.h.addRow(float(b), inf, len(i), i, v)
    def add(s, i, c=None):
        if c is None: c = {e: v for e, v in s.st.co[i].items() if e in s.ix}
        s.ids.append(i); s.rows.append((np.array([s.ix[e] for e in c], np.int32), np.array(list(c.values()), float), s.st.b[i])); s.A = None
    def act(s, x):
        if s.A is None:
            s.A = sp.csr_matrix((np.concatenate([r[1] for r in s.rows]), np.concatenate([r[0] for r in s.rows]), np.cumsum([0] + [len(r[0]) for r in s.rows])), (len(s.rows), s.n)); s.b = np.array([float(r[2]) for r in s.rows])
        return s.A @ x - s.b
    def solve(s, box={}):
        l = np.zeros(s.n); up = np.full(s.n, inf)
        for i, (a, b) in box.items(): l[i] = a; up[i] = b
        d = np.flatnonzero((l != s.l) | (up != s.up))
        if len(d): s.h.changeColsBounds(len(d), d.astype(np.int32), l[d], up[d]); s.l = l; s.up = up
        while True:
            s.h.run(); st = s.h.getModelStatus()
            if st not in (S_.kOptimal, S_.kInfeasible): s.h.clearSolver(); s.h.run(); st = s.h.getModelStatus()
            if st == S_.kInfeasible: return math.inf, None, None
            if st != S_.kOptimal: raise RuntimeError(str(st))
            q = s.h.getSolution(); x = np.array(q.col_value); v = s.act(x); bad = np.flatnonzero(v < -1e-7); bad = [r for r in bad if r not in s.inr]
            if not bad: break
            for r in sorted(bad, key=lambda r: v[r])[:150]: s.push(int(r))
        y = np.zeros(len(s.rows)); y[s.order] = np.maximum(q.row_dual, 0); ob = s.h.getInfo().objective_function_value
        if len(s.order) > 1100: s.fresh([r for r in s.order if v[r] < 0.05])
        return ob, x, y

def quiet(**kw):
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, **kw).items(): h.setOptionValue(k, v)
    return h

def localjob(a):
    rows, x, seed, T, size, delta = a; rnd = random.Random(seed); t0 = time.time(); n = len(x); occ = collections.defaultdict(list); out = {}; act = [sum(x[j] for j in r) for r in rows]; stat = [0, 0, 0]
    for i, r in enumerate(rows):
        for j in r: occ[j].append(i)
    fr = [j for j in occ if 0.02 < x[j] < 0.98]
    if not fr: return [], stat
    while time.time() - t0 < T:
        R = {rnd.choices(fr, [min(x[j], 1 - x[j]) for j in fr])[0]}; sz = rnd.randint(size // 2, size); front = collections.Counter()
        while len(R) < sz:
            c = {i for j in R for i in occ[j] if act[i] < 1 + delta and not rows[i] <= R}; c = [i for i in c if len(rows[i] - R) + len(R) <= size + 10]
            if not c: break
            R |= rows[min(c, key=lambda i: len(rows[i] - R) * (0.5 + rnd.random()) + 3 * (act[i] - 1))]
        I = {i for j in R for i in occ[j] if rows[i] <= R}; C = sorted({j for i in I for j in rows[i]}); m = len(C)
        if m < 6: continue
        stat[0] += 1; ix = {j: k for k, j in enumerate(C)}; xs = x[C]; w = xs + 0.003
        O = quiet(mip_rel_gap=0.0, mip_abs_gap=1e-7, presolve='on'); O.addVars(m, np.zeros(m), np.ones(m))
        for k in range(m): O.changeColIntegrality(k, highspy.HighsVarType.kInteger)
        for i in I: O.addRow(1.0, inf, len(rows[i]), np.array([ix[j] for j in rows[i]], np.int32), np.ones(len(rows[i])))
        def oracle(a, tgt):
            O.setOptionValue('objective_target', tgt); O.changeColsCost(m, np.arange(m, dtype=np.int32), np.asarray(a, float)); O.run(); v = np.round(np.array(O.getSolution().col_value)); full = O.getModelStatus() == S_.kOptimal
            for k in np.argsort(-np.asarray(a)):       # make the point minimal
                if v[k] and all(cnt[i] > 1 for i in own[k]) if False else False: pass
            return v, float(np.dot(a, v)), full
        cnt = own = None; L = quiet(); L.addVars(m, np.zeros(m), np.ones(m))
        for k in range(m): L.changeColCost(k, w[k])
        def addv(v): i = np.flatnonzero(v); L.addRow(1.0, inf, len(i), i.astype(np.int32), np.ones(len(i)))
        addv(oracle(np.ones(m), -inf)[0]); addv(oracle(w, -inf)[0]); good = None
        for it in range(250):
            L.run(); a_ = np.maximum(np.array(L.getSolution().col_value), 0)
            if a_ @ xs > 0.993 or time.time() - t0 > T + 20: break
            v, val, full = oracle(a_, 0.985)
            if val >= 1 - 1e-6 and full: good = a_; break
            if val >= 1 - 1e-6: v, val, full = oracle(a_, -inf); good = a_ if val >= 1 - 1e-6 else None; addv(v)
            else: addv(v)
            if good is not None: break
        if good is None: stat[1] += 1; continue
        for K in range(1, 61):
            c = np.round(K * good)
            if np.abs(c - K * good).max() < 1e-5: break
        else: c = np.ceil(100 * good - 1e-6)
        v, val, full = oracle(c, -inf); b = int(round(val))
        if full and b > 0 and c @ xs < b - 0.004 * b: stat[2] += 1; out[tuple((int(C[k]), int(c[k])) for k in np.flatnonzero(c))] = b
    return list(out.items()), stat

class Store2(Store):
    def lemma(s, co, b):
        k = (tuple(sorted(co.items())), b)
        if k in s.key: return None
        s.key[k] = len(s.co); s.co.append(dict(co)); s.b.append(b); s.par.append(('L',)); return len(s.co) - 1
    def anc(s, ids):
        need = set(ids); q = list(ids)
        while q:
            p = s.par[q.pop()]
            if p is not None and p[0] != 'L': new = set(p[0]) - need; need |= new; q += new
        return need
    def compact(s, act):
        """forget cuts that are neither active nor ancestors; covers are always kept"""
        need = s.anc(act) | {i for i, p in enumerate(s.par) if p is None}; o = sorted(need); mp_ = {i: k for k, i in enumerate(o)}; n = Store2()
        for i in o:
            p = s.par[i]; n.co.append(s.co[i]); n.b.append(s.b[i]); n.par.append(p if p is None or p[0] == 'L' else ({mp_[t]: v for t, v in p[0].items()}, p[1])); n.key[('c', frozenset(s.co[i])) if p is None else (tuple(sorted(s.co[i].items())), s.b[i])] = mp_[i]
        return n, [mp_[i] for i in act]
    def save(s, act, path):
        with gzip.open(path + '.tmp', 'wt') as f: json.dump({'co': [sorted((int(e), int(v)) for e, v in c.items()) for c in s.co], 'b': s.b, 'par': [None if p is None else ['L'] if p[0] == 'L' else [sorted((int(i), int(v)) for i, v in p[0].items()), p[1]] for p in s.par], 'act': [int(i) for i in act]}, f)
        os.replace(path + '.tmp', path)
    @staticmethod
    def load(path):
        d = json.load(gzip.open(path, 'rt')); s = Store2()
        if isinstance(d, list):
            for q in d: s.cover(q)
            return s, list(range(len(s.co)))
        for c, b, p in zip(d['co'], d['b'], d['par']):
            c = {int(e): v for e, v in c}; s.key[('c', frozenset(c)) if p is None else (tuple(sorted(c.items())), b)] = len(s.co); s.co.append(c); s.b.append(b); s.par.append(None if p is None else ('L',) if p[0] == 'L' else ({int(i): v for i, v in p[0]}, p[1]))
        return s, d['act']

def prove(a):
    """tree (nested, names q<id>, branch rows @) refuting  co.x <= b-1  from the covers inside its support"""
    covers, co, b, depth = a; R = {i: set(c) for i, c in covers}; rep = {}
    while True:
        keep = {}; occ = collections.defaultdict(list)
        for i in sorted(R, key=lambda i: (len(R[i]), i)):
            if any(keep[r] <= R[i] for e in R[i] for r in occ[e]): continue
            keep[i] = R[i]
            for e in R[i]: occ[e].append(i)
        R = keep; cols = {e: set(r) for e, r in occ.items() if r}; dead = {}
        for e in sorted(cols, key=lambda e: (len(cols[e]), -co[e], e)):
            for f in R[next(iter(cols[e]))]:
                if f != e and f not in dead and cols[e] <= cols[f] and co[e] >= co[f] and (len(cols[e]) < len(cols[f]) or co[e] > co[f] or e > f): dead[e] = f; break
        if not dead: break
        rep.update(dead); R = {i: s - set(dead) for i, s in R.items()}
    def rp(e):
        while e in rep: e = rep[e]
        return e
    st = Store(); idl = list(R)
    for i in idl: st.co.append({e: 1 for e in R[i]}); st.b.append(1); st.par.append(None)
    lp = LP(st, {k: {e: 1 for e in R[i]} for k, i in enumerate(idl)}, co); grp = collections.defaultdict(list)
    for e in lp.cols: grp[e].append(e)
    for e in rep:
        if rp(e) in grp: grp[rp(e)].append(e)
    root = {}; stack = [(root, [], lp.solve())]; lv = 0
    def bx(p):
        B = {}
        for j, d in p: B[j] = (0.0, 0.0) if d == 'L' else (1.0, inf)
        return B
    while stack:
        nd, p, (ob, x, y) = stack.pop()
        if ob > b - 1 + 1e-3:
            mu = {'@%d' % depth: '-1'}; agg = np.zeros(lp.n)
            for r in np.flatnonzero(y > 1e-7):
                v = rr(float(y[r])); mu['q%d' % idl[lp.ids[r]]] = str(v); agg[lp.rows[r][0]] += float(v)
            for d, (j, dr) in enumerate(p):
                q = rr(lp.c[j] - agg[j])
                if (dr == 'R' and q > 0) or (dr == 'L' and q < 0): mu['@%d' % (depth + 1 + d)] = str(q)
            nd['farkas'] = mu; lv += 1; continue
        f = np.minimum(x, 1 - x); c = [int(j) for j in np.argsort(-f)[:8] if f[j] > 1e-6]
        if not c: raise RuntimeError('lemma is false')
        best = None
        for j in c:
            r = [lp.solve(bx(p + [(j, d)])) for d in 'LR']; g = [min(q[0], b) - ob for q in r]; sc = max(g[0], 1e-4) * max(g[1], 1e-4)
            if best is None or sc > best[0]: best = (sc, j, r)
        _, j, r = best; nd.update({'expr': grp[lp.cols[j]], 'floor': 0, 'left': {}, 'right': {}}); stack += [(nd['left'], p + [(j, 'L')], r[0]), (nd['right'], p + [(j, 'R')], r[1])]
    return root, lv

def write2(out, st, tree, lp, rep, net, TL, lv, log, pool):
    """tree uses column positions of lp; multipliers use store ids and '@d' for its own depth d"""
    tree = json.loads(json.dumps(tree)); grp = collections.defaultdict(list)
    for e in lp.cols: grp[e].append(e)
    for e, f in rep.items():
        if f in grp: grp[f].append(e)
    used = set()
    def scan(n):
        if 'expr' in n: scan(n['left']); scan(n['right'])
        else: used.update(int(i) for i in n['mult'] if i[0] != '@')
    scan(tree); need = st.anc(used); loc = {}
    for i in sorted(need):
        p = st.par[i]; loc[i] = p is not None and (p[0] == 'L' or any(loc[t] for t in p[0]))
    chain = [i for i in sorted(need) if loc[i]]; dep = {i: d for d, i in enumerate(chain)}; D = len(chain); lem = [i for i in chain if st.par[i][0] == 'L']
    covers = [(i, frozenset(c)) for i, (c, p) in enumerate(zip(st.co, st.par)) if p is None]; occ = collections.defaultdict(list)
    for t, (i, c) in enumerate(covers): occ[min(c)].append(t)
    inside = lambda S: [covers[t] for e in S for t in occ[e] if covers[t][1] <= S]
    jobs = {i: pool.apply_async(prove, ((inside(frozenset(st.co[i])), st.co[i], st.b[i], dep[i]),)) for i in lem}; pr = {i: J.get() for i, J in jobs.items()}; lt = sum(p[1] for p in pr.values()); cused = set()
    def fix(n):
        if 'expr' in n: n['expr'] = {net.xname[e]: 1 for e in n['expr']}; fix(n['left']); fix(n['right'])
        else: cused.update(int(k[1:]) for k in n['farkas'] if k[0] == 'q')
    for i in lem: fix(pr[i][0])
    nm = lambda i: '@%d' % dep[i] if loc[i] else 'q%d' % i
    def conv(n):
        if 'expr' in n: n['expr'] = {net.xname[e]: 1 for e in grp[lp.cols[n['expr']]]}; conv(n['left']); conv(n['right'])
        else: n['mult'] = {'@%d' % (int(k[1:]) + D) if k[0] == '@' else nm(int(k)): v for k, v in n['mult'].items()}
    conv(tree); glob = sorted({i for i in need if not loc[i]} | cused); cuts = []
    for i in glob:
        if st.par[i] is None: mu, sup = exact_cover(net, TL, frozenset(st.co[i])); assert sup <= set(st.co[i])
        else: mu = {'q%d' % t: str(F(v, st.par[i][1])) for t, v in st.par[i][0].items()}
        cuts.append({'name': 'q%d' % i, 'mult': mu})
    for i in reversed(chain):
        if st.par[i][0] == 'L': left = pr[i][0]
        else: left = {'farkas': {**{nm(t): str(F(v, st.par[i][1])) for t, v in st.par[i][0].items()}, '@%d' % dep[i]: '-1'}}
        tree = {'expr': {net.xname[e]: int(v) for e, v in st.co[i].items()}, 'floor': int(st.b[i]) - 1, 'left': left, 'right': tree}
    sys.setrecursionlimit(100000)
    with open(out + '.tmp', 'w') as f: json.dump({'model_sha256': net.M.sha256, 'cuts': cuts, 'tree': tree}, f)
    os.replace(out + '.tmp', out); log('certificate: cuts %d, chain %d (lemmas %d with %d leaves), main leaves %d, bytes %d' % (len(cuts), D, len(lem), lt, lv, os.path.getsize(out)))

bc.LP = LP          # tree workers use the lazy LP as well

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out')
    for n, t, v in (('minutes', float, 60), ('pool', str, None), ('target', int, 119), ('procs', int, 4), ('split', int, 60), ('sept', float, 12), ('size', int, 45), ('sizemax', int, 110), ('delta', float, 0.15), ('stall', float, 0.03), ('sub', float, 300), ('roottime', float, 90), ('gap', int, 1), ('resume', str, None)): a.add_argument('--' + n, type=t, default=v)
    a = a.parse_args(); sys.setrecursionlimit(100000); t0 = time.time(); os.makedirs('out', exist_ok=True); sol = a.model.replace('.mps.gz', '.sol.gz'); lib('neg'); lib('sep'); P = mp.Pool(a.procs); nr = np.random.default_rng(1); end = t0 + a.minutes * 60; log = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
    st, act = Store2.load(a.pool); net, TL = wnet(a.model, sol); seed = 0; L = 0; size = a.size; npass = 0; T = None; needroot = True; rend = t0 + a.roottime * 60
    while time.time() < end - 60:
        hist = []; r = 0
        while needroot:
            R, rep = activate(st, act); lp = LP(st, R); ob, x, y = lp.solve(); o0 = ob; nk = 0
            for _ in range(12):
                got = 0
                for k in (2, 2, 3):
                    for q in modk(lp, x, k, 60, nr):
                        i = st.comb({lp.ids[t]: v for t, v in q.items()}, k)
                        if i is not None: lp.add(i); got += 1
                nk += got; o1 = ob; ob, x, y = lp.solve()
                if not got or ob - o1 < 0.003: break
            sl = lp.act(x); act = [i for t, i in enumerate(lp.ids) if st.par[i] is None or y[t] > 1e-9 or sl[t] < 0.02]; X = np.zeros(net.m); X[lp.cols] = x; hist.append(ob)
            stop = time.time() > min(end - 60, rend) or ob > a.target + 3e-3 or (len(hist) > 15 and hist[-1] - hist[-13] < a.stall)
            if len(hist) > 6 and hist[-1] - hist[-6] < 0.05 and size < a.sizemax: size += 5
            rows = [frozenset(lp.ix[e] for e in c) for i, c in R.items() if st.par[i] is None]; seed += a.procs; js = [P.apply_async(sepjob, ((a.model, sol, X, seed, a.sept, r % 4 == 0),))] + [P.apply_async(localjob, ((rows, x, seed + k, a.sept, size, a.delta),)) for k in range(1, a.procs)]
            cs, tr = js[0].get(); nc = nl = 0; stt = np.zeros(3, int)
            for q in cs:
                i = st.cover(q)
                if i is not None: act.append(i); nc += 1
            G = collections.defaultdict(list)
            for e in lp.cols: G[e].append(e)
            for e, f in rep.items():
                if f in G: G[f].append(e)
            for J in js[1:]:
                res, s1 = J.get(); stt += s1
                for co, b in res:
                    i = st.lemma({e: v for j, v in co for e in G[lp.cols[j]]}, b)
                    if i is not None: act.append(i); nl += 1
            if r % 5 == 0 or stop: log('root %d.%d LP %.4f -> %.4f rows %d cols %d modk %d covers +%d local +%d (regions/none/cut %s, size %d) frac %d' % (npass, r, o0, ob, len(R), lp.n, nk, nc, nl, stt, size, ((x > 1e-6) & (x < 1 - 1e-6)).sum()))
            if r % 10 == 9 or stop: st, act = st.compact(act); st.save(act, 'out/store.json.gz')
            r += 1
            if stop: break
        R, rep = activate(st, act); lp = LP(st, R); ob, x, y = lp.solve(); lev = math.ceil(ob - 3e-3)
        if lev > L:
            S = bc.Search(lp, lev - 1, net, TL); log('root LP %.4f gives L = %d' % (ob, lev)); write2(a.out, st, {'mult': S.leaf(y, [])}, lp, rep, net, TL, 1, log, P); L = lev
        if L > a.target: break
        T = min(a.target, max(L, lev) - 1 + a.gap); S = bc.Search(lp, T, net, TL); npass += 1; tree, lv, op, ints, nn = S.dfs([], limit=a.split, best_first=True); covers = set(S.covers); wits = list(S.wit); bd = [o for *_, o in op]
        log('pass %d target %d root %.4f split %d leaves %d int %d bounds %.2f..%.2f' % (npass, T, ob, len(op), lv, ints, min(bd or [0]), max(bd or [0]))); data = (st.co, st.b, st.par, R); byp = {tuple(p): nd for nd, p, _ in op}; sj = lambda p: P.apply_async(subjob, ((a.model, sol, npass, data, T, p, a.sub),)); jobs = [sj(p) for o, p in sorted([(o, p) for _, p, o in op], key=lambda t: t[0])]; last = time.time(); nj = 0
        while jobs and time.time() < end - 60 and len(covers) < 800:
            for J in jobs[:]:
                if not J.ready(): continue
                jobs.remove(J); path, tr, more, l, it, n2, cv, wt, sec = J.get(); nd = byp.pop(tuple(path)); nd.clear(); nd.update(tr); lv += l; nn += n2; ints += it; nj += 1; wits += wt; covers |= {frozenset(q) for q in cv}
                if more:
                    tb = {}
                    def walk(n, p):
                        if 'expr' in n: walk(n['left'], p + [(n['expr'], 'L', n['floor'])]); walk(n['right'], p + [(n['expr'], 'R', n['floor'])])
                        elif n.get('open') == 'time': tb[tuple(p)] = n
                    walk(nd, list(path))
                    for p, _ in more: byp[tuple(p)] = tb[tuple(p)]
                    jobs += [sj(p) for p, _ in more]
            if time.time() - last > 300: log('  pass %d: jobs done %d open %d leaves %d nodes %d int %d covers %d' % (npass, nj, len(jobs), lv, nn, ints, len(covers))); last = time.time()
            time.sleep(0.02)
        if jobs: P.terminate(); P = mp.Pool(a.procs)
        for s_ in wits:
            if len(s_) < 120: log('*** toll-feasible support of size', len(s_), s_); witness.exact_witness(net, TL, s_, 'out/best.sol')
        nw = 0
        for q in covers:
            i = st.cover(q)
            if i is not None: act.append(i); nw += 1
        log('pass %d ended: target %d, leaves %d nodes %d int %d open %d new covers %d' % (npass, T, lv, nn, ints, len(byp), nw)); st.save(act, 'out/store.json.gz')
        if wits: break
        if not byp and not ints:
            L = T + 1; log('tree complete: L = %d' % L); write2(a.out, st, tree, lp, rep, net, TL, lv, log, P); needroot = False
            if L > a.target: break
        else: needroot = nw > 0; rend = time.time() + 600
    P.terminate(); log('done L = %d' % L)
main() if __name__ == '__main__' else None
