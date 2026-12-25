"""Strengthened master LP + exact-form Lagrangian bound from per-course MIPs.

Coupling rows (student cliques over >= 2 courses, room rows over >= 2 courses) are priced with y <= 0:
    L(y) = sum_i y_i * hi_i + sum_v MIP_v(c - A'y).
Any y <= 0 gives a valid bound. Each block value also gives the valid row (c - A'y)_v x_v >= MIP_v.
"""
import sys, os, time, json, pickle, argparse, collections, multiprocessing as mp, queue
import subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'networkx'], check=True)
import numpy as np, scipy.sparse as sp, networkx as nx, highspy
import agg, lpm, check_primal
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume')
ap.add_argument('--blocktime', type=float, default=150); ap.add_argument('--blockevery', type=int, default=1); a = ap.parse_args()
t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
dd = collections.defaultdict; inf = float('inf')
A = agg.load(a.model); L = lpm.build(A)
# replace time rows by all maximal cliques of each student's conflict graph
edges = dd(set); opts = dd(list)
for (s, v), o in A.sv.items(): opts[s] += [(v, P) for P in o]
keep = [k for k, n in enumerate(L.rn) if n[0] != 'conf']; mapk = -np.ones(len(L.rn), int); mapk[keep] = range(len(keep))
ri = mapk[np.array(L.ri)]; ok = ri >= 0; L.rj = list(np.array(L.rj)[ok]); L.rv = list(np.array(L.rv)[ok]); L.ri = list(ri[ok])
for f in ('rn', 'lo', 'hi'): setattr(L, f, [getattr(L, f)[k] for k in keep])
bys = dd(set)
for s, S, i in A.conf: bys[s].add(S)
ncl = 0; mixed = 0
for s, D in sorted(bys.items()):
    D = [S for S in D if len({v for v, P in S}) > 1]
    if not D: continue
    G = nx.Graph()
    for S in D: G.add_edges_from((p, q) for p in S for q in S if p < q)
    for v in {v for S in D for v, P in S}:
        ps = [(v, P) for P in A.sv[s, v]]; G.add_edges_from((p, q) for p in ps for q in ps if p < q)
    for K in sorted(map(sorted, nx.find_cliques(G))):
        if len({v for v, P in K}) > 1: L.row(('clq', s, ncl), [(('x', s, v, P), 1) for v, P in K], -inf, 1); ncl += 1; mixed += len({v for v, P in K}) < len(K)
say('cliques', ncl, 'with several options of one course', mixed, 'rows', len(L.rn))
xo = check_primal.read_sol(A.m, a.model.replace('.mps.gz', '.sol.gz')); yo = lpm.project(A, L, xo)
nc = len(L.cn); cost = np.array(L.c, float); U = float(cost @ yo)
blk = np.array([A.gv[n[1]] if n[0] in 'cz' else (n[2] if n[0] in 'xa' else n[1]) for n in L.cn])
M0 = sp.csr_matrix((np.array(L.rv, float), (L.ri, L.rj)), shape=(len(L.rn), nc)); lo0 = np.array(L.lo, float); hi0 = np.array(L.hi, float)
act = M0 @ yo; assert (act >= lo0).all() and (act <= hi0).all(); say('U', U, 'incumbent satisfies all clique rows')
rb = [set(blk[M0.indices[M0.indptr[i]:M0.indptr[i + 1]]]) for i in range(M0.shape[0])]; coup = np.array([len(b) > 1 for b in rb]); say('coupling rows', collections.Counter(L.rn[i][0] for i in np.flatnonzero(coup)))
assert all(L.rn[i][0] in ('clq', 'room') for i in np.flatnonzero(coup))
own = dd(list)
for i, b in enumerate(rb):
    if len(b) == 1: own[next(iter(b))].append(i)
cols = {v: np.flatnonzero(blk == v) for v in sorted(A.T)}
lb0 = np.array(L.l, float); ub0 = np.array(L.u, float); isint = np.array(L.int, bool)
# implied links x <= n, z <= n
links = []
for j, n in enumerate(L.cn):
    if n[0] == 'x': k = L.cid.get(('n', n[2], n[3]))
    elif n[0] == 'z': k = L.cid.get(('n', A.gv[n[1]], n[2]))
    else: continue
    if k is not None and lb0[k] < 1: links.append((j, k))
    elif k is None: say('option without n', n)
links = np.array(links); inlp = np.zeros(len(links), bool); say('links', len(links))
state = {'cuts': [], 'links': [], 'best': -inf, 'y': None}
def mk(M, c, lo, hi, l, u, ints=None):
    h = highspy.Highs(); h.setOptionValue('output_flag', False); lp = highspy.HighsLp(); C = M.tocsc()
    lp.num_col_ = M.shape[1]; lp.num_row_ = M.shape[0]; lp.col_cost_ = c; lp.col_lower_ = l; lp.col_upper_ = u; lp.row_lower_ = lo; lp.row_upper_ = hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = C.indptr; lp.a_matrix_.index_ = C.indices; lp.a_matrix_.value_ = C.data
    if ints is not None: lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in ints]
    h.passModel(lp); return h
H = mk(M0, cost, lo0, hi0, lb0, ub0)
def addrows(rows):   # rows: (idx, val, lo, hi)
    for ix, vl, l, u in rows: H.addRow(l, u, len(ix), np.asarray(ix, dtype=np.int32), np.asarray(vl, dtype=float))
def addlinks(k):
    k = [q for q in k if not inlp[q]]; inlp[k] = True; state['links'] += [tuple(map(int, links[q])) for q in k]
    addrows([(links[q], [-1., 1.], 0., inf) for q in k]); return len(k)
if os.path.exists('prev/state.pkl'):
    st = pickle.load(open('prev/state.pkl', 'rb')); lk = {tuple(q): i for i, q in enumerate(map(tuple, links))}
    addlinks([lk[tuple(q)] for q in st['links']])
    for c in st['cuts']: addrows([(c[1], c[2], c[3], inf)])
    state['cuts'] = st['cuts']; say('resumed links', len(st['links']), 'cuts', len(st['cuts']), 'best', st['best'])
def racer(meth, q):
    t = time.time(); H.setOptionValue('threads', 1); bf = None
    if meth == 'simplex': H.setOptionValue('solver', 'simplex'); H.setOptionValue('simplex_strategy', 1)
    else: H.clearSolver(); H.setOptionValue('solver', meth); H.setOptionValue('run_crossover', 'on' if meth == 'ipm' else 'off'); H.setOptionValue('ipm_optimality_tolerance', 1e-9)
    H.run(); st = str(H.getModelStatus()); s = H.getSolution()
    if meth != 'ipx' and 'kOptimal' in st: bf = 'bas-' + meth; H.writeBasis(bf)
    q.put((meth, st, H.getInfo().objective_function_value, time.time() - t, np.array(s.col_value), np.array(s.row_dual), bf)); q.close(); q.join_thread(); os._exit(0)
def solve(first):
    q = mp.Queue(); ps = [mp.Process(target=racer, args=(k, q)) for k in (('ipm',) if first else ('simplex', 'ipm'))]; [p.start() for p in ps]; r = None
    while any(p.is_alive() for p in ps) or not q.empty():
        try: z = q.get(timeout=5)
        except queue.Empty:
            if left() < 60: break
            continue
        say('LP', z[0], z[1], round(z[2], 4), '%.0fs' % z[3])
        if 'kOptimal' in z[1]: r = z; break
    [p.terminate() for p in ps]; [p.join() for p in ps]
    if r and r[6]: H.readBasis(r[6])
    return r
def block(task):
    v, c, tl = task; J = cols[v]; I = own[v]; t = time.time()
    M = M0[I][:, J].tocsr(); pos = {j: k for k, j in enumerate(J)}
    lk = [(pos[j], pos[k]) for j, k in links if blk[j] == v and L.cn[j][0] == 'x'] if L.T[v] <= 12 else []
    lo, hi = lo0[I], hi0[I]
    if lk:
        E = sp.csr_matrix(([-1.] * len(lk) + [1.] * len(lk), (list(range(len(lk))) * 2, [p for p, _ in lk] + [q for _, q in lk])), shape=(len(lk), len(J)))
        M = sp.vstack([M, E]).tocsr(); lo = np.r_[lo, np.zeros(len(lk))]; hi = np.r_[hi, np.full(len(lk), inf)]
    h = mk(M, c, lo, hi, lb0[J], ub0[J], isint[J]); h.setOptionValue('threads', 1); h.setOptionValue('time_limit', tl); h.setOptionValue('mip_rel_gap', 0.); h.setOptionValue('mip_abs_gap', 5e-3)
    h.run(); inf_ = h.getInfo(); return v, inf_.mip_dual_bound, inf_.objective_function_value, time.time() - t, (np.array(h.getSolution().col_value) if inf_.primal_solution_status == 2 else None)
def save():
    pickle.dump(state, open('out/state.tmp', 'wb')); os.replace('out/state.tmp', 'out/state.pkl')
    json.dump({'best_float_bound': state['best'], 'U': U}, open('out/progress.json', 'w'))
rnd = 0
while left() > 300:
    r = solve(rnd == 0)
    if r is None: break
    x, du = r[4], r[5]; rnd += 1; say('round', rnd, 'LP', round(r[2], 4))
    viol = x[links[:, 0]] - x[links[:, 1]]; add = np.flatnonzero((viol > 1e-4) & ~inlp); addn = addlinks(add[np.argsort(-viol[add])][:40000]); say('links added', addn)
    if addn > 500 and rnd < 12: save(); continue
    y = np.minimum(du[:M0.shape[0]], 0) * coup; y = np.round(y * 2**20) / 2**20; y[np.abs(y) < 1e-7] = 0
    rc = cost - M0.T @ y; const = float((y * np.where(coup, hi0, 0)).sum())
    tl = min(a.blocktime * (1 if rnd < 20 else 2), max(30, left() / 6)); tasks = sorted([(v, rc[cols[v]], tl) for v in cols], key=lambda t: -len(t[1])); tot = const; new = []; rep = []
    with mp.Pool(4) as pool:
        for v, b, o, tt, sol in pool.imap_unordered(block, tasks):
            lpv = float(rc[cols[v]] @ x[cols[v]]); cc = rc[cols[v]]; b = b if abs(b) < 1e15 else -1e6; tot += b; rep.append((b - lpv, v, o - b, tt))
            if b - lpv > 0.02: nz = np.flatnonzero(rc[cols[v]]); new.append((int(v), cols[v][nz].astype(np.int32), rc[cols[v]][nz], b - 1e-6))
    addrows([(c[1], c[2], c[3], inf) for c in new]); state['cuts'] += new
    if tot > state['best']: state['best'] = tot; state['y'] = {(L.rn[i][:2] if L.rn[i][0] == 'room' else (L.rn[i][1], tuple(L.cn[j] for j in M0.indices[M0.indptr[i]:M0.indptr[i+1]]))): float(y[i]) for i in np.flatnonzero(y)}
    say('LAGRANGE', round(tot, 3), 'best', round(state['best'], 3), 'U', U, 'cuts', len(state['cuts'])); rep.sort(reverse=True)
    print('   gain v:gain/unsolved gap/time', ' '.join('%d:%.2f/%.2f/%.0f' % (v, g, u, t) for g, v, u, t in rep if g > .02 or u > .02)[:1800], flush=True); save()
    if not new and not addn: say('converged'); break
