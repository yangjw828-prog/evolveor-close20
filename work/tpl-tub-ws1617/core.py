"""Clique-strengthened aggregated model as plain arrays, with a compact dump for reuse."""
import sys, os, pickle, lzma, collections
import numpy as np, scipy.sparse as sp
dd = collections.defaultdict; inf = float('inf')

class Core: pass

def build(path):
    import subprocess
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'networkx'], check=True)
    import networkx as nx, agg, lpm, check_primal
    A = agg.load(path); L = lpm.build(A); C = Core()
    keep = [k for k, n in enumerate(L.rn) if n[0] != 'conf']; mapk = -np.ones(len(L.rn), int); mapk[keep] = range(len(keep))
    ri = mapk[np.array(L.ri)]; ok = ri >= 0; L.rj = list(np.array(L.rj)[ok]); L.rv = list(np.array(L.rv)[ok]); L.ri = list(ri[ok])
    for f in ('rn', 'lo', 'hi'): setattr(L, f, [getattr(L, f)[k] for k in keep])
    bys = dd(set); ncl = 0
    for s, S, i in A.conf: bys[s].add(S)
    for s, D in sorted(bys.items()):
        D = [S for S in D if len({v for v, P in S}) > 1]
        if not D: continue
        G = nx.Graph()
        for S in D: G.add_edges_from((p, q) for p in S for q in S if p < q)
        for v in {v for S in D for v, P in S}:
            ps = [(v, P) for P in A.sv[s, v]]; G.add_edges_from((p, q) for p in ps for q in ps if p < q)
        for K in sorted(map(sorted, nx.find_cliques(G))):
            if len({v for v, P in K}) > 1: L.row(('clq', s, ncl), [(('x', s, v, P), 1) for v, P in K], -inf, 1); ncl += 1
    xo = check_primal.read_sol(A.m, path.replace('.mps.gz', '.sol.gz')); C.inc = lpm.project(A, L, xo)
    C.cn = L.cn; C.rn = L.rn; C.cost = np.array(L.c, float); C.lb = np.array(L.l, float); C.ub = np.array(L.u, float); C.isint = np.array(L.int, bool)
    C.lo = np.array(L.lo, float); C.hi = np.array(L.hi, float); C.M = sp.csr_matrix((np.array(L.rv, float), (L.ri, L.rj)), shape=(len(L.rn), len(L.cn)))
    C.gv = dict(A.gv); C.T = dict(L.T); C.slots = {P: A.slots(P) for n in L.cn if n[0] in 'nxz' for P in [n[-1]]}
    return C

def dump(C, f):
    with lzma.open(f, 'wb', preset=6) as h: pickle.dump(C.__dict__, h, 4)

def load(f):
    C = Core(); C.__dict__.update(pickle.load(lzma.open(f, 'rb'))); return finish(C)

def get(path):
    for f in ('prev/core.xz', 'out/core.xz'):
        if os.path.exists(f): return load(f)
    C = build(path); os.makedirs('out', exist_ok=True); dump(C, 'out/core.xz'); return finish(C)

def finish(C):
    C.n = len(C.cn); C.m = len(C.rn); C.rset = set(C.rn); cid = C.cid = {n: j for j, n in enumerate(C.cn)}
    C.blk = np.array([C.gv[n[1]] if n[0] in 'czm' else (n[2] if n[0] in 'xa' else n[1]) for n in C.cn]); C.typ = np.array([n[0] for n in C.cn])
    M = C.M; rows = np.repeat(np.arange(C.m), np.diff(M.indptr)); b = C.blk[M.indices]
    first = b[M.indptr[:-1].clip(max=len(b) - 1)]; C.coup = np.zeros(C.m, bool); C.coup[rows[b != first[rows]]] = True; C.rblk = np.where(C.coup, -1, first)
    assert all(C.rn[i][0] in ('clq', 'room') for i in np.flatnonzero(C.coup))
    C.vs = sorted(C.T); C.cols = {v: np.flatnonzero(C.blk == v) for v in C.vs}; C.own = {v: np.flatnonzero(C.rblk == v) for v in C.vs}
    C.scols = dd(list); C.srows = dd(list)
    for j, n in enumerate(C.cn):
        if n[0] == 'x': C.scols[n[1]].append(j)
    for i, n in enumerate(C.rn):
        if n[0] == 'clq': C.srows[n[1]].append(i)
    C.scols = dict(C.scols); C.srows = dict(C.srows)
    lk = []
    for j, n in enumerate(C.cn):
        k = cid.get(('n', n[2], n[3])) if n[0] == 'x' else cid.get(('n', C.gv[n[1]], n[2])) if n[0] == 'z' else None
        if k is not None: lk.append((j, k))
        else: assert n[0] != 'x'
    C.links = np.array(lk); C.U = float(C.cost @ C.inc); act = M @ C.inc; assert (act >= C.lo).all() and (act <= C.hi).all() and (C.inc <= C.ub).all()
    return C

if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); C = get(sys.argv[1]); print('cols', C.n, 'rows', C.m, 'coupling', C.coup.sum(), 'links', len(C.links), 'U', C.U, collections.Counter(C.typ), collections.Counter(n[0] for n in C.rn), os.path.getsize('out/core.xz'), flush=True)

def strengthen(C):
    """Group rows: extra columns m[g,P] = 1 iff every member of g takes P.  m <= x_s for all members, c_g + sum_P m >= 1.
    Valid: if no period is shared by all members, some member is unassigned (c >= a) or two periods are used (c >= sum z - 1)."""
    mem = dd(set); opt = dd(set)
    for n in C.rn:
        if n[0] == 'grp': mem[n[1]].add(n[2]); opt[n[1], n[2]].add(n[3])
    xo = dd(set)
    for n in C.cn:
        if n[0] == 'x': xo[n[1], n[2]].add(n[3])
    ri, rj, rv, rn, lo, cn, inc = [], [], [], [], [], [], []; n0 = C.n; m0 = C.m; cid = C.cid
    for g in sorted(mem):
        v = C.gv[g]; ss = sorted(mem[g]); assert all(opt[g, s] == xo[s, v] for s in ss) and all(('gpen', g, s) in C.rset for s in ss)
        com = sorted(set.intersection(*(xo[s, v] for s in ss))); r = m0 + len(rn); rn.append(('gall', g)); lo.append(1.); ri.append(r); rj.append(cid['c', g]); rv.append(1.); 
        for P in com:
            j = n0 + len(cn); cn.append(('m', g, P)); ri.append(r); rj.append(j); rv.append(1.); inc.append(min(C.inc[cid['x', s, v, P]] for s in ss))
            for s in ss: q = m0 + len(rn); rn.append(('gm', g, s, P)); lo.append(0.); ri += [q, q]; rj += [cid['x', s, v, P], j]; rv += [1., -1.]
    k, q = len(cn), len(rn); E = sp.csr_matrix((rv, (np.array(ri) - m0, rj)), shape=(q, n0 + k)); C.M = sp.vstack([sp.hstack([C.M, sp.csr_matrix((m0, k))]).tocsr(), E]).tocsr()
    C.cn += cn; C.rn += rn; C.lo = np.r_[C.lo, lo]; C.hi = np.r_[C.hi, np.full(q, inf)]; C.cost = np.r_[C.cost, np.zeros(k)]; C.lb = np.r_[C.lb, np.zeros(k)]; C.ub = np.r_[C.ub, np.ones(k)]; C.isint = np.r_[C.isint, np.zeros(k, bool)]; C.inc = np.r_[C.inc, inc]
    return finish(C)

def slim(C):
    """For groups of at most two members the rows grp/gone/gpen are implied by gm/gall: drop them (and the z columns)."""
    size = collections.Counter(); seen = set()
    for n in C.rn:
        if n[0] == 'grp' and (n[1], n[2]) not in seen: seen.add((n[1], n[2])); size[n[1]] += 1
    small = {g for g, k in size.items() if k <= 2}; keep = np.array([not (n[0] in ('grp', 'gone', 'gpen') and n[1] in small) for n in C.rn])
    C.M = C.M[np.flatnonzero(keep)].tocsr(); C.rn = [n for n, k in zip(C.rn, keep) if k]; C.lo = C.lo[keep]; C.hi = C.hi[keep]
    for j, n in enumerate(C.cn):
        if n[0] == 'z' and n[1] in small: C.ub[j] = 0; C.inc[j] = 0
    C.ub[C.typ == 'c'] = np.inf
    for i, n in enumerate(C.rn):            # slots without any room column: no tutorial, no student
        if n[0] in ('amt', 'cap'):
            J = C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]]
            if not any(C.typ[j] == 'w' for j in J): assert C.hi[i] == 0 or n[0] == 'cap'; C.ub[J] = 0
        if n[0] == 'room': J = C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]]; assert C.hi[i] == 1; C.ub[J] = np.minimum(C.ub[J], 1)
    return finish(C)
