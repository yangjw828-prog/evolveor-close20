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
    C.n = len(C.cn); C.m = len(C.rn); cid = C.cid = {n: j for j, n in enumerate(C.cn)}
    C.blk = np.array([C.gv[n[1]] if n[0] in 'cz' else (n[2] if n[0] in 'xa' else n[1]) for n in C.cn]); C.typ = np.array([n[0] for n in C.cn])
    M = C.M; rows = np.repeat(np.arange(C.m), np.diff(M.indptr)); b = C.blk[M.indices]
    first = b[M.indptr[:-1].clip(max=len(b) - 1)]; C.coup = np.zeros(C.m, bool); C.coup[rows[b != first[rows]]] = True; C.rblk = np.where(C.coup, -1, first)
    assert all(C.rn[i][0] in ('clq', 'room') for i in np.flatnonzero(C.coup))
    C.vs = sorted(C.T); C.cols = {v: np.flatnonzero(C.blk == v) for v in C.vs}; C.own = {v: np.flatnonzero(C.rblk == v) for v in C.vs}
    lk = []
    for j, n in enumerate(C.cn):
        k = cid.get(('n', n[2], n[3])) if n[0] == 'x' else cid.get(('n', C.gv[n[1]], n[2])) if n[0] == 'z' else None
        if k is not None: lk.append((j, k))
        elif n[0] in 'xz': C.ub[j] = 0 if n[0] == 'x' else C.ub[j]      # no tutorial can cover this option
    C.links = np.array(lk); C.U = float(C.cost @ C.inc); act = M @ C.inc; assert (act >= C.lo).all() and (act <= C.hi).all() and (C.inc <= C.ub).all()
    return C

if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); C = get(sys.argv[1]); print('cols', C.n, 'rows', C.m, 'coupling', C.coup.sum(), 'links', len(C.links), 'U', C.U, collections.Counter(C.typ), collections.Counter(n[0] for n in C.rn), os.path.getsize('out/core.xz'), flush=True)
