"""One-round decomposition certificate: prices y on coupling rows, one exact branching tree per course.  Checked by chk_dec.py."""
import sys, os, time, json, gzip, argparse, pickle, subprocess, multiprocessing as mp, numpy as np
import core, blocks, btree
S = btree.S; HERE = os.path.dirname(os.path.abspath(__file__))
def cname(n): return '|'.join(map(str, n))
def rkey(C, i):
    n = C.rn[i]
    if n[0] == 'clq': return 'clq|' + '&'.join(cname(C.cn[j]) for j in C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]])
    return cname(n)
def export(C, B, t, act_of, rows):
    """tree with rows referred to by global key"""
    def ref(k): return rows.setdefault(k, len(rows))
    J = B.J
    def conv(n):
        if n[0] == 'b': return {'q': cname(C.cn[J[n[1]]]), 'k': n[2], 'l': conv(n[3][0]), 'r': conv(n[4][0])}
        yr, yl = n[1], n[2]; ids, val = [], []
        for i in np.flatnonzero(yr): ids.append(ref(('r', int(B.I[i])))); val.append(int(yr[i]))
        for q in np.flatnonzero(yl): x = C.cn[J[act_of[q][0]]]; ids.append(ref('lnk|%d|%d|%s' % x[1:])); val.append(int(yl[q]))
        return {'y' if n[0] == 'l' else 'f': [ids, val]}
    return conv(t)
def one(task):
    v, c, lb, ub, eps, tl = task; t = time.time(); B = blocks.Block(C, v); J = B.J; b, o, x = B.mip(c / S, lb, ub, tl=tl, gap=1e-3)
    T = btree.Tree(B, c, lb, ub); tgt = int(np.floor((b - eps) * S)) if b > -1e14 else 1 << 60; bd, tr = T.run(tgt, tl=tl); rows = {}; e = export(C, B, tr, [T.lk[q] for q in T.act], rows)
    return v, bd, b, T.nodes, e, list(rows), time.time() - t
def setup(path, group=True):
    global C
    C = core.get(path); core.strengthen(C) if group else None; C.ub[C.typ == 'c'] = np.inf; return C
def make(yS, lb, ub, pool, eps=.02, tl=300, cutoff=121063):
    rc = np.rint(C.cost * S).astype(np.int64) - C.M.T.astype(np.int64) @ yS; tasks = [(v, rc[C.cols[v]], lb[C.cols[v]], ub[C.cols[v]], eps, tl) for v in sorted(C.vs, key=lambda v: -len(C.cols[v]))]
    rows = {}; ref = lambda k: rows.setdefault(k, len(rows)); k = np.flatnonzero(yS); R = {'y': [[ref(('r', int(i))) for i in k], [int(z) for z in yS[k]]], 'trees': {}}; tot = sum(int(yS[i]) * int(C.hi[i]) for i in k)
    for v, bd, b, nn, e, rl, tt in pool.imap_unordered(one, tasks):
        mpk = [ref(q) for q in rl]
        def ren(n):
            for q in ('y', 'f'):
                if q in n: n[q][0] = [mpk[i] for i in n[q][0]]
            for q in ('l', 'r'):
                if q in n: ren(n[q])
        ren(e); R['trees'][str(v)] = e; tot += bd
        if b - bd / S > .05 or nn > 20 or tt > 30: print('  course', v, 'exact %.4f mip %.4f nodes %d %.0fs' % (bd / S, b, nn, tt), flush=True)
    return R, tot / S, [rkey(C, k[1]) if isinstance(k, tuple) else k for k in rows]
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--y', default='prev/full_lp.npz'); ap.add_argument('--eps', type=float, default=.02); ap.add_argument('--tl', type=float, default=300); a = ap.parse_args()
    setup(a.model); y = np.zeros(C.m)
    if a.y.endswith('.pkl'): y[np.flatnonzero(C.coup)] = pickle.load(open(a.y, 'rb'))['y']
    else: y[:] = np.load(a.y)['y'][:C.m]
    yS = np.rint(np.minimum(y, 0) * C.coup * S).astype(np.int64); yS[np.abs(yS) < 2] = 0; print('priced rows', (yS != 0).sum(), flush=True)
    with mp.Pool(4) as pool: R, L, rows = make(yS, C.lb, C.ub, pool, a.eps, a.tl)
    print('exact bound (own arithmetic) %.6f' % L, flush=True); import mps
    json.dump({'model_sha256': mps.sha256(a.model), 'scale': S, 'cutoff': 121063, 'rows': rows, 'node': {'rounds': [R]}}, gzip.open('out/cert.json.gz', 'wt')); print('certificate MB', os.path.getsize('out/cert.json.gz') / 1e6, flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'chk_dec.py'), a.model, 'out/cert.json.gz'], capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-3000:]); open('out/check.json', 'w').write(r.stdout)
