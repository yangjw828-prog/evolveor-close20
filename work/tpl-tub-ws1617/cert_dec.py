"""One-round decomposition certificate: prices y on coupling rows, one exact branching tree per course.  Checked by chk_dec.py."""
import sys, os, time, json, gzip, argparse, pickle, subprocess, multiprocessing as mp, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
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
class SBlock:
    """conflict system of one student in the form expected by btree.Tree"""
    def __init__(s, C, h):
        s.v = h; a = [C.cid['a', h, v] for v in dict.fromkeys(C.cn[j][2] for j in C.scols[h])]; s.J = np.array(C.scols[h] + a); s.I = np.array(C.srows[h] + [C.rid['stu', h, C.cn[j][2]] for j in a]); s.M = C.M[s.I][:, s.J].tocsr(); s.lo = C.lo[s.I]; s.hi = C.hi[s.I]; s.int = np.ones(len(s.J), bool); s.typ = C.typ[s.J]; s.lk = np.zeros((0, 2), int)
def onest(task):
    h, u, lb, ub = task; B = SBlock(C, h); c = np.zeros(len(B.J), np.int64); c[:len(u)] = u; T = btree.Tree(B, c, lb[B.J], ub[B.J]); bd, tr = T.run(1 << 60, tl=60); rows = {}; e = export(C, B, tr, [], rows); return h, bd, T.nodes, e, list(rows), [cname(C.cn[j]) for j in B.J[:len(u)]]
def setup(path, group=True):
    global C
    C = core.get(path); core.slim(core.strengthen(C)); C.rid = {n: i for i, n in enumerate(C.rn) if n[0] == 'stu'}; return C
def make(yS, lb, ub, pool, eps=.02, tl=300, cutoff=121063, U={}):
    rc = np.rint(C.cost * S).astype(np.int64) - C.M.T.astype(np.int64) @ yS
    for h, u in U.items(): rc[C.scols[h]] -= u
    tasks = [(v, rc[C.cols[v]], lb[C.cols[v]], ub[C.cols[v]], eps, tl) for v in sorted(C.vs, key=lambda v: -len(C.cols[v]))]
    rows = {}; ref = lambda k: rows.setdefault(k, len(rows)); k = np.flatnonzero(yS); R = {'y': [[ref(('r', int(i))) for i in k], [int(z) for z in yS[k]]], 'trees': {}}; tot = sum(int(yS[i]) * int(C.hi[i]) for i in k)
    def ren(n):
        for q in ('y', 'f'):
            if q in n: n[q][0] = [mpk[i] for i in n[q][0]]
        for q in ('l', 'r'):
            if q in n: ren(n[q])
    for v, bd, b, nn, e, rl, tt in pool.imap_unordered(one, tasks):
        mpk = [ref(q) for q in rl]
        ren(e); R['trees'][str(v)] = e; tot += bd
        if b - bd / S > .05 or nn > 20 or tt > 30: print('  course', v, 'exact %.4f mip %.4f nodes %d %.0fs' % (bd / S, b, nn, tt), flush=True)
    if U: R['u'] = {}; R['st'] = {}
    for h, bd, nn, e, rl, js in pool.imap_unordered(onest, [(h, U[h], lb, ub) for h in U]):
        mpk = [ref(q) for q in rl]; ren(e); R['st'][str(h)] = e; R['u'][str(h)] = [js, [int(q) for q in U[h]]]; tot += bd
        if nn > 40: print('  student', h, 'nodes', nn, flush=True)
    return R, tot / S, [rkey(C, k[1]) if isinstance(k, tuple) else k for k in rows]
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--y', default='prev/full_lp.npz'); ap.add_argument('--eps', type=float, default=.02); ap.add_argument('--tl', type=float, default=300); a = ap.parse_args()
    setup(a.model); z = np.load(a.y if os.path.exists(a.y) else os.path.join(HERE, a.y)); y = np.zeros(C.m); y[np.flatnonzero(C.coup)[z['i']]] = z['v']; yS = np.rint(np.minimum(y, 0) * S).astype(np.int64); U = {}; k = 0
    for h in z['hard']: h = int(h); q = len(C.scols[h]); U[h] = np.rint(z['u'][k:k + q] * S).astype(np.int64); k += q
    print('priced rows', (yS != 0).sum(), 'students', len(U), flush=True)
    with mp.Pool(4) as pool: R, L, rows = make(yS, C.lb, C.ub, pool, a.eps, a.tl, U=U)
    print('exact bound (own arithmetic) %.6f' % L, flush=True); import mps
    json.dump({'model_sha256': mps.sha256(a.model), 'scale': S, 'cutoff': 121063, 'rows': rows, 'node': {'rounds': [R]}}, gzip.open('out/cert.json.gz', 'wt')); print('certificate MB', os.path.getsize('out/cert.json.gz') / 1e6, flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'chk_dec.py'), a.model, 'out/cert.json.gz'], capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-3000:]); open('out/check.json', 'w').write(r.stdout)
