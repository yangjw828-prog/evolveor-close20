"""Joint course blocks: how much does a cluster of courses gain over its separate courses at given prices?
Block of a set V: own rows of all courses in V, links x<=n, and every coupling row restricted to the columns of V.
Coupling rows with all columns in V are not priced (their multiplier is 0)."""
import sys, os, time, json, argparse, multiprocessing as mp, numpy as np, scipy.sparse as sp, highspy
import core, blocks, btree
inf = float('inf')
def load_y(C, f):
    z = np.load(f); y = np.zeros(C.m); y[np.flatnonzero(C.coup)[z['i']]] = np.minimum(z['v'], 0); U = {}; k = 0
    for h in z['hard']: h = int(h); q = len(C.scols[h]); U[h] = z['u'][k:k + q]; k += q
    return y, U
class Joint:
    """same interface as blocks.Block for a set of courses"""
    def __init__(s, C, V, extra=()):
        s.v = tuple(V); s.J = np.sort(np.concatenate([C.cols[v] for v in V])); inn = np.zeros(C.n, bool); inn[s.J] = True; own = np.concatenate([C.own[v] for v in V]); cp = np.flatnonzero(C.coup); cnt = np.diff(C.M.tocsr().indptr)
        MJ = C.M[:, s.J].tocsr(); k = np.diff(MJ.indptr); s.part = cp[(k[cp] >= 2)]; s.inner = cp[(k[cp] >= 2) & (k[cp] == cnt[cp])]; s.I = np.r_[own, s.part]; s.M = MJ[s.I].tocsr(); s.lo = C.lo[s.I]; s.hi = C.hi[s.I]
        s.int = C.isint[s.J]; s.typ = C.typ[s.J]; pos = -np.ones(C.n, int); pos[s.J] = np.arange(len(s.J)); l = C.links; l = l[inn[l[:, 0]] & (C.typ[l[:, 0]] == 'x') & (C.lb[l[:, 1]] < 1)]; s.lk = np.stack([pos[l[:, 0]], pos[l[:, 1]]], 1) if len(l) else np.zeros((0, 2), int)
    mip = blocks.Block.mip; lp = blocks.Block.lp
def sepval(task):
    v, tl = task; B = blocks.Block(C, v); b, o, x = B.mip(RC[B.J], C.lb[B.J], C.ub[B.J], tl=tl, gap=1e-3); return v, b, o, x
def joint(task):
    nm, V, tl = task; t = time.time(); B = Joint(C, V); y2 = y.copy(); y2[B.inner] = 0; c = (C.cost - C.M.T @ y2)[B.J]
    for h, u in U.items(): c = c - np.bincount(np.searchsorted(B.J, [j for j in C.scols[h] if C.blk[j] in V]), [u[i] for i, j in enumerate(C.scols[h]) if C.blk[j] in V], len(B.J)) if any(C.blk[j] in V for j in C.scols[h]) else c
    k = y[B.inner].sum(); r = B.lp(c, C.lb[B.J], C.ub[B.J], tl=tl); l = r[0]; tq = time.time() - t; b, o, x = B.mip(c, C.lb[B.J], C.ub[B.J], tl=tl, gap=.02); inc = float(c @ C.inc[B.J])
    return nm, V, len(B.J), len(B.I), (l or -inf) - k, b - k, o - k, inc - k, tq, time.time() - t
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); ap.add_argument('--resume'); ap.add_argument('--y', default='best_b.npz'); ap.add_argument('--tl', type=float, default=2400); ap.add_argument('--sets', required=True); a = ap.parse_args(); t0 = time.time(); os.makedirs('out', exist_ok=True)
    say = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
    C = core.slim(core.strengthen(core.get(a.model))); y, U = load_y(C, os.path.join(os.path.dirname(os.path.abspath(__file__)), a.y)); RC = C.cost - C.M.T @ y
    for h, u in U.items(): RC[C.scols[h]] -= u
    sets = [[int(q) for q in s.split(',')] for s in a.sets.split('/')]; need = sorted({v for s in sets for v in s}, key=lambda v: -len(C.cols[v])); val = {}
    with mp.Pool(4) as P:
        for v, b, o, x in P.imap_unordered(sepval, [(v, 600) for v in need]): val[v] = b; say('course', v, 'min %.4f' % b, 'incumbent excess %.3f' % (RC[C.cols[v]] @ C.inc[C.cols[v]] - b))
        for nm, V, n, m, l, b, o, inc, tq, tt in P.imap_unordered(joint, [(i, V, a.tl) for i, V in enumerate(sets)], 1):
            q = sum(val[v] for v in V); say('SET', V, 'cols %d rows %d' % (n, m), 'separate %.3f | joint LP %+.3f bound %+.3f best %+.3f incumbent %+.3f' % (q, l - q, b - q, o - q, inc - q), 'lp %.0fs all %.0fs' % (tq, tt))
