"""Branch and bound for one course block with integer (scaled) dual certificates at every leaf.

Scale S = 2^20.  A leaf stores integer multipliers for the block rows and the links x<=n (y>0: lower side, y<0: upper side).
The leaf value is recomputed in integer arithmetic; the float LP only proposes multipliers.
"""
import time, heapq, numpy as np, scipy.sparse as sp, highspy
import blocks
S = 1 << 20; inf = float('inf')

class Tree:
    def __init__(s, B, cS, lb, ub):
        """B: blocks.Block, cS: int64 scaled costs, lb/ub: float box"""
        s.B = B; s.c = cS.astype(np.int64); s.lb = lb.copy(); s.ub = ub.copy(); M = B.M; s.MT = M.T.tocsr().astype(np.int64); s.lo = B.lo; s.hi = B.hi
        lk = B.lk; s.lk = lk[(ub[lk[:, 0]] > 0) & (lb[lk[:, 1]] < 1)] if len(lk) else lk.reshape(-1, 2); s.on = np.zeros(len(s.lk), bool); s.act = []
        s.h = blocks.passlp(M, cS / S, B.lo, B.hi, lb, ub); s.cur = (lb.copy(), ub.copy()); s.nlp = 0
        s.kc = np.flatnonzero(B.typ == 'c'); s.kd = np.flatnonzero(B.typ == 'd'); s.Mc = M.tocsc(); s.inc = inf; s.incx = None
    def setbox(s, lb, ub):
        d = np.flatnonzero((lb != s.cur[0]) | (ub != s.cur[1]))
        if len(d): s.h.changeColsBounds(len(d), d.astype(np.int32), lb[d], ub[d]); s.cur = (lb.copy(), ub.copy())
    def solve(s, lb, ub, itlim=None):
        s.setbox(lb, ub); s.h.setOptionValue('simplex_iteration_limit', itlim or 2147483647)
        while True:
            s.h.run(); s.nlp += 1; st = str(s.h.getModelStatus())
            if 'kInfeasible' in st: return 'inf', None, inf
            x = np.array(s.h.getSolution().col_value)
            if itlim: return 'lim', None, s.h.getInfo().objective_function_value
            if 'kOptimal' not in st: s.h.clearSolver(); s.h.run(); st = str(s.h.getModelStatus()); assert 'kOptimal' in st, st; x = np.array(s.h.getSolution().col_value)
            if not len(s.lk): break
            add = np.flatnonzero((x[s.lk[:, 0]] - x[s.lk[:, 1]] > 1e-6) & ~s.on)
            if not len(add): break
            for q in add: i, k = s.lk[q]; s.h.addRow(0., inf, 2, np.array([i, k], np.int32), np.array([-1., 1.])); s.act.append(q)
            s.on[add] = True
        return 'opt', x, s.h.getInfo().objective_function_value
    def leaf(s, lb, ub, ray=False):
        """integer multipliers from the current LP duals and the exact value over the box"""
        B = s.B; m = len(B.lo)
        d = np.array(s.h.getDualRay()[2] if ray else s.h.getSolution().row_dual); y = np.rint(d * S).astype(np.int64); yr, yl = y[:m].copy(), np.maximum(y[m:], 0)
        yr[(yr > 0) & np.isinf(B.lo)] = 0; yr[(yr < 0) & np.isinf(B.hi)] = 0
        return s.value(yr, yl, lb, ub, ray)
    def value(s, yr, yl, lb, ub, ray=False):
        B = s.B; c = np.zeros_like(s.c) if ray else s.c; r = c - s.MT @ yr
        if len(yl): q = s.lk[np.array(s.act[:len(yl)])]; np.add.at(r, q[:, 0], yl); np.add.at(r, q[:, 1], -yl)
        for j in np.flatnonzero((r < 0) & np.isinf(ub)):      # repair columns without a finite upper bound (c, d)
            K = s.Mc; rows = K.indices[K.indptr[j]:K.indptr[j + 1]]; val = K.data[K.indptr[j]:K.indptr[j + 1]].astype(np.int64)
            for i, a in zip(rows, val):
                if r[j] >= 0: break
                if a * yr[i] > 0: dl = min(-r[j], abs(yr[i])) if abs(a) == 1 else abs(yr[i]); sg = np.sign(yr[i]); yr[i] -= sg * dl; k0, k1 = B.M.indptr[i], B.M.indptr[i + 1]; r[B.M.indices[k0:k1]] += (sg * dl * B.M.data[k0:k1]).astype(np.int64)
            assert r[j] >= 0
        v = int((yr[yr > 0] * B.lo[yr > 0].astype(np.int64)).sum()) + int((yr[yr < 0] * B.hi[yr < 0].astype(np.int64)).sum())
        p = r > 0; n = r < 0; v += int((r[p] * lb[p].astype(np.int64)).sum()) + int((r[n] * ub[n].astype(np.int64)).sum())
        return v, yr, yl, r
    def run(s, target, tl=600, maxn=100000, verbose=False, sb=8):
        """prove min >= target (scaled int). Returns (bound, tree). tree: ('b', j, k, left, right) | ('l', {row: y}, {(x, n): y})"""
        B = s.B; t0 = time.time(); s.nodes = 0; typ = B.typ; pc = {}; rank = {'n': 0, 'b': 0, 'w': 1, 'x': 2, 'z': 3}
        root = [None]; stack = [(s.lb.copy(), s.ub.copy(), root, 0)]; bound = None
        while stack:
            lb, ub, slot, dep = stack.pop(); s.nodes += 1; st, x, obj = s.solve(lb, ub)
            if st == 'inf':
                v, yr, yl, r = s.leaf(lb, ub, True); 
                if v > 0: slot[0] = ('f', yr, yl); continue
                raise RuntimeError('no exact Farkas proof')
            v, yr, yl, r = s.leaf(lb, ub); f = np.abs(x - np.rint(x)); f[~B.int] = 0; fr = np.flatnonzero(f > 1e-6)
            done = v >= target or not len(fr) or time.time() - t0 > tl or s.nodes > maxn
            if not len(fr) and obj < s.inc: s.inc = obj; s.incx = np.rint(x)
            if done: slot[0] = ('l', yr, yl, v); bound = v if bound is None else min(bound, v); continue
            g = min(rank.get(typ[j], 4) for j in fr); cand = [j for j in fr if rank.get(typ[j], 4) == g]; best = None
            cand.sort(key=lambda j: -min(f[j], .5) * (1 + sum(pc.get((j, d), (0, 1))[0] / pc.get((j, d), (0, 1))[1] for d in (0, 1))))
            bas = s.h.getBasis(); sc = []
            for j in cand[:sb if dep < 12 else 2]:
                k = np.floor(x[j]); val = []
                for d in (0, 1):
                    l2, u2 = lb.copy(), ub.copy()
                    if d: l2[j] = k + 1
                    else: u2[j] = k
                    s.h.setBasis(bas); q, _, o = s.solve(l2, u2, 60); dv = min((o if q == 'lim' else 1e6) - obj, target / S - obj + 1); val.append(max(dv, 1e-6)); w = pc.get((j, d), (0., 0)); pc[j, d] = (w[0] + max(dv, 0), w[1] + 1)
                sc.append((val[0] * val[1], j, val))
            s.h.setBasis(bas); _, j, val = max(sc); k = int(np.floor(x[j])); L, R = [None], [None]; slot[0] = ['b', int(j), k, L, R]; ch = []
            for d, sl in ((0, L), (1, R)):
                l2, u2 = lb.copy(), ub.copy()
                if d: l2[j] = k + 1
                else: u2[j] = k
                ch.append((l2, u2, sl, dep + 1))
            stack += ch if val[0] > val[1] else ch[::-1]
            if verbose and s.nodes % 50 == 0: print('   ', B.v, 'nodes', s.nodes, 'open', len(stack), 'bound %.3f' % ((bound or 0) / S), '%.0fs' % (time.time() - t0), flush=True)
        return (bound if bound is not None else 1 << 60), root[0]
