"""Branch and bound with Lagrangian decomposition bounds for a block of courses (or the whole model); produces proofs for chk_dec.py."""
import sys, os, time, heapq, numpy as np, scipy.sparse as sp
import core, blocks, btree, engine, ascend, cert_dec
S = btree.S; inf = float('inf')
def subcore(C, V, cost, lb, ub):
    """the block of the courses V as a model of its own; coupling rows are restricted to its columns"""
    D = core.Core(); J = np.sort(np.concatenate([C.cols[v] for v in V])); own = np.concatenate([C.own[v] for v in V]); cp = np.flatnonzero(C.coup); MJ = C.M[:, J].tocsr(); k = np.diff(MJ.indptr); full = np.diff(C.M.indptr); part = cp[k[cp] >= 2]; I = np.sort(np.r_[own, part])
    D.M = MJ[I].tocsr(); D.lo = np.where(np.isin(I, part), -inf, C.lo[I]); D.hi = C.hi[I]; key = 'sub|' + ','.join(map(str, V)) + '|'; D.rn = [C.rn[i] if not (C.coup[i] and C.rn[i][0] == 'room' and k[i] < full[i]) else ('room', C.rn[i][1], key) for i in I]
    D.cn = [C.cn[j] for j in J]; D.cost = cost[J].copy(); D.lb, D.ub = lb[J].copy(), ub[J].copy(); D.isint = C.isint[J]; D.inc = C.inc[J]; D.gv = C.gv; D.T = {v: C.T[v] for v in V}; D.slots = C.slots; D.glob = J; core.finish(D); D.rid = {n: i for i, n in enumerate(D.rn) if n[0] == 'stu'}; return D
class Local(engine.Engine):
    """engine without worker processes"""
    def __init__(s, C, lb, ub, hard=()): s.C = C; s.J = C.cols; s.nw = 1; s.part = [list(C.vs)]; s.D = {v: engine.Course(C, v, lb, ub) for v in C.vs}; s.H = {}; s.ub = ub; s.tim = {}; s.nl = {}; s.setup(list(hard))
    def ask(s, k, z):
        if k == 'ev': 
            o = {}
            for v in s.C.vs: m, p = s.D[v].ev(z[0][v]); o[v] = (m, p, 0., len(s.D[v].leaves))
            return o
        if k == 'rc': return {v: engine.redcost(s.D[v]) if not s.D[v].bad else np.zeros(len(s.J[v])) for v in s.C.vs}
        if k == 'st':
            o = {}
            for h, u in z[0].items():
                if h not in s.H: s.H[h] = engine.Student(s.C, h, s.C.srows.get(h, ()), s.ub)
                o[h] = s.H[h].ev([float(q) for q in u])
            return o
def pack(E, y): return y[:E.nR].copy(), {h: y[a:b].copy() for h, (a, b) in E.ep.items()}, E.R
def unpack(E, st):
    """start prices from another node"""
    yR, U, R = st; E.setup(list(U)); full = np.zeros(E.C.m); full[R] = yR; z = np.zeros(len(E.hi)); z[:E.nR] = full[E.R]
    for h, (a, b) in E.ep.items(): z[a:b] = U[h]
    return z
def bound(C, lb, ub, st, tl, target, t=.01, log=None):
    """ascent at one node: (value, state, aggregated primal point); value = inf if a course has no point"""
    E = Local(C, lb, ub); y = unpack(E, st) if st else np.zeros(len(E.hi)); f, o = E.ev(y)
    if f == inf: return inf, pack(E, y), None
    t0 = time.time(); M = ascend.Master(C, E); say = log or (lambda *z: None); y, ph, val, M, t = ascend.ascend(C, E, y, say, lambda: 60 + tl - (time.time() - t0), t, target=target, M=M, stall=.002, harden=8)
    lam = M.lam; X = np.zeros(C.n)
    for k, (j, x), l in zip(M.k, M.x, lam):
        if not isinstance(k, tuple) and l > 1e-9: X[j] += l * x
    return ph, pack(E, y), X
def certify(C, lb, ub, st, eps=.0005, tl=200):
    """exact decomposition leaf at given prices: (scaled bound, {'d': ...} with global row keys)"""
    E = Local.__new__(Local); E.C = C; E.J = C.cols; y = unpack(E, st); yS = np.zeros(C.m, np.int64); yS[E.R] = np.rint(np.minimum(y[:E.nR], 0) * S).astype(np.int64); U = {h: np.rint(y[a:b] * S).astype(np.int64) for h, (a, b) in E.ep.items()}; cert_dec.C = C
    class Seq: imap_unordered = staticmethod(lambda f, z: map(f, z))
    R, L, rows = cert_dec.make(yS, lb, ub, Seq, eps, tl, U=U); return int(round(L * S)), R, rows
def remap(t, ref):
    """replace local row numbers by global ones, in place"""
    for q in ('y', 'f'):
        if q in t: t[q][0] = [ref[i] for i in t[q][0]]
    for q in ('l', 'r'):
        if q in t: remap(t[q], ref)
    if 'd' in t: remap(t['d'], ref)
    for q in ('trees', 'st'):
        for z in t.get(q, {}).values(): remap(z, ref)
def choose(C, X, lb, ub, wn=3.):
    """most fractional n, otherwise x, of the aggregated primal point"""
    f = np.minimum(X - np.floor(X + 1e-9), np.ceil(X - 1e-9) - X); f[(lb >= ub) | ~np.isin(C.typ, ['n', 'x', 'w'])] = 0; w = f * np.where(C.typ == 'n', wn, np.where(C.typ == 'x', 1 + np.minimum(C.cost, 10) * 0, .3)); j = int(np.argmax(w)); return (j, int(np.floor(X[j]))) if f[j] > 1e-3 else None
def link(C, lb, ub):
    """x = 0 where n = 0"""
    q = C.links[ub[C.links[:, 1]] == 0]; ub[q[:, 0]] = 0; return ub
def probe(C, lb, ub, st, tl, target, X, k=4):
    """strong branching with short ascents"""
    f = np.minimum(X - np.floor(X + 1e-9), np.ceil(X - 1e-9) - X); f[(lb >= ub) | ~np.isin(C.typ, ['n', 'x'])] = 0; w = f * np.where(C.typ == 'n', 3., 1.); best = None
    c = [j for j in np.argsort(-w)[:k] if w[j] > 1e-3]
    for j in c:
        q = int(np.floor(X[j])); v = []
        for d in (0, 1):
            l, u = lb.copy(), ub.copy()
            if d: l[j] = q + 1
            else: u[j] = q; link(C, l, u)
            v.append(bound(C, l, u, st, tl, target)[0:2])
        s = sorted(min(z[0], target) for z in v); g = s[0] * 4 + s[1]
        if best is None or g > best[0]: best = (g, j, q, v)
    return best
