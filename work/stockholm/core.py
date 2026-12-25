"""Decode the original MPS into a graph with commodities, plus fast separation tools.

pi_h - pi_u <= l_e + t_e for every arc and commodity, >= l'_e + t_e for arcs used by the commodity,
t_e <= 1000 x_e. Lengths are kept as integers scaled by 1e5.
"""
import sys, os, json, ctypes, collections, subprocess, random, time
import numpy as np, highspy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
import mps
from fractions import Fraction as F
SC = 100000; NONE = -(1 << 55); inf = highspy.kHighsInf; P = lambda x: x.ctypes.data_as(ctypes.c_void_p)

def lib(name):
    so = os.path.join(HERE, name + '.so'); src = os.path.join(HERE, name + '.cpp')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        tmp = so + str(os.getpid()); subprocess.check_call(['g++', '-O2', '-shared', '-fPIC', '-o', tmp, src]); os.replace(tmp, so)
    return ctypes.CDLL(so)

class Net:
    def __init__(s, path):
        s.M = m = mps.read(path); R = len(m.rname); rows = [[] for _ in range(R)]
        for j, c in enumerate(m.col):
            for i, a in c: rows[i].append((j, a))
        free = [m.lb[j] is None and m.ub[j] is None for j in range(len(m.cname))]
        s.x = {}; s.can = {}
        for i, r in enumerate(rows):
            if len(r) == 2:
                (x, a), (t, b) = sorted(r, key=lambda q: not m.isint[q[0]])
                assert m.isint[x] and not m.isint[t] and a == -1000 and b == 1 and m.hi[i] == 0 and m.lo[i] is None
                s.x[t] = x; s.can[t] = i
        arcs = sorted(s.x); aid = {t: a for a, t in enumerate(arcs)}; p = list(range(len(m.cname)))
        def f(a):
            while p[a] != a: p[a] = p[p[a]]; a = p[a]
            return a
        E = []
        for i, r in enumerate(rows):
            if len(r) == 2: continue
            assert len(r) == 3
            t, = [j for j, a in r if not free[j]]; h, = [j for j, a in r if free[j] and a == 1]; u, = [j for j, a in r if free[j] and a == -1]
            assert dict(r)[t] == -1 and (m.lo[i] is None) != (m.hi[i] is None)
            le = m.lo[i] is None; E.append((i, aid[t], u, h, le, m.hi[i] if le else m.lo[i])); p[f(u)] = f(h)
        by = collections.defaultdict(list)
        for e in E: by[f(e[2])].append(e)
        comps = sorted(by); K = len(comps); M = len(arcs); sig = {}; nid = {}; s.pivar = {}
        for k, c in enumerate(comps):
            o = collections.defaultdict(lambda: ([], []))
            for i, a, u, h, le, b in by[c]:
                if le: o[u][0].append(a); o[h][1].append(a)
            for v, (a, b) in o.items():
                q = (tuple(sorted(a)), tuple(sorted(b))); nid[v] = sig.setdefault(q, len(sig)); s.pivar[k, nid[v]] = v
        s.n, s.m, s.K = len(sig), M, K; s.u = np.zeros(M, np.int32); s.h = np.zeros(M, np.int32); s.l = np.zeros(M, np.int64); s.lb = np.full((K, M), NONE, np.int64)
        s.rowL = {}; s.rowG = {}; seen = {}
        for k, c in enumerate(comps):
            for i, a, u, h, le, b in by[c]:
                q = b * SC; assert q.denominator == 1; q = int(q); uv = (nid[u], nid[h])
                if le:
                    assert seen.setdefault(a, (uv, q)) == (uv, q); s.u[a], s.h[a] = uv; s.l[a] = q; s.rowL[k, a] = i
                else: s.lb[k, a] = q; s.rowG[k, a] = i
        assert all((k, a) in s.rowL for k in range(K) for a in range(M))
        for (k, a), i in s.rowG.items():
            r = dict(rows[i]); assert r[s.pivar[k, int(s.h[a])]] == 1 and r[s.pivar[k, int(s.u[a])]] == -1
        s.arcs = arcs; s.xname = [m.cname[s.x[t]] for t in arcs]; s.canname = [m.rname[s.can[t]] for t in arcs]
        s.N = lib('neg'); s.l3 = s.l * 1000; s.lb3 = np.where(s.lb == NONE, NONE, s.lb * 1000); s.N.ninit(s.n, M, K, P(s.u), P(s.h), P(s.l3), P(s.lb3)); s.N.neg.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int]
        s.D = lib('sep'); s.D.init(s.n, M, K, P(s.u), P(s.h), P(s.l), P(s.lb)); s.D.sep.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        s.buf = np.zeros(400000, np.int32); s.pot = np.zeros((K, s.n), np.int64); s.start = np.arange(M)
        print('decoded: %d nodes, %d arcs, %d commodities, %d used pairs' % (s.n, M, K, len(s.rowG)), flush=True)

    def incumbent(s, sol):
        """exact witness -> integer tolls, potentials (used to order the search and to restrict start arcs)"""
        import check_primal
        x = check_primal.read_sol(s.M, sol); s.T = np.array([float(x[t]) for t in s.arcs])
        for (k, v), j in s.pivar.items(): s.pot[k, v] = int(x[j] * SC)
        s.start = np.flatnonzero(s.T > 0); return [a for a in range(s.m) if x[s.x[s.arcs[a]]] == 1]

    def cycles(s, w, thr=0.999, maxcyc=3, maxlab=200000):
        """single commodity covers with forward weight < thr. Every one uses an arc tolled in the witness."""
        res = {}; w = np.asarray(w, float).copy(); al = np.ones(s.m, np.int32)
        for k in range(s.K):
            for a in s.start:
                if w[a] >= thr: continue
                c = s.D.sep(k, int(a), P(w), P(al), thr, maxcyc, P(s.pot), P(s.buf), len(s.buf), maxlab); p = 0
                for _ in range(c):
                    L = s.buf[p]; cyc = s.buf[p + 1:p + 1 + L].tolist(); p += 1 + L
                    res.setdefault(frozenset(x >> 1 for x in cyc if x & 1), (k, cyc))
        return res

class Toll:
    """LP over tolls only; lazily generated rows  sum_F t - sum_B t >= gap  (one closed walk each)."""
    def __init__(s, net):
        s.net = net; m = net.m; s.h = highspy.Highs(); s.h.setOptionValue('output_flag', False); s.h.setOptionValue('presolve', 'off'); s.h.setOptionValue('threads', 1); s.h.setOptionValue('primal_feasibility_tolerance', 1e-9); s.h.setOptionValue('dual_feasibility_tolerance', 1e-9)
        s.h.addVars(m, np.zeros(m), np.full(m, inf)); s.rows = []; s.key = {}; s.ub = np.full(m, inf); s.ns = 0
        for a in range(m): s.h.changeColCost(a, 1.0)
    def row(s, k, cyc):
        co = collections.Counter(); g = 0
        for c in cyc:
            a = c >> 1
            if c & 1: co[a] += 1; g -= int(s.net.l[a])
            else: co[a] -= 1; g += int(s.net.lb[k, a])
        return {a: v for a, v in co.items() if v}, g
    def add(s, k, cyc):
        co, g = s.row(k, cyc); key = (tuple(sorted(co.items())), g)
        if key in s.key: return False
        s.key[key] = len(s.rows); s.rows.append((k, list(cyc), co, g)); ix = sorted(co)
        s.h.addRow(g / SC, inf, len(ix), np.array(ix, np.int32), np.array([co[a] for a in ix], float)); return True
    def feas(s, ub):
        """ub[a] in {0, inf}: is there a toll vector supported there?  (True, t) or (False, ray)"""
        S = highspy.HighsModelStatus; d = np.flatnonzero(ub != s.ub)
        if len(d): s.h.changeColsBounds(len(d), d.astype(np.int32), np.zeros(len(d)), ub[d]); s.ub = ub.copy()
        while True:
            s.h.run(); s.ns += 1; st = s.h.getModelStatus()
            if st not in (S.kInfeasible, S.kOptimal): s.h.clearSolver(); s.h.run(); st = s.h.getModelStatus()
            if st == S.kInfeasible:
                r = s.h.getDualRay()
                if not r[1]: s.h.clearSolver(); s.h.run(); r = s.h.getDualRay()
                if not r[1]: raise RuntimeError('no ray')
                return False, np.array(r[2])
            if st != S.kOptimal: raise RuntimeError(str(st))
            t = np.array(s.h.getSolution().col_value); ti = np.rint(np.maximum(t, 0) * SC * 1000).astype(np.int64); ti[ub == 0] = 0; new = 0
            for k in range(s.net.K):
                c = s.net.N.neg(k, P(ti), 600, P(s.net.buf), len(s.net.buf)); p = 0
                for _ in range(c): L = s.net.buf[p]; new += s.add(k, s.net.buf[p + 1:p + 1 + L].tolist()); p += 1 + L
            if not new: return True, t
    def cut(s, y):
        i = np.flatnonzero(np.abs(y) > 1e-9); agg = collections.defaultdict(float); g = sum(y[r] * s.rows[r][3] for r in i); sg = 1 if g > 0 else -1
        for r in i:
            for a, v in s.rows[r][2].items(): agg[a] += y[r] * v
        return frozenset(a for a, v in agg.items() if sg * v > 1e-7)
    def minimal(s, P0, order):
        """shrink P while 'only arcs outside P may be tolled' stays infeasible"""
        Q = set(P0)
        for e in order:
            if e not in Q or len(Q) == 1: continue
            ub = np.full(s.net.m, inf); ub[list(Q - {e})] = 0; ok, y = s.feas(ub)
            if not ok: Q = set(s.cut(y)) & (Q - {e})
        return frozenset(Q)
