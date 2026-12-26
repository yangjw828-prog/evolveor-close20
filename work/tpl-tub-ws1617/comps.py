"""Student components: students linked by common groups; exact schedules by comp.cpp."""
import os, subprocess, concurrent.futures as cf, highspy, blocks, tempfile, ctypes as ct, collections, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); dd = collections.defaultdict
class Comps:
    def __init__(s, C, lim=200000):
        so = os.path.join(tempfile.mkdtemp(), 'comp.so'); subprocess.run(['g++', '-O2', '-march=native', '-std=c++17', '-fopenmp', '-shared', '-fPIC', '-o', so, os.path.join(HERE, 'comp.cpp')], check=True); s.L = ct.CDLL(so); s.C = C; s.lim = lim; cid = C.cid
        mem = dd(set)
        for n in C.rn:
            if n[0] == 'gm': mem[n[1]].add(n[2])
        sv = [(n[1], n[2]) for n in C.cn if n[0] == 'a']; s.sv = sv; ii = {q: i for i, q in enumerate(sv)}; xc = [[] for _ in sv]
        for j, n in enumerate(C.cn):
            if n[0] == 'x': xc[ii[n[1], n[2]]].append(j)
        par = {q[0]: q[0] for q in sv}
        def f(a):
            while par[a] != a: par[a] = par[par[a]]; a = par[a]
            return a
        solo = {C.cn[j][1] for j in np.flatnonzero(C.typ == 'c')} - {g for g in mem if len(mem[g]) > 1}
        for g, m in mem.items():
            m = sorted(m)
            for q in m[1:]: par[f(q)] = f(m[0])
        for g in solo:
            if g not in mem or not mem[g]: raise ValueError(('group without members', g))
        roots = sorted({f(q[0]) for q in sv}); ci = {r: i for i, r in enumerate(roots)}; s.nc = len(roots); s.comp = {q[0]: ci[f(q[0])] for q in sv}; studs = [sorted({q[0] for q in sv if 0}) for _ in roots]
        studs = dd(list)
        for h in sorted(par): studs[s.comp[h]].append(h)
        s.studs = [studs[i] for i in range(s.nc)]; sl = {h: k for m in s.studs for k, h in enumerate(m)}; units, ug, uc = [], [], []; inG = set()
        for g, m in sorted(mem.items()): v = C.gv[g]; units.append([ii[h, v] for h in sorted(m)]); ug.append(cid['c', g]); uc.append(s.comp[min(m)]); inG |= set(units[-1])
        for i, q in enumerate(sv):
            if i not in inG: units.append([i]); ug.append(-1); uc.append(s.comp[q[0]])
        s.xcol = xc; s.byst, s.bygr, s.rst, s.rgr = dd(list), dd(list), dd(list), dd(list)
        for j, n in enumerate(C.cn):
            if n[0] in 'xa': s.byst[n[1]].append(j)
            elif n[0] in 'cmz': s.bygr[n[1]].append(j)
        for i, n in enumerate(C.rn):
            if n[0] in ('stu', 'clq'): s.rst[n[1]].append(i)
            elif n[0] in ('gm', 'gall', 'grp', 'gone', 'gpen'): s.rgr[n[1]].append(i)
        s.units, s.ug, s.uc = units, np.array(ug, np.int32), np.array(uc); o = np.argsort(s.uc, kind='stable'); cst = np.searchsorted(s.uc[o], np.arange(s.nc + 1)).astype(np.int32)
        loc = {}; cnt = dd(int); ist, icol, iloc = [0], [], []
        for i, (h, v) in enumerate(sv):
            for j in xc[i]: loc[j] = cnt[h]; cnt[h] += 1; icol.append(j); iloc.append(loc[j])
            ist.append(len(icol))
        assert max(cnt.values()) <= 320, max(cnt.values()); per = {}; pv = np.zeros(C.n, np.int32)
        for j in icol: pv[j] = per.setdefault((C.cn[j][2], C.cn[j][3]), len(per))
        P = set()
        for h, rows in C.srows.items():
            for i in rows:
                K = C.M.indices[C.M.indptr[i]:C.M.indptr[i + 1]].tolist()
                for a in range(len(K)):
                    for b in range(a): P.add((s.comp[h], sl[h], loc[K[a]], loc[K[b]]))
        P = np.array(sorted(P), np.int32); I = lambda z: np.ascontiguousarray(z, np.int32); s.keep = K = [I(z) for z in (ist, icol, [sl[h] for h, v in sv], iloc, [cid['a', h, v] for h, v in sv], np.cumsum([0] + [len(u) for u in units]), np.concatenate(units), s.ug, cst, o, pv, P[:, 0], P[:, 1], P[:, 2], P[:, 3])]; p = lambda z: z.ctypes.data_as(ct.POINTER(ct.c_int))
        s.L.init(len(sv), p(K[0]), p(K[1]), p(K[2]), p(K[3]), p(K[4]), len(units), p(K[5]), p(K[6]), p(K[7]), s.nc, p(K[8]), p(K[9]), C.n, p(K[10]), len(P), p(K[11]), p(K[12]), p(K[13]), p(K[14])); s.ka = K[4]; s.pv = pv; s.mip = {}; s.pool = cf.ThreadPoolExecutor(os.cpu_count()); s.citems = dd(list); s.cunits = dd(list)
        for u, c in enumerate(uc): s.cunits[c].append(u); s.citems[c] += units[u]
    def ev(s, c, ub, which=None, th=0):
        """c: costs over all columns of C (x, a, c used).  Returns values, picks (column of x per item or -1), exact flags"""
        w = np.arange(s.nc, dtype=np.int32) if which is None else np.ascontiguousarray(which, np.int32); val = np.zeros(len(w)); pick = -2 * np.ones(len(s.sv)); ex = np.zeros(len(w), np.int32); c = np.ascontiguousarray(c, float); ub = np.ascontiguousarray(ub, float); d = lambda z: z.ctypes.data_as(ct.POINTER(ct.c_double)); p = lambda z: z.ctypes.data_as(ct.POINTER(ct.c_int))
        s.calls = getattr(s, 'calls', 0) + 1; h = getattr(s, 'hard', np.zeros(s.nc, bool)); h = np.zeros(s.nc, bool) if s.calls % 25 == 0 else h; g = np.flatnonzero(~h[w]); w1 = np.ascontiguousarray(w[g], np.int32); v1 = np.zeros(len(g)); e1 = np.zeros(len(g), np.int32)      # components that needed the integer program before go there directly
        s.L.eval(d(c), d(ub), len(g), p(w1), d(v1), d(pick), p(e1), ct.c_long(s.lim), th or os.cpu_count()); val[:] = -np.inf; val[g] = v1; ex[g] = e1; pick = pick.astype(int); bad = np.flatnonzero(ex == 0); s.nbad = len(bad); s.hard = h.copy(); s.hard[w[bad]] = True
        for i, (v, pk, e) in zip(bad, s.pool.map(lambda i: s.exact(int(w[i]), c, ub), bad)):
            if v > val[i]: val[i] = v
            if e: ex[i] = 1; it = s.citems[int(w[i])]; pick[it] = pk
        return val, pick, ex
    def excess(s, c, ub, val, room, which=None, lim=None):
        """extra cost over val (component minima, or lower bounds) of the best schedule using each column (x or a); inf if above room"""
        w = np.arange(s.nc, dtype=np.int32) if which is None else np.ascontiguousarray(which, np.int32); out = np.full(s.C.n, 1e18); ok = np.zeros(len(w), np.int32); c = np.ascontiguousarray(c, float); ub = np.ascontiguousarray(ub, float); val = np.ascontiguousarray(val, float); d = lambda z: z.ctypes.data_as(ct.POINTER(ct.c_double)); p = lambda z: z.ctypes.data_as(ct.POINTER(ct.c_int))
        s.L.excess(d(c), d(ub), len(w), p(w), d(val), ct.c_double(room), d(out), p(ok), ct.c_long(lim or s.lim), os.cpu_count()); out[out > 1e17] = np.inf; return out, ok
    def exact(s, k, c, ub):
        """component k as an integer program (used when the search exceeds its limit)"""
        C = s.C
        if k not in s.mip:
            st = set(s.studs[k]); gs = {C.cn[s.ug[u]][1] for u in s.cunits[k] if s.ug[u] >= 0}; J = np.array([j for h in st for j in s.byst[h]] + [j for g in gs for j in s.bygr[g]]); J.sort(); R = np.array(sorted([i for h in st for i in s.rst[h]] + [i for g in gs for i in s.rgr[g]])); M = C.M[R][:, J].tocsr()
            h = blocks.passlp(M, np.zeros(len(J)), C.lo[R], C.hi[R], C.lb[J], C.ub[J], np.isin(C.typ[J], ['x', 'a']), mip_rel_gap=0., mip_abs_gap=1e-7, time_limit=60.); it = s.citems[k]; pos = {j: i for i, j in enumerate(J)}; al = [[(pos[j], j) for j in s.xcol[i]] for i in it]; s.mip[k] = h, J, al
        h, J, al = s.mip[k]; n = len(J); h.clearSolver(); h.changeColsCost(n, np.arange(n, dtype=np.int32), c[J]); u = ub[J].copy(); h.changeColsBounds(n, np.arange(n, dtype=np.int32), np.minimum(C.lb[J], u), u); h.run(); I = h.getInfo(); st = str(h.getModelStatus()); ok = 'kOptimal' in st
        if I.primal_solution_status != 2: return I.mip_dual_bound, None, False
        x = np.array(h.getSolution().col_value); pk = [max(((x[p], j) for p, j in z), default=(0, -1)) for z in al]; return I.mip_dual_bound, [j if v > .5 else -1 for v, j in pk], ok
    def point(s, k, pick):
        """sparse point (columns, values) of component k: x or a per item, c per group"""
        J, V = [], []
        for u in s.cunits[k]:
            q = []
            for i in s.units[u]:
                if pick[i] >= 0: J.append(pick[i]); V.append(1.); q.append(s.pv[pick[i]])
                else: J.append(s.ka[i]); V.append(1.); q.append(-1)
            if s.ug[u] >= 0:
                g = max(len({z for z in q if z >= 0}) - 1, int(-1 in q))
                if g: J.append(s.ug[u]); V.append(float(g))
        return np.array(J, int), np.array(V)
