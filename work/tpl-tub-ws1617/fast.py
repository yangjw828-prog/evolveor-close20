"""Combinatorial course oracle with branching on the tutorial counts.

Capacity rows get prices mu >= 0, minimum-size rows nu in [0,10].  For fixed prices a course splits into
  * its groups (one, two or three students): minimum over all joint choices, by enumeration;
  * the choice of T tutorials with rooms: greedy (periods use disjoint slots, or all counts are fixed).
The concave problem in (mu, nu) is solved by a boxed cutting plane method.  Leaves are boxes on the counts n; in a leaf periods
with count 0 are closed for students.  All values are lower bounds for the integer course problem."""
import numpy as np, highspy, time
inf = float('inf'); BIG = 1e6

class Data:
    """structure of course v (box independent)"""
    def __init__(s, C, v, groups=True):
        J = s.J = C.cols[v]; cn = C.cn; s.v = v; pos = s.pos = {j: i for i, j in enumerate(J)}; s.P = [cn[j][2] for j in J if cn[j][0] == 'n' and C.ub[j] > 0]; pi = s.pi = {P: i for i, P in enumerate(s.P)}; nP = len(s.P)
        s.kn = np.array([pos[C.cid['n', v, P]] for P in s.P]); s.kd = np.array([pos[C.cid['d', v, P]] if ('d', v, P) in C.cid else -1 for P in s.P]); s.kb = pos[C.cid['b', v]]; s.T = C.T[v]
        s.st = sorted({cn[j][1] for j in J if cn[j][0] == 'a'}); si = {q: i for i, q in enumerate(s.st)}; s.X = -np.ones((len(s.st), nP), int); s.ka = np.array([pos[C.cid['a', q, v]] for q in s.st])
        for i, j in enumerate(J):
            if cn[j][0] == 'x' and cn[j][3] in pi: s.X[si[cn[j][1]], pi[cn[j][3]]] = i
        g = {}
        for i in C.own[v]:
            n = C.rn[i]
            if n[0] == 'gm': g.setdefault(n[1], set()).add(si[n[2]])
            elif n[0] == 'gall': g.setdefault(n[1], set())
        s.g = {k: sorted(q) for k, q in g.items()}; assert all(len(q) in (1, 2, 3) for q in s.g.values()) and sum(map(len, s.g.values())) == len({q for m in s.g.values() for q in m}); s.g = s.g if groups else {}; L = [[(k, m) for k, m in s.g.items() if len(m) == z] for z in (1, 2, 3)]
        s.gid = [np.array([pos[C.cid['c', k]] for k, _ in l], int) for l in L]; s.solo, s.two, s.three = [np.array([m for _, m in l], int).reshape(-1, z + 1) for z, l in enumerate(L)]; s.solo = s.solo.ravel(); used = {q for l in L[1:] for _, m in l for q in m}; s.one = np.array([i for i in range(len(s.st)) if i not in used], int)
        s.ts = sorted({t for P in s.P for t in C.slots[P]}); ti = {t: i for i, t in enumerate(s.ts)}; s.PT = np.zeros((nP, len(s.ts)))
        for P in s.P:
            for t in C.slots[P]: s.PT[pi[P], ti[t]] = 1
        W = [[] for _ in s.ts]
        for i, j in enumerate(J):
            if cn[j][0] == 'w' and cn[j][2] in ti: W[ti[cn[j][2]]].append(i)
        m = max(map(len, W)); s.W = -np.ones((len(W), m), int); 
        for t, l in enumerate(W): s.W[t, :len(l)] = l
        s.cap = np.zeros(s.W.shape); wp = {i: (t, r) for t, l in enumerate(W) for r, i in enumerate(l)}; s.mn = np.zeros(nP); M = C.M
        for i in C.own[v]:
            n = C.rn[i]; z = zip(M.indices[M.indptr[i]:M.indptr[i + 1]], M.data[M.indptr[i]:M.indptr[i + 1]])
            if n[0] == 'cap':
                for j, a in z:
                    if cn[j][0] == 'w' and pos[j] in wp: s.cap[wp[pos[j]]] = a
            elif n[0] == 'min' and n[2] in pi:
                for j, a in z:
                    if cn[j][0] == 'n': s.mn[pi[n[2]]] = -a
        s.disj = bool((s.PT.sum(0) <= 1).all()); s.ns = nP if s.mn.any() else 0

class FastCourse:
    def __init__(s, C, v, lb, ub, groups=True):
        s.tol = .003; s.D = Data(C, v, groups); s.J = s.D.J; s.v = v; s.C = C; s.typ = C.typ[s.J]; s.setbox(lb[s.J], ub[s.J])
    def setbox(s, lb, ub):
        D = s.D; s.lb, s.ub = lb.copy(), ub.copy(); s.n0, s.n1 = lb[D.kn].astype(int), ub[D.kn].astype(int); s.xok = np.where(D.X >= 0, ub[D.X] > 0, False); s.aok = ub[D.ka] > 0; w = D.W >= 0; s.wl = np.where(w, lb[D.W], 0); s.wu = np.where(w, ub[D.W], 0)
        assert (s.wu <= 1).all(); s.x1 = np.argwhere(np.where(D.X >= 0, lb[D.X] > 0, False)); s.a0 = lb[D.ka] > 0; s.bad = bool((s.n0 > s.n1).any()); b = s.leaves[0] if hasattr(s, 'leaves') and s.leaves else None; s.leaves = [Leaf(s.n0, s.n1, b.mu if b else np.zeros(len(D.ts)), b.nu if b else np.zeros(len(D.P)))]
    # --- one evaluation at fixed prices
    def split(s, c, mu, nu, op):
        D = s.D; Q = np.where(s.xok & op, c[D.X], BIG) + (D.PT @ mu - nu); a = np.where(s.aok, c[D.ka], BIG); a[D.solo] += c[D.gid[0]]
        for i, p in s.x1: q = Q[i, p]; Q[i] = BIG; Q[i, p] = q; a[i] = BIG
        a[s.a0] -= 0; return Q, a
    def students(s, c, mu, nu, op):
        D = s.D; Q, a = s.split(c, mu, nu, op); m = Q.argmin(1); r = np.arange(len(m)); mv = Q[r, m]; ch = np.where(a < mv, -1, m); mv = np.minimum(a, mv); tot = mv[D.one].sum()
        if len(D.two):
            i, k = D.two.T; Z = Q[i] + Q[k]; p = Z.argmin(1); same = Z[np.arange(len(p)), p]; dif = mv[i] + mv[k] + c[D.gid[1]]; z = same <= dif; tot += np.where(z, same, dif).sum(); ch[i[z]] = p[z]; ch[k[z]] = p[z]
        if len(D.three):
            n = len(D.three); r = np.arange(n); g3 = c[D.gid[2]]; I = D.three.T; A = Q[I[0]] + Q[I[1]] + Q[I[2]]; p = A.argmin(1); base = np.stack([ch[q] for q in I], 1); V = [A[r, p], mv[I[0]] + mv[I[1]] + mv[I[2]] + 2 * g3]; B = [np.stack([p, p, p], 1), base]
            for f in range(3):
                j, k = [q for q in range(3) if q != f]; Z = Q[I[j]] + Q[I[k]]; p = Z.argmin(1); b = base.copy(); b[:, j] = p; b[:, k] = p; V.append(Z[r, p] + mv[I[f]] + g3); B.append(b); b = base.copy(); b[:, f] = -1; V.append(a[I[f]] + mv[I[j]] + mv[I[k]] + g3); B.append(b)
            V = np.stack(V, 1); e = V.argmin(1); tot += V[r, e].sum(); b = np.stack(B, 1)[r, e]
            for f in range(3): ch[I[f]] = b[:, f]
        return float(tot), ch
    def rooms(s, c, mu, nu, l):
        """cheapest tutorials and rooms with counts in the leaf box"""
        D = s.D; Z = np.where(s.wu > 0, c[D.W] - mu[:, None] * D.cap, BIG); cn = c[D.kn] + nu * D.mn; w = np.zeros(D.W.shape)
        if (l.n0 == l.n1).all():
            n = l.n0.astype(float); need = n @ D.PT; Y = np.where(s.wl > 0, -BIG, Z); o = np.argsort(Y, 1, kind='stable'); rk = np.empty_like(o); np.put_along_axis(rk, o, np.arange(o.shape[1])[None, :], 1); w = (rk < need[:, None]).astype(float); v = float((Z * w).sum() + cn @ n); return v + float(c[D.kb]) * (D.T - n.sum()), w, n, D.T - n.sum()
        o = np.argsort(Z, 1, kind='stable'); So = np.take_along_axis(Z, o, 1); K = int(l.n1.max()); marg = D.PT @ So[:, :K] + cn[:, None]; k = np.arange(K)[None, :]; ok = k < l.n1[:, None]; must = k < l.n0[:, None]; n = l.n0.astype(float); left = D.T - int(n.sum()); v = float(marg[must].sum()); f = np.argwhere(ok & ~must); mg = marg[f[:, 0], f[:, 1]]; q = np.argsort(mg, kind='stable')[:max(left, 0)]; q = q[mg[q] < c[D.kb]]
        if left < 0: return inf, w, n, 0
        v += float(mg[q].sum()); np.add.at(n, f[q, 0], 1); left -= len(q); need = n @ D.PT; rk = np.empty_like(o); np.put_along_axis(rk, o, np.arange(o.shape[1])[None, :], 1); w = (rk < need[:, None]).astype(float); return v + float(c[D.kb]) * left, w, n, left
    def val(s, c, mu, nu, l):
        v, ch = s.students(c, mu, nu, l.n1 > 0); r, w, n, b = s.rooms(c, mu, nu, l); return v + r, (ch, w, n, b)
    def grad(s, q):
        ch, w, n, b = q; D = s.D; cnt = np.bincount(ch[ch >= 0], minlength=len(D.P)).astype(float); return np.r_[cnt @ D.PT - (D.cap * w).sum(1), D.mn * n - cnt]
    def point(s, q):
        ch, w, n, b = q; D = s.D; i = np.flatnonzero(ch >= 0); idx = [D.X[i, ch[i]], D.ka[ch < 0]]; val = [np.ones(len(i)), np.ones(int((ch < 0).sum()))]; k = np.flatnonzero(ch[D.solo] < 0); gc = [D.gid[0][t] for t in k]; gv = [1.] * len(k)
        for ids, G in ((D.gid[1], D.two), (D.gid[2], D.three)):
            if len(G): z = np.sort(ch[G], 1); d = 1 + (np.diff(z, axis=1) > 0).sum(1) - (z[:, 0] < 0); cc = np.maximum(d - 1, (z[:, 0] < 0).astype(int)); k = np.flatnonzero(cc); gc += [ids[t] for t in k]; gv += [float(cc[t]) for t in k]
        k = w > 0; return np.concatenate(idx + [np.array(gc, int), D.W[k], D.kn, [D.kb]]).astype(int), np.concatenate(val + [np.array(gv), w[k], n, [float(b)]]).astype(float)
    # --- maximise over prices in one leaf
    def leaf(s, c, l, tol=.005, itmax=600, stop=inf):
        D = s.D; nt = len(D.ts); d = nt + D.ns; ubx = np.r_[np.full(nt, BIG), np.full(D.ns, 10.)]; h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.addVars(d + 1, np.r_[np.zeros(d), -1e9], np.r_[ubx, 1e9]); h.changeColsCost(1, np.array([d], np.int32), np.array([-1.])); cuts = []; pt = []; z = np.r_[l.mu, l.nu[:D.ns]]; xc = z; best = -inf; dl = l.dl; zero = np.zeros(len(D.P)); mv = inf
        def cut(v0, g, q): nz = np.flatnonzero(g); h.addRow(-inf, v0, len(nz) + 1, np.r_[nz, d].astype(np.int32), np.r_[-g[nz], 1.]); cuts.append((q, g))
        for q, g in l.cuts[-60:]: k, v = s.point(q); cut(float(c[k] @ v), g, q)
        for it in range(itmax):
            v, q = s.val(c, z[:nt], z[nt:] if D.ns else zero, l)
            if v == inf: l.val = inf; return
            g = s.grad(q)[:d]; cut(v - g @ z, g, q)
            if v > best + 1e-12:
                if it and v - best > .5 * (mv - best): dl = min(dl * 1.6, 50.)
                best = v; xc = z
            elif it: dl = max(dl * .7, .01)
            if best > stop: break
            lo = np.maximum(0, xc - dl); up = np.minimum(ubx, xc + dl); h.changeColsBounds(d, np.arange(d, dtype=np.int32), lo, up); h.run(); sol = h.getSolution(); z = np.clip(np.array(sol.col_value)[:d], lo, up); mv = float(sol.col_value[d])
            if mv - best < tol:
                rc = np.array(sol.col_dual)[:d]; act = ((z <= lo + 1e-9) & (lo > 0) | (z >= up - 1e-9) & (up < ubx)) & (np.abs(rc) > 1e-7)
                if not act.any(): break
                dl = min(dl * 3, 100.)
        l.mu = xc[:nt]; l.nu = np.r_[xc[nt:], np.zeros(len(D.P) - D.ns)]; l.dl = max(.02, min(dl * 2, 5.)); l.it = it + 1; l.val = best
        if best <= stop:
            lam = np.maximum(-np.array(sol.row_dual), 0)[:len(cuts)]; lam /= max(lam.sum(), 1e-12); act = np.flatnonzero(lam > 1e-9); l.cuts = [cuts[i] for i in act]; l.lam = lam[act]
        else: l.cuts = cuts[-40:]; l.lam = None
    def primal(s, l):
        x = np.zeros(len(s.J)); D = s.D
        for a, (q, g) in zip(l.lam, l.cuts): k, v = s.point(q); np.add.at(x, k, v * a)
        if D.ns: k = D.kd >= 0; short = np.maximum(0, D.mn * x[D.kn] - np.where(D.X >= 0, x[D.X], 0).sum(0)); x[D.kd[k]] = short[k]
        return x
    def ev(s, c, tol=.01, maxref=10, near=1., cand=3, keep=60):
        if s.bad: return inf, []
        D = s.D; low = inf; s.leaves.sort(key=lambda l: l.val)
        for l in s.leaves: s.leaf(c, l, tol=s.tol, stop=low + near); low = min(low, l.val)
        L = [l for l in s.leaves if l.val < inf]; ref = 0; frozen = set()
        while L and ref < maxref:
            L.sort(key=lambda l: l.val); l = next((l for l in L if l.val <= L[0].val + tol and id(l) not in frozen), None)
            if l is None: break
            if l.lam is None: s.leaf(c, l, tol=s.tol); continue
            x = s.primal(l); n = x[D.kn]; free = l.n0 < l.n1; vio = np.where(D.X >= 0, np.maximum(0, x[D.X] - n[None, :]), 0).sum(0); fr = np.abs(n - np.rint(n)); sc = np.where(free, vio + 3 * np.minimum(fr, .5) + np.where(fr > 1e-3, .1, 0), 0); C = [p for p in np.argsort(-sc)[:cand] if sc[p] > 2e-2]
            if not C: frozen.add(id(l)); continue
            best = None; ref += 1
            for p in C:
                k = int(np.floor(n[p] + 1e-6)); k = min(max(k, l.n0[p]), l.n1[p] - 1); ch = []
                if vio[p] > 1e-3 and l.n0[p] == 0: k = 0
                for d in (0, 1):
                    q = l.child(p, k, d); s.leaf(c, q, tol=s.tol, stop=L[0].val + near); ch.append(q)
                g = sorted(max(min(q.val, BIG) - l.val, 1e-4) for q in ch); sc2 = g[0] * 10 + min(g[1], 50.)
                if best is None or sc2 > best[0]: best = (sc2, ch)
            if best[0] < .02: frozen.add(id(l)); continue
            L.remove(l); L += [q for q in best[1] if q.val < inf]
        if not L: s.bad = True; return inf, []
        L.sort(key=lambda l: l.val)
        while L[0].lam is None: s.leaf(c, L[0], tol=s.tol); L.sort(key=lambda l: l.val)
        m = L[0].val; pts = [(l.val, s.primal(l)) for l in L[:6] if l.val <= m + near and l.lam is not None]; s.leaves = L if len(L) <= keep else [Leaf(s.n0, s.n1, L[0].mu, L[0].nu)]; return m, pts
    def forced(s, c, l):
        """extra cost at the prices of leaf l when student i is put on period p (matrix) or left out (vector)"""
        D = s.D; op = l.n1 > 0; Q, a = s.split(c, l.mu, l.nu, op); mv = np.minimum(Q.min(1), a); F = Q - mv[:, None]; Fa = a - mv
        if len(D.two):
            for i, k in (D.two.T, D.two.T[::-1]): same = (Q[i] + Q[k]); b = np.minimum(same.min(1), mv[i] + mv[k] + 2); F[i] = np.minimum(same, Q[i] + mv[k][:, None] + 2) - b[:, None]; Fa[i] = a[i] + mv[k] + 2 - b
        if len(D.three):
            T = D.three.T
            for e in range(3):
                i, j, k = T[e], T[(e + 1) % 3], T[(e + 2) % 3]; jk = Q[j] + Q[k]; pj = jk.min(1); mj, mk = mv[j], mv[k]
                f = np.minimum.reduce([Q[i] + jk, Q[i] + Q[j] + mk[:, None] + 2, Q[i] + Q[k] + mj[:, None] + 2, Q[i] + (pj + 2)[:, None], Q[i] + (mj + mk + 4)[:, None], Q[i] + (a[j] + mk + 2)[:, None], Q[i] + (a[k] + mj + 2)[:, None]]); fa = a[i] + np.minimum(pj, mj + mk) + 2; b = np.minimum(f.min(1), fa); F[i] = f - b[:, None]; Fa[i] = fa - b
        return F, Fa
    def redcost(s, c):
        """amounts r >= 0 that may be moved out of the course: for every leaf (its own prices) and every joint choice of a group the
        extra cost is at least the sum of the members' amounts.  max of the members' forced costs >= their mean, hence F / group size."""
        F = Fa = None
        for l in s.leaves:
            if l.lam is None and l is s.leaves[0]: s.leaf(c, l, tol=s.tol)
            G, Ga = s.forced(c, l); F, Fa = (G, Ga) if F is None else (np.minimum(F, G), np.minimum(Fa, Ga))
        D = s.D; z = np.ones(len(D.st)); z[D.two.ravel()] = 2; z[D.three.ravel()] = 3; F = np.clip(F / z[:, None], 0, 600.); Fa = np.clip(Fa / z, 0, 600.); r = np.zeros(len(s.J)); k = D.X >= 0; r[D.X[k]] = F[k]; r[D.ka] = Fa; return r
class Leaf:
    __slots__ = ('n0', 'n1', 'mu', 'nu', 'dl', 'cuts', 'val', 'it', 'lam')
    def __init__(s, n0, n1, mu, nu, dl=1.): s.n0, s.n1, s.mu, s.nu, s.dl, s.cuts, s.val, s.it, s.lam = n0.copy(), n1.copy(), mu.copy(), nu.copy(), dl, [], -inf, 0, None
    def child(s, p, k, d):
        q = Leaf(s.n0, s.n1, s.mu, s.nu, .5)
        if d: q.n0[p] = k + 1
        else: q.n1[p] = k
        q.cuts = [z for z in s.cuts if q.n0[p] <= z[0][2][p] <= q.n1[p] and (q.n1[p] > 0 or not (z[0][0] == p).any())]; return q
