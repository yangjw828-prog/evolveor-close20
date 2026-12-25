"""Best-first branch and bound (HiGHS LPs) that saves an exactly checkable certificate.

usage: bb_cert.py model.mps.gz out.json --minutes M [--upper U] [--resume old.json]
Every open node is stored as a leaf, so each checkpoint is a complete proof of its bound.
"""
import argparse, heapq, json, os, time, itertools
from fractions import Fraction as F
import numpy as np, highspy
import mps, check_bound

def rat(v): return F(round(v * 2**40), 2**40)

class BB:
    def __init__(s, path):
        s.m = m = mps.read(path); s.ck = check_bound.Checker(m); s.ck.costly = {j for j, c in enumerate(m.cost) if c}
        s.h = highspy.Highs(); s.h.setOptionValue('output_flag', False)
        lp = highspy.HighsLp(); inf = highspy.kHighsInf; n = len(m.cname)
        f = lambda v, d: d if v is None else float(v)
        lp.num_col_ = n; lp.num_row_ = len(m.rname)
        lp.col_cost_ = np.array([float(c) for c in m.cost])
        s.l0 = np.array([f(v, -inf) for v in m.lb]); s.u0 = np.array([f(v, inf) for v in m.ub])
        lp.col_lower_ = s.l0; lp.col_upper_ = s.u0
        lp.row_lower_ = np.array([f(v, -inf) for v in m.lo]); lp.row_upper_ = np.array([f(v, inf) for v in m.hi])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.cumsum([0] + [len(c) for c in m.col])
        lp.a_matrix_.index_ = np.array([i for c in m.col for i, _ in c]); lp.a_matrix_.value_ = np.array([float(a) for c in m.col for _, a in c])
        s.h.setOptionValue('dual_feasibility_tolerance', 1e-9)
        # Shift costs of columns that have no usable bound on one side, so float noise in the duals
        # cannot leave an unpayable residual. The checker still uses the true costs.
        s.openup = [j for j in range(n) if s.ck.iu[j] is None and s.ck.il[j] is not None]
        s.opendn = [j for j in range(n) if s.ck.il[j] is None and s.ck.iu[j] is not None]
        s.free = [j for j in range(n) if s.ck.il[j] is None and s.ck.iu[j] is None]
        print('columns without implied bound: up %d, down %d, both %d' % (len(s.openup), len(s.opendn), len(s.free)), flush=True)
        s.h.passModel(lp); s.eps = 0; s.shift(1e-8); s.ints = np.flatnonzero(m.isint); s.set = {}

    def shift(s, eps):
        s.eps = eps
        for js, sg in ((s.openup, -1), (s.opendn, 1)):
            for j in js: s.h.changeColCost(j, float(s.m.cost[j]) + sg * eps)

    def mult(s, y):
        out = {}
        for i in np.flatnonzero(np.abs(y) > 1e-11):
            v = rat(float(y[i]))
            if v and (s.m.lo[i] if v > 0 else s.m.hi[i]) is not None: out[s.m.rname[i]] = str(v)
        return out

    def solve(s, box):
        for j in set(s.set) | set(box):
            if s.set.get(j) != box.get(j):
                l, u = box.get(j, (s.m.lb[j], s.m.ub[j]))
                s.h.changeColBounds(j, -highspy.kHighsInf if l is None else float(l), highspy.kHighsInf if u is None else float(u))
        s.set = dict(box); s.h.run(); st = s.h.getModelStatus()
        if st == highspy.HighsModelStatus.kInfeasible:
            ok, has, ray = s.h.getDualRay()[:3] if len(s.h.getDualRay()) == 3 else (None, False, None)
            if has:
                for sg in (1, -1):
                    mu = s.mult(sg * np.array(ray))
                    try:
                        if s.ck.leaf(mu, box, [], False) > 0: return {'farkas': mu}, None, None
                    except check_bound.Bad: pass
            return None, None, None
        if st != highspy.HighsModelStatus.kOptimal: return None, None, None
        sol = s.h.getSolution(); mu = s.mult(np.array(sol.row_dual))
        try: b = s.ck.leaf(mu, box, [], True)
        except check_bound.Bad as e: 
            s.err = str(e)
            if s.eps < 1e-3 and (s.openup or s.opendn): s.shift(s.eps * 30); s.set = {**s.set}; return s.solve(box)
            return None, None, np.array(sol.col_value)
        return {'mult': mu}, b, np.array(sol.col_value)

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float, default=5)
    a.add_argument('--upper'); a.add_argument('--resume'); a = a.parse_args(); t0 = time.time()
    s = BB(a.model); m = s.m; U = F(a.upper) if a.upper else None; step = s.ck.lattice(); cnt = itertools.count()
    # Values that must still be excluded: below U, one lattice step or the 1e-6 gap rule.
    target = None if U is None else (U - step if step else U - abs(U) / 10**6)
    done = lambda b: target is not None and (b > target)
    heap = []; cert = {'model_sha256': m.sha256, 'cuts': [], 'tree': {}}; closed = []; stuck = []
    def register(node, box, b, x):
        if b is None: return
        if done(b): closed.append(b)
        else: heapq.heappush(heap, (b, next(cnt), node, box, x))
    if a.resume:
        cert = json.load(open(a.resume))
        if cert['model_sha256'] != m.sha256: raise SystemExit('resume file is for another model')
        st = [(cert['tree'], {})]
        while st:
            n, box = st.pop()
            if 'expr' in n:
                (c, _), = n['expr'].items(); j = m.cid[c]; l, u = box.get(j, (m.lb[j], m.ub[j]))
                st += [(n['left'], {**box, j: (l, F(n['floor']))}), (n['right'], {**box, j: (F(n['floor'] + 1), u)})]
            elif 'mult' in n: register(n, box, s.ck.leaf(n['mult'], box, [], True), None)
    else:
        leaf, b, x = s.solve({})
        if leaf is None: raise SystemExit('root LP gave no usable dual: ' + getattr(s, 'err', 'status'))
        cert['tree'].update(leaf); register(cert['tree'], {}, b, x)
    def bound(): return min([h[0] for h in heap[:1]] + closed + stuck, default=None)
    def save():
        with open(a.out + '.tmp', 'w') as f: json.dump(cert, f)
        os.replace(a.out + '.tmp', a.out)
        b = bound(); print('%.0fs open=%d closed=%d stuck=%d bound=%s' % (time.time() - t0, len(heap), len(closed), len(stuck), 'infeasible' if b is None else float(b)), flush=True)
    save(); last = time.time()
    while heap and time.time() - t0 < a.minutes * 60:
        b, _, node, box, x = heapq.heappop(heap)
        if x is None: _, _, x = s.solve(box)
        if x is None: stuck.append(b); continue
        fr = np.abs(x[s.ints] - np.round(x[s.ints])) if len(s.ints) else np.array([])
        if not len(fr) or fr.max() < 1e-7: stuck.append(b); continue
        cand = s.ints[np.argsort(-fr * (1 + np.abs([float(m.cost[j]) for j in s.ints])))[:1]]; j = int(cand[0]); k = int(np.floor(x[j]))
        l, u = box.get(j, (m.lb[j], m.ub[j])); kids = []
        for bx in ({**box, j: (l, F(k))}, {**box, j: (F(k + 1), u)}):
            lf, cb, cx = s.solve(bx)
            if lf is None or (cb is not None and cb < b): lf, cb = {'mult': node['mult']}, s.ck.leaf(node['mult'], bx, [], True)
            kids.append((lf, bx, cb, cx))
        node.clear(); node.update({'expr': {m.cname[j]: 1}, 'floor': k, 'left': kids[0][0], 'right': kids[1][0]})
        for lf, bx, cb, cx in kids: register(lf, bx, cb, cx)
        if time.time() - last > 300: save(); last = time.time()
    save()
main() if __name__ == '__main__' else None
