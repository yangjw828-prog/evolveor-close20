"""Parallel best-first branch and bound. Every leaf bound is evaluated exactly on the original rows; the tree is saved as
branching decisions (tree.json.gz). out.json holds a small certificate for tools/check_bound.py (supplier cuts only)."""
import argparse, heapq, gzip, multiprocessing as mp, zlib, pickle, traceback
from strong import *
def official(e, path):
    """root leaf with only the Chvatal-Gomory supplier cuts"""
    sup = [q for q in range(e.ncut) if e.ext[q][3].startswith('SUP')]; g = e.g
    for q in range(e.ncut):
        if q not in set(sup): g.changeRowBounds(e.nA + q, -INF, INF)
    st, v, z, y = e.solve({}); y[e.M + len(sup):] = 0
    v, _ = e.value(y, {}); cert = {'model_sha256': e.m.sha256, 'cuts': [{'name': e.ext[q][3], 'mult': e.c.mult[e.ext[q][3]][0], 'flip': e.c.mult[e.ext[q][3]][1]} for q in sup], 'tree': {'mult': e.names(y)}}
    json.dump(cert, open(path, 'w')); print('official root certificate', st, float(v), flush=True)
    for q in range(e.ncut):
        if q not in set(sup): g.changeRowBounds(e.nA + q, float(e.ext[q][1]) / e.rs[q] + e.shiftlo[q], INF)
def pk(b): return zlib.compress(pickle.dumps((np.array([int(x) for x in b.col_status], dtype=np.int8), np.array([int(x) for x in b.row_status], dtype=np.int8))), 1)
BS = [highspy.HighsBasisStatus.kLower, highspy.HighsBasisStatus.kBasic, highspy.HighsBasisStatus.kUpper, highspy.HighsBasisStatus.kZero, highspy.HighsBasisStatus.kNonbasic]
def upk(z):
    c, r = pickle.loads(zlib.decompress(z)); b = highspy.HighsBasis(); b.col_status = [BS[i] for i in c]; b.row_status = [BS[i] for i in r]; b.valid = True; return b
class Worker:
    def __init__(w, e, a): e.g = None; w.e = e; w.a = a; e.start(); w.pc = {}; w.cls = {}; w.rng = np.random.default_rng(os.getpid()); w.gi = np.array([j for j in e.ints if e.m.ub[j] != 1]); w.yof = np.array([e.c.bin.get(int(j), -1) for j in w.gi]); w.dead = 1e7; w.owner = {y: j for j, y in e.c.bin.items()}
    def cands(w, z):
        e = w.e; v = z[w.gi]; f = v - np.floor(v + 1e-7); out = [(int(w.gi[i]), float(v[i])) for i in np.flatnonzero(f > 1e-5)]
        out += [(int(w.yof[i]), 0.5) for i in np.flatnonzero((v > 1e-5) & (v < 2 - 1e-5) & (w.yof >= 0))]      # amounts strictly between 0 and the minimum lot 2
        act = e.E[e.ncut:] @ z; f = act - np.floor(act + 1e-7); out += [(e.n + e.ncut + int(i), float(act[i])) for i in np.flatnonzero(f > 1e-5)]; lim = getattr(w.a, 'first', 0); return ([q for q in out if w.when(q[0]) <= lim] or out) if lim else out
    def when(w, k):
        """production week of a branching object"""
        e = w.e
        if k < e.n: return e.c.tau.get(k, e.c.tau.get(w.owner.get(k, -1), -1)) + 2
        k_, t = e.ext[k - e.n][3][1:].split(','); return int(t) + (2 if e.c.s.kind[int(k_)] == 'WH' else 0)
    def klass(w, k):
        e = w.e
        if k < e.n: return ('y',) if e.m.ub[k] == 1 else (e.c.kindof[k], min(e.c.tau[k], 12))
        t = e.ext[k - e.n][3]; a, b = t[1:].split(','); return (t[0], e.c.s.kind[int(a)], min(int(b), 14))
    def score(w, k, v):
        f = v - math.floor(v); p = w.pc.get(k) or w.cls.get(w.klass(k)); 
        if p is None: return 1e9 * f * (1 - f) + 1
        dn, up = p[0] * f, p[1] * (1 - f); return max(dn, 1e-3) * max(up, 1e-3)
    def split(w, box, k, v):
        e = w.e; l, u = box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); fl = math.floor(v); return fl, {**box, k: (l, F(fl))}, {**box, k: (F(fl + 1), u)}
    def node(w, box, bas, b0):
        """solve, choose a branching, return both children with exact bounds"""
        e = w.e; st, v, z, y = e.solve(box, upk(bas) if bas else None)
        if st == 'inf': return {'dead': True}
        if v is None: return {'stuck': st}
        if z is None: return {'stuck': 'ray', 'b': v}
        o0 = e.lpobj; basis = e.g.getBasis(); cs = w.cands(z)
        if not cs: return {'stuck': 'integral', 'b': v, 'z': z}
        cs.sort(key=lambda q: -w.score(*q)); K = w.a.sb if len(box) > 6 else 3 * w.a.sb; new = [q for q in cs[K:] if q[0] not in w.pc]
        pick = cs[:K] + ([new[i] for i in w.rng.choice(len(new), min(len(new), max(2, K // 4)), replace=False)] if new else [])
        best = None; e.g.setOptionValue('simplex_iteration_limit', w.a.sbit)
        for k, x in pick:
            f = x - math.floor(x); fl, bl, br = w.split(box, k, x); gain = []
            for bx, dist in ((bl, f), (br, 1 - f)):
                e.one(k, bx[k]); e.g.setBasis(basis); e.g.run(); ms = e.g.getModelStatus()
                g_ = 1e7 if ms == MS.kInfeasible else max(0.0, e.g.getInfo().objective_function_value - o0) if ms in (MS.kOptimal, MS.kIterationLimit) else 0.0
                gain.append(g_)
            e.one(k, box.get(k)); p = w.pc.setdefault(k, [0, 0, 0]); c = w.cls.setdefault(w.klass(k), [0, 0, 0])
            for q, wt in ((p, 0.5), (c, 0.1)):
                a_ = 1 if q[2] == 0 else wt; q[0] += a_ * (min(gain[0], 3e6) / f - q[0]); q[1] += a_ * (min(gain[1], 3e6) / (1 - f) - q[1]); q[2] += 1
            room = w.a.target - o0; one = max(gain) > room
            sc = 1e15 + min(gain) if one and min(gain) > 20 else max(min(gain), 1e-3) * max(min(max(gain), 50 * min(gain) + 1), 1e-3)
            if best is None or sc > best[0]: best = (sc, k, x, gain)
        e.g.setOptionValue('simplex_iteration_limit', 2147483647); _, k, x, gain = best; fl, bl, br = w.split(box, k, x); kids = []
        for bx in (bl, br):
            st2, v2, z2, y2 = e.solve(bx, basis)
            if st2 == 'inf': kids.append((None, None)); continue
            alt, _ = e.value(y, bx); v3 = max(q for q in (v2, alt, v) if q is not None); kids.append((v3, pk(e.g.getBasis()) if v2 is not None else pk(basis)))
        return {'k': k, 'fl': fl, 'kids': kids, 'b': v, 'x': x}
def run(e, a, qi, qo):
    try:
        w = Worker(e, a)
        while True:
            t = qi.get()
            if t is None: return
            i, box, bas, b0 = t
            try: r = w.node(box, bas, b0)
            except Exception: r = {'stuck': traceback.format_exc()}
            qo.put((i, r))
    except Exception: qo.put((-1, {'stuck': traceback.format_exc()}))
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--sb', type=int, default=8); a.add_argument('--sbit', type=int, default=80); a.add_argument('--official', type=int, default=1); a.add_argument('--thin', type=int, default=0); a.add_argument('--procs', type=int, default=4); a = a.parse_args(); T0 = time.time()
    e = Engine(a.model, thin=a.thin); m = e.m; U, bad = check_primal.check(m, e.c.sol()); assert not bad; target = U - abs(U) / 10 ** 6
    a.target = float(target); e.start(); st, v, z, y = e.solve({}); print('root', st, 'LP', e.lpobj, 'exact', v and float(v), '%.0fs' % (time.time() - T0), flush=True)
    if a.official: official(e, a.out)
    t1 = time.time(); e.start(); st, v, z, y = e.solve({}); print('exact root again %.6f, %.1fs' % (float(v), time.time() - t1), flush=True)
    # node: parent, side, key tag, floor, bound, kids
    N = [dict(b=v, box={}, bas=None)]; heap = []; name = lambda k: e.m.cname[k] if k < e.n else e.ext[k - e.n][3]; ids = {name(k): k for k in list(map(int, e.ints)) + list(range(e.n + e.ncut, e.n + len(e.ext)))}
    pv = 'prev/tree.json.gz'
    if os.path.exists(pv):
        J = json.load(gzip.open(pv, 'rt')); assert J['model_sha256'] == m.sha256; N = []
        def rec(root):
            stk = [(root, {}, None)]
            while stk:
                q, box, _ = stk.pop(); i = len(N); N.append(dict(b=F(q['b']), box=box, bas=None)); q['i'] = i
                if 'v' in q:
                    k = ids[q['v']]; l, u = box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); N[i].update(k=k, fl=q['f'], kq=(q['l'], q['r'])); stk += [(q['l'], {**box, k: (l, F(q['f']))}, i), (q['r'], {**box, k: (F(q['f'] + 1), u)}, i)]
                elif q.get('dead'): N[i]['dead'] = True
        rec(J['tree'])
        for q in N:
            if 'kq' in q: q['kids'] = [z_['i'] for z_ in q.pop('kq')]
        print('resumed', len(N), 'nodes')
    closed = 0; stuck = {}
    for i, q in enumerate(N):
        if 'kids' in q or q.get('dead'): continue
        if q['b'] > target: closed += 1
        else: heapq.heappush(heap, (q['b'], i))
    qi = [mp.Queue() for _ in range(a.procs)]; qo = mp.Queue(); ps = []
    e.g = None
    def wrap(p): 
        class R: put = lambda s, x: qo.put((p,) + x)
        run(e, a, qi[p], R())
    ps = [mp.Process(target=wrap, args=(p,), daemon=True) for p in range(a.procs)]; [p.start() for p in ps]
    busy = {}; last = time.time(); done = 0
    def glob(): return min([h[0] for h in heap[:1]] + [N[i]['b'] for i in busy.values()] + [N[i]['b'] for i in stuck] or [target])
    def save():
        q = [dict(b=str(x['b'])) for x in N]
        for i, x in enumerate(N):
            if 'kids' in x: q[i].update(v=name(x['k']), f=x['fl'], l=q[x['kids'][0]], r=q[x['kids'][1]])
            elif x.get('dead'): q[i]['dead'] = True
        sys.setrecursionlimit(1000000)
        with gzip.open('out/tree.tmp', 'wt') as f: json.dump({'model_sha256': m.sha256, 'bound': str(glob()), 'tree': q[0]}, f)
        os.replace('out/tree.tmp', 'out/tree.json.gz'); b = glob()
        print('%.0fs nodes=%d open=%d closed=%d stuck=%d L=%.3f gap=%.1f rel=%.3g' % (time.time() - T0, done, len(heap) + len(busy), closed, len(stuck), float(b), float(U - b), float((U - b) / U)), flush=True)
    save()
    while (heap or busy) and time.time() - T0 < a.minutes * 60:
        for p in range(a.procs):
            if p not in busy and heap: _, i = heapq.heappop(heap); busy[p] = i; qi[p].put((i, N[i]['box'], N[i]['bas'], None))
        try: p, i, r = qo.get(timeout=60)
        except Exception: 
            if not any(p.is_alive() for p in ps): break
            continue
        if i < 0: print('worker died', r['stuck'][-900:], flush=True); break
        busy.pop(p); done += 1; N[i]['bas'] = None
        if r.get('dead'): N[i]['dead'] = True
        elif 'k' not in r:
            if r.get('b') and r['b'] > N[i]['b']: N[i]['b'] = r['b']
            stuck[i] = r['stuck']; print('stuck node', i, float(N[i]['b']), r['stuck'][-700:], flush=True)
        else:
            k = r['k']; box = N[i]['box']; l, u = box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); ks = []
            for (b, bas), bx in zip(r['kids'], ({**box, k: (l, F(r['fl']))}, {**box, k: (F(r['fl'] + 1), u)})):
                q = len(N); ks.append(q)
                if b is None: N.append(dict(b=target, box=bx, bas=None, dead=True)); continue
                b = max(b, N[i]['b']); N.append(dict(b=b, box=bx, bas=bas))
                if b > target: closed += 1; N[q]['bas'] = None
                else: heapq.heappush(heap, (b, q))
            N[i].update(k=k, fl=r['fl'], kids=ks)
            if done <= 60 or done % 200 == 0: print('  node %d depth %d b %.1f branch %s=%.3f kids %s' % (done, len(box), float(N[i]['b']), name(k), r['x'], ['dead' if b is None else round(float(b), 1) for b, _ in r['kids']]), flush=True)
        if time.time() - last > 300: save(); last = time.time()
    save()
    if not heap and not busy: open('out/DONE', 'w').write('1')
    cnt = collections.Counter(name(x['k'])[0] + (name(x['k']).split(',')[1] if ',' in name(x['k']) else ':%s%d' % (e.c.kindof.get(x['k'], 'y'), e.c.tau.get(x['k'], -9))) for x in N if 'kids' in x); print('branch use', cnt.most_common(40))
    [p.terminate() for p in ps]
if __name__ == '__main__': main()
