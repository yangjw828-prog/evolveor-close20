"""Branch and cut on one block (all processes on one tree). Nodes add rounding cuts of the demand side, line hull facets and residue programme cuts; all are valid
for the whole model and go to a common log. Bounds here are floating point; replay_blk.py re-evaluates tree and cuts exactly."""
from blk import *
from gdp import *
import mircut
BSI = {b: i for i, b in enumerate(BS)}
class Plain: pass
class Node(Worker):
    def __init__(w, b, a, p):
        super().__init__(b, a); w.b = b; e = b.full; w.full = e; g = b.g; w.nb = b.lp.num_row_; w.cx = {int(q): x for x, q in enumerate(b.lc)}; w.log = []; w.tags = {}; w.nloc = 0; A = e.A; c = e.c; w.p = p; w.cnt = 0
        w.mir = Plain(); w.mir.mir = [r for r in mircut.setup(c, A) if r['k'] in {c.s.chain[i] for i in np.flatnonzero(b.Rm[:e.M]) if i in c.s.chain}]; inb = set(w.cx); w.oc = [(j, w.cx[q]) for j, q in A.ocol.items() if q in inb]; w.P = c.mat().tocsr(); inJ = np.zeros(e.n, bool); inJ[b.J] = True
        w.hr = np.array([k for k, q in enumerate(c.pool) if inJ[next(iter(q[0]))]], dtype=int); w.Ph = w.P[w.hr]; w.hlo = c.plo[w.hr]; w.hsc = c.psc[w.hr]; w.S = sp.csc_matrix((np.array(b.lp.a_matrix_.value_), np.array(b.lp.a_matrix_.index_), np.array(b.lp.a_matrix_.start_)), shape=(b.lp.num_row_, b.lp.num_col_)).T.tocsr(); w.cc0 = np.array(b.lp.col_cost_)
        skip = set(w.blocks.zero.tolist()) | {e.M + q for q in range(e.ncut) if e.ext[q][3][0] in 'HVD'}; w.keep = np.array([0.0 if (e.A.rows[r] if r < len(e.A.rows) else (e.M + r - e.nA if r >= e.nA else -1)) in skip else 1.0 for r in b.lr])
        if p is not None: w.R = {q: Residue(w.blocks, *q) for q in ((0, 51), (0, 14), (14, 39), (39, 51))}
        w.gx = [(x, int(j)) for x, j in b.zmap]
    blocks = None
    def lprow(w, q):
        d2, lo2, tag = agg.cut(w.full.A, q[:3]); sc = max(1.0, max(abs(float(v)) for v in d2.values())) if tag[0] in 'DHV' else 1.0; return [w.cx[j] for j in d2], [float(v) / sc for v in d2.values()], float(lo2) / sc
    def push(w, qs, local=True):
        if not qs: return
        ptr = [0]; ix = []; va = []; lo = []
        for q in qs: i, v, l = w.lprow(q); ix += i; va += v; ptr.append(len(ix)); lo.append(l)
        w.b.g.addRows(len(qs), np.array(lo), np.full(len(qs), INF), len(ix), np.array(ptr[:-1], dtype=np.int32), np.array(ix, dtype=np.int32), np.array(va))
        if local: w.loc += qs
    def sync(w, new):
        if new: w.push(new, False); [w.tags.__setitem__(q[2], len(w.log) + i) for i, q in enumerate(new)]; w.log += new
    def setb(w, bas):
        c, r, d = pickle.loads(zlib.decompress(bas)); b = highspy.HighsBasis(); b.col_status = [BS[i] for i in c]; rs = [BS[i] for i in r] + [BS[1]] * len(w.log)
        for t, v in d.items(): rs[w.nb + w.tags[t]] = BS[v]
        b.row_status = rs; b.valid = True; w.b.g.setBasis(b)
    def getb(w):
        b = w.b.g.getBasis(); r = np.array([int(x) for x in b.row_status], dtype=np.int8); names = [q[2] for q in w.log] + [q[2] for q in w.loc]; d = {names[i]: int(r[w.nb + i]) for i in np.flatnonzero(r[w.nb:] != 1)}; return zlib.compress(pickle.dumps((np.array([int(x) for x in b.col_status], dtype=np.int8), r[:w.nb], d)), 1)
    def point(w): cv = np.array(w.b.g.getSolution().col_value); z = np.zeros(w.full.n); z[w.b.zj] = cv[w.b.zx]; return z, cv
    def separate(w, z, cv, weeks):
        zc = {j: cv[x] for j, x in w.oc}; have = w.tags; out = []; lt = {q[2] for q in w.loc}
        for v, q in mircut.separate(w.mir, w.full.A, z, zc, weeks=weeks, tol=2e-3):
            if q[2] not in have and q[2] not in lt: out.append(q + (mircut.INFO[q[2]],))
        v = w.hlo - w.Ph @ z
        for k in np.flatnonzero(v > 1e-5 * w.hsc)[:200]:
            c = w.full.c.pool[w.hr[k]]; t = c[2][0] + '#%d' % w.hr[k]
            if t not in have and t not in lt: out.append((c[0], c[1], t))
        return out
    def programme(w, z, wins):
        """residue programme cuts at the present duals"""
        e = w.full; g = w.b.g; y = np.array(g.getSolution().row_dual); d = w.cc0 - w.S @ (y[:w.nb] * w.keep); qs = w.log + w.loc
        for i in np.flatnonzero(np.abs(y[w.nb:]) > 1e-12):
            if qs[i][2][0] == 'M':
                ix, va, _ = w.lprow(qs[i]); d[ix] -= y[w.nb + i] * np.array(va)
        dd = np.zeros(e.n, dtype=object); den = Q * e.DA
        for x, j in w.gx: dd[j] = int(round(d[x] * MU)) * (den // MU) if abs(d[x]) < 1e12 else 0
        out = []
        for q in wins:
            R = w.R[q]; cap = 1500
            while True:
                v, mn, pr = R.run(w.p, dd, cap)
                if float(v) < 0.8 * cap or cap > 1e5: break
                cap *= 2
            c = R.cut(w.p, dd, v, mn, pr, 'D%d,%d' % (w.p, int(w.rng.integers(1 << 40)))); vi = float(c[1]) - sum(float(v_) * z[j] for j, v_ in c[0].items())
            if vi / SCL > 0.5: out.append(c)
        return out
    def drop(w, only=None):
        """delete local rows (all, or those listed by position)"""
        k = list(range(len(w.loc))) if only is None else only
        if not k: return
        n0 = w.nb + len(w.log); w.b.g.deleteRows(len(k), np.array([n0 + i for i in k], dtype=np.int32)); s = set(k); w.loc = [q for i, q in enumerate(w.loc) if i not in s]
    def node(w, box, bas, depth, new, goal):
        b = w.b; g = b.g; w.loc = []; w.cnt += 1; w.sync(new); g.setOptionValue('simplex_iteration_limit', 2147483647); b.setbox(box)
        if bas is not None: w.setb(bas)
        def run():
            g.setOptionValue('time_limit', g.getRunTime() + 120); g.run(); st = g.getModelStatus()
            if st not in (MS.kOptimal, MS.kInfeasible): g.clearSolver(); g.setOptionValue('time_limit', g.getRunTime() + 240); g.run(); st = g.getModelStatus()
            return st, g.getInfo().objective_function_value
        st, o = run(); o_in = o
        if st == MS.kInfeasible: return {'dead': True}
        if st != MS.kOptimal: return {'stuck': str(st)}
        rounds = w.a.rounds if depth else 25; used_d = 0; every = depth <= 4 or w.cnt % w.a.dfreq == 0
        for r in range(rounds + 1):
            if o >= goal: break
            z, cv = w.point(); q = w.separate(z, cv, range(1, 51) if depth < 6 or w.cnt % 6 == 0 else range(1, 17)) if r < rounds else []
            if (not q or r >= rounds - 1) and w.p is not None and every and used_d < (3 if depth else 6): q = q + w.programme(z, ((0, 51),) if depth else tuple(w.R)); used_d += 1
            if not q: break
            w.push(q); st, o2 = run()
            if st == MS.kInfeasible: w.drop(); return {'dead': True}
            if st != MS.kOptimal: w.drop(); return {'stuck': str(st)}
            small = o2 - o < 0.3 + 0.002 * (o2 - o_in); o = o2
            if small and r >= 1 and not (every and used_d == 0): break
        yb = np.array(g.getSolution().row_dual)[w.nb + len(w.log):]; idle = [i for i in range(len(w.loc)) if abs(yb[i]) < 1e-10]
        if idle:
            bs = g.getBasis(); rs = list(bs.row_status); cs = list(bs.col_status); n0 = w.nb + len(w.log); ok = all(rs[n0 + i] == BS[1] for i in idle); w.drop(idle)
            if ok: nb_ = highspy.HighsBasis(); nb_.col_status = cs; s = set(idle); nb_.row_status = rs[:n0] + [x for i, x in enumerate(rs[n0:]) if i not in s]; nb_.valid = True; g.setBasis(nb_)
            st, o = run()
        out = {'b': o, 'new': list(w.loc), 'in': o_in}
        if o >= goal: w.drop(); return {**out, 'closed': True}
        z, cv = w.point(); cs = w.cands(z)
        if not cs: w.drop(); return {**out, 'stuck': 'integral'}
        basis = g.getBasis(); cs.sort(key=lambda q: -w.score(*q)); K = w.a.sb if depth > 5 else 3 * w.a.sb; fresh = [q for q in cs[K:] if q[0] not in w.pc]; pick = cs[:K] + ([fresh[i] for i in w.rng.choice(len(fresh), min(len(fresh), max(2, K // 4)), replace=False)] if fresh else []); best = None; g.setOptionValue('simplex_iteration_limit', w.a.sbit); room = goal - o
        for k, x in pick:
            f = x - math.floor(x); fl, bl, br = w.split(box, k, x); gain = []
            for bx in (bl, br):
                b.one(k, bx[k]); g.setBasis(basis); g.run(); ms = g.getModelStatus(); gain.append(1e7 if ms == MS.kInfeasible else max(0.0, g.getInfo().objective_function_value - o) if ms in (MS.kOptimal, MS.kIterationLimit) else 0.0)
            b.one(k, box.get(k)); p = w.pc.setdefault(k, [0, 0, 0]); c = w.cls.setdefault(w.klass(k), [0, 0, 0])
            for q, wt in ((p, 0.5), (c, 0.1)): a_ = 1 if q[2] == 0 else wt; q[0] += a_ * (min(gain[0], 3e6) / f - q[0]); q[1] += a_ * (min(gain[1], 3e6) / (1 - f) - q[1]); q[2] += 1
            one = max(gain) > room; sc = 1e15 + min(gain) if one and min(gain) > 20 else max(min(gain), 1e-3) * max(min(max(gain), 50 * min(gain) + 1), 1e-3)
            if best is None or sc > best[0]: best = (sc, k, x)
        g.setOptionValue('simplex_iteration_limit', 2147483647); _, k, x = best; fl, bl, br = w.split(box, k, x); kids = []
        for bx in (bl, br):
            b.setbox(bx); g.setBasis(basis); st, v = run(); kids.append((None, None) if st == MS.kInfeasible else (max(o, v), w.getb()) if st == MS.kOptimal else (o, None))
        w.drop(); return {**out, 'k': k, 'fl': fl, 'kids': kids}
def work(b, a, qi, qo, p, plant):
    try:
        b.start(); w = Node(b, a, plant)
        while True:
            t = qi.get()
            if t is None: return
            i, args = t
            try: r = w.node(*args)
            except Exception: r = {'stuck': traceback.format_exc(), 'fatal': True}
            qo.put((p, i, r))
            if r.get('fatal'): return
    except Exception: qo.put((p, -1, {'stuck': traceback.format_exc()}))
def tree(B, minutes, a, ctx):
    e, bc, br, yl, y, X, name = ctx; T0 = time.time(); b = Sub(e, B, bc, br, yl, y); b.start(); v0, _ = b.bvalue(y, {}); px = pay(e, bc, y, X, B) - v0; st, v, z, _ = b.solve({}); lp0 = b.lpobj; b.g = None; a.target = goal = lp0 + float(px) - 0.01; nm = lambda k: e.m.cname[k] if k < e.n else e.ext[k - e.n][3]; f0 = 'block%d.json.gz' % B; plant = int(name[B][0]) if '.4' in name[B] else None
    print('block %d %s: ints %d LP %dx%d root %s %.3f best solution pays %.2f' % (B, name[B], len(b.ints), b.lp.num_row_, b.lp.num_col_, st, float(v - v0), float(px)), flush=True); bd = lambda k, box: box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); N = [dict(b=lp0, box={}, bas=None, d=0)]; log = []; have = set(); src = a.prev
    if os.path.exists(src + '/extra%d.pkl' % B): log = pickle.load(open(src + '/extra%d.pkl' % B, 'rb')); mircut.INFO.update(log[1]); log = log[0]; have = {q[2] for q in log}; print('earlier cuts', len(log))
    if os.path.exists(src + '/' + f0):
        J = json.load(gzip.open(src + '/' + f0, 'rt'))['nodes']; ids = {nm(int(k)): int(k) for k in list(b.ints) + [e.n + q for q in range(e.ncut, len(e.ext))]}; N = [None] * len(J); stk = [(0, {}, 0)]
        while stk:
            i, box, dp = stk.pop(); q = J[i]; N[i] = dict(b=lp0 + float(F(q['b'])), box=box, bas=None, d=dp)
            if 'v' in q: k = ids[q['v']]; l, u = bd(k, box); N[i].update(k=k, fl=q['f'], kids=[q['l'], q['r']]); stk += [(q['l'], {**box, k: (l, F(q['f']))}, dp + 1), (q['r'], {**box, k: (F(q['f'] + 1), u)}, dp + 1)]
            elif q.get('dead'): N[i]['dead'] = True
        print('resumed', len(N), 'nodes', flush=True)
    heap = [(q['b'], i) for i, q in enumerate(N) if 'kids' not in q and not q.get('dead') and q['b'] < goal]; heapq.heapify(heap); fin = {}; busy = {}; done = 0; last = time.time(); lsave = time.time(); lift = 0.0
    def bound(): return min([h[0] for h in heap[:1]] + [N[i]['b'] for i in busy.values()] + list(fin.values()) + [goal])
    def save():
        g = bound() - lp0; q = [dict(b=str(round(x['b'] - lp0, 4))) for x in N]
        for i, x in enumerate(N):
            if 'kids' in x: q[i].update(v=nm(x['k']), f=int(x['fl']), l=x['kids'][0], r=x['kids'][1])
            elif x.get('dead'): q[i]['dead'] = True
        with gzip.open('out/tmp.gz', 'wt') as f: json.dump(dict(block=B, name=name[B], gain=str(round(g, 4)), nodes=q), f)
        os.replace('out/tmp.gz', 'out/' + f0); pickle.dump((log, INF_), open('out/tmp.pkl', 'wb')); os.replace('out/tmp.pkl', 'out/extra%d.pkl' % B); return g
    INF_ = {q[2]: mircut.INFO[q[2]] for q in log if q[2][0] == 'M'}; Node.blocks = Blocks(e, False); flib(); glib(); cx = mp.get_context('fork'); qi = [cx.Queue() for _ in range(a.procs)]; qo = cx.Queue(); ps = [cx.Process(target=work, args=(b, a, qi[p], qo, p, plant), daemon=True) for p in range(a.procs)]; [p.start() for p in ps]; sent = [0] * a.procs
    while (heap or busy) and time.time() - T0 < minutes * 60:
        for p in range(a.procs):
            if p not in busy and heap: _, i = heapq.heappop(heap); busy[p] = i; qi[p].put((i, (N[i]['box'], N[i]['bas'], N[i]['d'], log[sent[p]:], goal))); sent[p] = len(log)
        try: p, i, r = qo.get(timeout=120)
        except Exception:
            if not all(q.is_alive() for q in ps): print('worker lost', flush=True); break
            continue
        if i < 0 or r.get('fatal'): print('worker failed', r['stuck'][-1500:], flush=True); break
        busy.pop(p); done += 1; N[i]['bas'] = None
        for q in r.get('new', []):
            if q[2] not in have: have.add(q[2]); log.append(q[:3]); INF_.update({q[2]: q[3]} if len(q) > 3 else {})
        if r.get('dead'): N[i]['dead'] = True
        elif r.get('closed'): N[i]['b'] = goal
        elif 'k' not in r: N[i]['b'] = max(N[i]['b'], r.get('b') or -1e30); fin[i] = N[i]['b']; print('block', B, 'leaf', r['stuck'][-300:], N[i]['b'] - lp0, flush=True)
        else:
            k = r['k']; box = N[i]['box']; l, u = bd(k, box); ks = []; lift += r['b'] - r['in']; N[i]['b'] = max(N[i]['b'], r['b'])
            for (b_, bas), bx in zip(r['kids'], ({**box, k: (l, F(r['fl']))}, {**box, k: (F(r['fl'] + 1), u)})):
                q = len(N); ks.append(q)
                if b_ is None: N.append(dict(b=goal, box=bx, bas=None, dead=True)); continue
                b_ = max(b_, N[i]['b']); N.append(dict(b=b_, box=bx, bas=bas, d=N[i]['d'] + 1))
                if b_ < goal: heapq.heappush(heap, (b_, q))
                else: N[q]['bas'] = None
            N[i].update(k=k, fl=r['fl'], kids=ks)
        if done <= 8 or time.time() - last > 300: last = time.time(); print('block %d %.0fs nodes %d open %d cuts %d %s cut lift/node %.1f gain %.2f of %.2f' % (B, time.time() - T0, done, len(heap), len(log), dict(collections.Counter(q[2][0] for q in log)), lift / done, bound() - lp0, float(px)), flush=True)
        if time.time() - lsave > 900: lsave = time.time(); save()
    g = save(); [p.terminate() for p in ps]; use = collections.Counter(nm(x['k'])[0] + (nm(x['k']).split(',')[1] if ',' in nm(x['k']) else ':%s%d' % (e.c.kindof.get(x['k'], 'y'), e.c.tau.get(x['k'], -9))) for x in N if 'kids' in x).most_common(16)
    print('BLOCK %d %s nodes %d total %d open %d leaves %d cuts %d gain %.3f of %.3f  %.0fs' % (B, name[B], done, len(N), len(heap), len(fin), len(log), g, float(px), time.time() - T0), use, flush=True); return F(str(round(g, 4))), px, not heap and not busy
if __name__ == '__main__':
    import blkp; blkp.tree = tree; blkp.main(extra=lambda a: (a.add_argument('--rounds', type=int, default=4), a.add_argument('--dfreq', type=int, default=12), a.add_argument('--prev', default='prev')))
