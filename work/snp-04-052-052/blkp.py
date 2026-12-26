"""One block at a time, all processes on the same tree (best first). Resumable: out/block<B>.json.gz + out/dual.pkl of an earlier run in prev/."""
from blk import *
def work(b, a, qi, qo, p):
    try:
        b.start(); w = Worker(b, a); w.e = b; b.solve({})
        while True:
            t = qi.get()
            if t is None: return
            i, box, bas = t
            try: r = w.node(box, bas, None)
            except Exception: r = {'stuck': traceback.format_exc()}
            qo.put((p, i, r))
    except Exception: qo.put((p, -1, {'stuck': traceback.format_exc()}))
def tree(B, minutes, a, ctx):
    e, bc, br, yl, y, X, name = ctx; T0 = time.time(); b = Sub(e, B, bc, br, yl, y); b.start(); v0, _ = b.bvalue(y, {}); px = pay(e, bc, y, X, B) - v0; st, v, z, _ = b.solve({}); lp0 = b.lpobj; b.g = None; a.target = lp0 + float(px); goal = v0 + px; nm = lambda k: e.m.cname[k] if k < e.n else e.ext[k - e.n][3]; f0 = 'block%d.json.gz' % B
    print('block %d %s: ints %d LP %dx%d root %s %.3f best solution pays %.2f' % (B, name[B], len(b.ints), b.lp.num_row_, b.lp.num_col_, st, float(v - v0), float(px)), flush=True); bd = lambda k, box: box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); N = [dict(b=max(v, v0), box={}, bas=None)]
    if os.path.exists('prev/' + f0):
        J = json.load(gzip.open('prev/' + f0, 'rt'))['nodes']; ids = {nm(int(k)): int(k) for k in list(b.ints) + [e.n + q for q in range(e.ncut, len(e.ext))]}; N = [None] * len(J); stk = [(0, {})]
        while stk:
            i, box = stk.pop(); q = J[i]; N[i] = dict(b=v0 + F(q['b']), box=box, bas=None)
            if 'v' in q: k = ids[q['v']]; l, u = bd(k, box); N[i].update(k=k, fl=q['f'], kids=[q['l'], q['r']]); stk += [(q['l'], {**box, k: (l, F(q['f']))}), (q['r'], {**box, k: (F(q['f'] + 1), u)})]
            elif q.get('dead'): N[i]['dead'] = True
        print('resumed', len(N), 'nodes', flush=True)
    heap = [(q['b'], i) for i, q in enumerate(N) if 'kids' not in q and not q.get('dead') and q['b'] < goal]; heapq.heapify(heap); fin = {}; busy = {}; done = 0; last = time.time(); lsave = time.time()
    def bound(): return min([h[0] for h in heap[:1]] + [N[i]['b'] for i in busy.values()] + list(fin.values()) + [goal])
    def save(stop=False):
        g = bound() - v0; q = [dict(b=str(x['b'] - v0)) for x in N]
        for i, x in enumerate(N):
            if 'kids' in x: q[i].update(v=nm(x['k']), f=int(x['fl']), l=x['kids'][0], r=x['kids'][1])
            elif x.get('dead'): q[i]['dead'] = True
        with gzip.open('out/tmp.gz', 'wt') as f: json.dump(dict(block=B, name=name[B], gain=str(g), nodes=q), f)
        os.replace('out/tmp.gz', 'out/' + f0); return g
    cx = mp.get_context('fork'); qi = [cx.Queue() for _ in range(a.procs)]; qo = cx.Queue(); ps = [cx.Process(target=work, args=(b, a, qi[p], qo, p), daemon=True) for p in range(a.procs)]; [p.start() for p in ps]; weak = 0
    while (heap or busy) and time.time() - T0 < minutes * 60:
        for p in range(a.procs):
            if p not in busy and heap: _, i = heapq.heappop(heap); busy[p] = i; qi[p].put((i, N[i]['box'], N[i]['bas']))
        try: p, i, r = qo.get(timeout=120)
        except Exception:
            if not all(q.is_alive() for q in ps): print('worker lost', flush=True); break
            continue
        if i < 0: print('worker failed', r['stuck'][-900:], flush=True); break
        busy.pop(p); done += 1; N[i]['bas'] = None
        if r.get('dead'): N[i]['dead'] = True
        elif 'k' not in r:
            N[i]['b'] = max(N[i]['b'], r.get('b') or N[i]['b']); fin[i] = N[i]['b']; print('block', B, 'leaf', r['stuck'][-200:], float(N[i]['b'] - v0), flush=True)
        else:
            k = r['k']; box = N[i]['box']; l, u = bd(k, box); ks = []
            if r['b'] - N[i]['b'] < -1: weak += 1
            for (b_, bas), bx in zip(r['kids'], ({**box, k: (l, F(r['fl']))}, {**box, k: (F(r['fl'] + 1), u)})):
                q = len(N); ks.append(q)
                if b_ is None: N.append(dict(b=goal, box=bx, bas=None, dead=True)); continue
                b_ = max(b_, N[i]['b']); N.append(dict(b=b_, box=bx, bas=bas))
                if b_ < goal: heapq.heappush(heap, (b_, q))
                else: N[q]['bas'] = None
            N[i].update(k=k, fl=r['fl'], kids=ks)
        if time.time() - last > 300: last = time.time(); print('block %d %.0fs nodes %d open %d weak %d gain %.2f of %.2f' % (B, time.time() - T0, done, len(heap), weak, float(bound() - v0), float(px)), flush=True)
        if time.time() - lsave > 1500: lsave = time.time(); save()
    g = save(); [p.terminate() for p in ps]; use = collections.Counter(nm(x['k'])[0] + (nm(x['k']).split(',')[1] if ',' in nm(x['k']) else ':%s%d' % (e.c.kindof.get(x['k'], 'y'), e.c.tau.get(x['k'], -9))) for x in N if 'kids' in x).most_common(16)
    print('BLOCK %d %s nodes %d total %d open %d leaves %d weak %d gain %.3f of %.3f  %.0fs' % (B, name[B], done, len(N), len(heap), len(fin), weak, float(g), float(px), time.time() - T0), use, flush=True); return g, px, not heap and not busy
def main(extra=None):
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--sb', type=int, default=8); a.add_argument('--sbit', type=int, default=100); a.add_argument('--thin', type=int, default=0); a.add_argument('--procs', type=int, default=4); a.add_argument('--blocks', default='1'); a.add_argument('--dcuts', default=''); a.add_argument('--first', type=int, default=0); extra and extra(a); a = a.parse_args(); T0 = time.time(); os.makedirs('out', exist_ok=True)
    e = Engine(a.model, thin=a.thin, dcuts=a.dcuts or None); X = e.c.sol(); U = check_primal.check(e.m, X)[0]; e.start(); st, v, z, y = e.solve({}); y = e.clean(y, {}); yl = e.yl.copy()
    if os.path.exists('prev/dual.pkl'): y, yl = pickle.load(open('prev/dual.pkl', 'rb')); e.yl = yl.copy(); print('prices of the earlier run')
    V0, _ = e.value(y, {}); pickle.dump((y, yl), open('out/dual.pkl', 'wb')); print('root', float(V0), 'gap', float(U - V0), '%.0fs' % (time.time() - T0), flush=True); pos = collections.defaultdict(list)
    for q, (d, *_) in enumerate(e.ext):
        for j, v_ in d.items(): pos[j].append((e.M + q, v_))
    e.colall = lambda j: list(e.m.col[j]) + pos.get(j, []); bc, br, nb, plant, cols = partition(e); e.br = br; name = {}; fgq = {}
    for q, k in enumerate([k for k in range(len(e.c.s.chains)) if e.c.s.kind[k] == 'FG']):
        for i in e.c.s.chains[k]:
            for j, _ in e.c.s.rows[i]:
                if e.m.isint[j]: fgq[j] = divmod(q, 5)
    for B in range(nb + 1): name[B] = ','.join(sorted({'%d.%d' % fgq[j] for j in np.flatnonzero(bc == B) if j in fgq})) or 'supply'
    want = [int(q) for q in a.blocks.split(',')]; res = {}; L = V0; alldone = True
    for x, B in enumerate(want):
        left = a.minutes - (time.time() - T0) / 60 - 3; g, px, ok = tree(B, left / (len(want) - x), a, (e, bc, br, yl, y, X, name)); alldone &= ok; res[str(B)] = str(g); L += g; print('BOUND %.4f gap %.1f after blocks %s' % (float(L), float(U - L), want[:x + 1]), flush=True); json.dump({'bound': str(L), 'root': str(V0), 'gains': res}, open('out/blocks.json', 'w')); json.dump({'blocks': res}, open('out/out.json', 'w'))
    if alldone: open('out/DONE', 'w').write('1')
if __name__ == '__main__': main()
