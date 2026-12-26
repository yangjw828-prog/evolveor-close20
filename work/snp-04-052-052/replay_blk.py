"""Replay of block trees. The search engine only proposes multipliers and branching trees; check_blocks verifies cuts, partition, coverage, values."""
import argparse, gzip, pickle, multiprocessing as mp, urllib.request, traceback
from blk import *
import check_blocks
from check_blocks import Bad
def certificate(m, ck, cost, cols):
    """dual vector (multiples of 1/den) for min cost*x over the rows that touch the given columns"""
    rows = sorted({i for j in cols for i, _ in m.col[j]} | {i for j in cols for i in certificate.cut.get(j, ())}); keep = sorted({j for i in rows for j in ck.rows[i]}); rn = {i: q for q, i in enumerate(rows)}; ent = [[] for _ in keep]; cx = {j: q for q, j in enumerate(keep)}
    for i in rows:
        for j, a in ck.rows[i].items(): ent[cx[j]].append((rn[i], a))
    mm = mps.Model(); mm.rname = ['r'] * len(rows); mm.lo = [ck.lo[i] for i in rows]; mm.hi = [ck.hi[i] for i in rows]; mm.offset = F(0); mm.cname = [m.cname[j] for j in keep]; mm.lb = [m.lb[j] for j in keep]; mm.ub = [m.ub[j] for j in keep]; mm.isint = [False] * len(keep); mm.cost = [cost.get(j, F(0)) for j in keep]; mm.col = ent
    g = highs(mm, threads=1); g.setOptionValue('output_flag', False); g.setOptionValue('primal_feasibility_tolerance', 1e-9); g.setOptionValue('dual_feasibility_tolerance', 1e-9); g.run(); y = g.getSolution().row_dual; o = g.getInfo().objective_function_value
    names = certificate.name; best = None
    for den in (1, 2, 12, 720, 2 ** 20):
        mu = {names[i]: F(round(v * den), den) for i, v in zip(rows, y) if round(v * den)}
        try: v = ck.lower(cost, mu)
        except Bad: continue
        if best is None or v > best[0]: best = (v, mu)
        if v >= F(round(o * 65536), 65536) - F(1, 10 ** 9): break
    return best
def cutspec(e, ck, q):
    """engine cut number q -> description with certificates"""
    d, lo, _, tag = e.ext[q]; m = e.m; c = e.c; s = c.s; nm = m.cname
    if tag in c.mult: return {'name': tag, 'mult': c.mult[tag][0], 'flip': c.mult[tag][1]}
    if tag.startswith('LEM'): return {'name': tag, 'lemma': {z[0][2]: z[1] for z in c.lemmas}[tag], 'lo': str(lo)}
    if tag[0] == 'M':
        qf, t, S1, W1, W2, ss = mircut.INFO[tag]; r = c.mir[qf]; dem = r['dem']; ints = [j for j in d if m.isint[j]]; v = {j: x for j, x in d.items() if not m.isint[j]}; v0 = sum((dem[r['cust'][k][0]][5] for k, w in W1), F(0)); U = sum((dem[n][1] for n in S1), F(0)) + v0 - sum((dem[r['cust'][k][0]][5] for k, w in W2), F(0)) + (r['safe'][t + r['lag']][2] if ss else 0); U = F(math.floor(U * 65536), 65536)
        cols = set(); 
        for ch in {r['k']} | set(r['cust']) | {s.chain[i2] for i in s.chains[r['k']] for j, x in s.rows[i] for i2, _ in m.col[j] if i2 in s.chain and s.kind[s.chain[i2]] == 'DC'}:
            for i in s.chains[ch]: cols |= {j for j, _ in s.rows[i]}
        for n in range(len(dem)): cols |= {p for _, p in dem[n][3]} | {dem[n][2]}
        if ss: cols.add(r['safe'][t + r['lag']][1])
        cols = {j for j in cols if not m.isint[j] or j in d}; a = certificate(m, ck, {**v, **{j: r['size'] for j in ints}}, cols); b = certificate(m, ck, v, {j for j in v} | {j2 for j in v for i, _ in m.col[j] for j2, _ in s.rows[i] if not m.isint[j2]})
        if a is None or b is None or a[0] + v0 < U or b[0] + v0 < 0: raise Bad('no certificate for %s: %s %s need %s %s' % (tag, a and float(a[0] + v0), b and float(b[0] + v0), float(U), 0))
        st = lambda z: {k: str(x) for k, x in z.items()}; return {'name': tag, 'mir': {'ints': [nm[j] for j in ints], 'size': str(r['size']), 'v': {nm[j]: str(x) for j, x in v.items()}, 'v0': str(v0), 'U': str(U), 'cert': st(a[1]), 'cert0': st(b[1])}}
    if tag[0] == 'D': return dict(name=tag, dp=dpspec(e, d, lo, tag))
    if tag[0] == 'U':
        kb, t, g = tag[1:].split(','); kb = int(kb); t = int(t); g = F(g); r = next(r for r in usecut.info(c) if r['kb'] == kb); use = {j: x for w in r['use'] if w <= t for j, x in r['use'][w]}; R = r['lot'] * r['N'][t]; cols = set(use)
        for ch in (r['kb'], r['kw'], r['ks']):
            for i in s.chains[ch]: cols |= {j for j, _ in s.rows[i] if not (m.isint[j] and s.kind[ch] == 'BOM')}
        a = certificate(m, ck, {j: -x for j, x in use.items()}, cols)
        if a is None or a[0] < -R: raise Bad('no certificate for %s: %s need %s' % (tag, a and float(a[0]), float(-R)))
        return {'name': tag, 'cg': {'use': {nm[j]: str(x) for j, x in use.items()}, 'R': str(R), 'g': str(g), 'cert': {k: str(x) for k, x in a[1].items()}}}
    return {'name': 'HULL%d' % q, 'hull': {nm[j]: str(v) for j, v in d.items()}, 'lo': str(lo)}
def dpspec(e, d, lo, tag):
    m = e.m; s = e.c.s; p = int(tag[1:].split(',')[0])
    if not hasattr(dpspec, 'b'): import blocks; dpspec.b = blocks.Blocks(e, False)
    b = dpspec.b; ln = [(t, l) for t in range(52) for l in b.line[p, t] if l['prods'] != (2, 3) and any(j in d for j in l['ints'] + (l['o'],) + ((l['u'],) if l['u'] is not None else ()))]; w = [t for t, _ in ln]; t0 = min(w); t1 = max(w) + 1; ln = [(t, l) for t in range(t0, t1) for l in b.line[p, t] if l['prods'] != (2, 3)]
    return {'coef': {m.cname[j]: str(v) for j, v in d.items()}, 'rhs': str(lo), 'first': t0, 'lines': [[t, [m.cname[j] for j in l['ints']]] for t, l in ln], 'raws': [{'bom': [m.rname[i] for i in s.chains[r['kb']]], 'wh': [m.rname[i] for i in s.chains[r['kw']]], 'lag': 2} for r in b.raw[p]]}
def addall(e, ck, save=None):
    """all engine cuts and branching expressions; returns engine row -> checker row"""
    m = e.m; M = e.M; mp_ = {i: i for i in range(M)}; certificate.cut = collections.defaultdict(list); certificate.name = list(m.rname); T0 = time.time(); kinds = collections.Counter(); specs = []
    for q in range(e.ncut):
        d, lo, _, tag = e.ext[q]; c = cutspec(e, ck, q); ck.add_cut(c); specs.append(c); i = len(ck.rows) - 1; mp_[M + q] = i; assert ck.rows[i] == {j: v for j, v in d.items() if v} and ck.lo[i] >= lo, ('row differs', tag, float(ck.lo[i]), float(lo)); certificate.name.append(c['name']); kinds[tag[0]] += 1
        for j in d: certificate.cut[j].append(i)
        if q + 1 == e.ncut or kinds[tag[0]] == 1 or kinds['M'] in (50, 100, 150) and tag[0] == 'M': print('cut', q, tag, 'verified', dict(kinds), '%.0fs' % (time.time() - T0), flush=True)
    for q in range(e.ncut, len(e.ext)): ck.add_cut({'name': e.ext[q][3], 'expr': {m.cname[j]: str(v) for j, v in e.ext[q][0].items()}}); mp_[M + q] = len(ck.rows) - 1
    if save:
        with gzip.open(save, 'wt') as f: json.dump({'model_sha256': m.sha256, 'cuts': specs}, f)
    return mp_
def fetch(run, name, inst='snp-04-052-052'):
    for p in ('/home/claude/runs/%s/%s' % (run, name), 'prev/' + name):
        if os.path.exists(p): return open(p, 'rb').read()
    for k in range(8):
        try: return urllib.request.urlopen('https://raw.githubusercontent.com/%s/results/%s/%s/%s' % (os.environ.get('GITHUB_REPOSITORY', ''), inst, run, name)).read()
        except Exception as x: print('fetch', name, x, flush=True); time.sleep(20 * (k + 1))
    raise RuntimeError('cannot fetch ' + name)
def leafjob(t):
    """propose multipliers (search engine), evaluate them with the checker; weak leaves are tried again from the parent node"""
    B, box, rbox, want, par = t; b, q, ck, e, rows, inv = leafjob.ctx[B]; full = lambda c, r: {**c, **{inv[i]: w for i, w in r.items()}}
    def val(y, cost):
        mult = {rows[i]: int(y[i]) for i in np.flatnonzero((y != 0) & b.Rm)}
        for i in list(mult):
            l, u = rbox.get(i, (ck.lo[i], ck.hi[i]))
            if (l if mult[i] > 0 else u) is None: del mult[i]
        return ck.value(q, mult, box, rbox, cost)
    best = None; msg = ''
    try:
        for a in range(2):
            if a:
                st, v, z, y = b.solve(full(*par)) if par else (0, 0, 0, None)
                if y is not None and st != 'inf': r = val(y, True); best = r if best is None else max(best, r)
                if best is not None and best >= want: return 'ok', best
            st, v, z, y = b.solve(full(box, rbox))
            if y is None: msg += ' ' + st; continue
            r = val(y, st != 'inf')
            if st == 'inf':
                if r > 0: return 'empty', None
                msg += ' farkas'; continue
            best = r if best is None else max(best, r)
            if best >= want: return 'ok', best
        return ('FAIL' + msg, None) if best is None else ('ok', best)
    except Exception: return 'FAIL ' + traceback.format_exc()[-600:], None
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--runs', default=''); a.add_argument('--thin', type=int, default=0); a.add_argument('--skip', default=''); a.add_argument('--procs', type=int, default=4); a.add_argument('--limit', type=int, default=0); a.add_argument('--rebuild', type=int, default=0); a = a.parse_args(); T0 = time.time(); os.makedirs('out', exist_ok=True); json.dump({'tree': 0}, open('out/none.json', 'w'))
    e = Engine(a.model, thin=a.thin); e.start(); st, v, z, y_ = e.solve({}); runs = a.runs.split(','); Y = [pickle.loads(fetch(r, 'dual.pkl')) for r in runs]; y, yl = Y[0]; assert all(np.array_equal(y, q[0]) for q in Y[1:]), 'runs use different prices'; assert len(y) == e.R; print('engine value of the stored prices', float(e.value(y, {})[0]), 'recomputed', float(v), flush=True); 
    if len(yl) != e.nA + len(e.ext) or a.rebuild: yl = np.zeros(e.nA + len(e.ext)); yl[:e.nk] = y[e.kept] / Q; yl[e.nA:] = y[e.M:] / Q * e.rs; print('LP prices rebuilt from the row prices')      # other search LP than in the run
    e.yl = yl.copy()
    ck = check_blocks.Checker(mps.read(a.model)); ck.costly = {j for j, v in enumerate(ck.m.cost) if v}; rows = addall(e, ck, 'out/cuts.json.gz'); print('ALL CUTS VERIFIED', e.ncut, '%.0fs' % (time.time() - T0), flush=True)
    bc, br, nb, plant, cols = partition(e); K = [rows[i] for i in np.flatnonzero(br == -1)]; ystar = {rows[int(i)]: F(int(y[i]), Q) for i in np.flatnonzero((y != 0) & (br == -1))}; base = ck.blocks(K, ystar, bc.tolist()); print('partition verified: coupling rows', len(K), 'blocks', nb + 1, 'constant', float(base), flush=True)
    trees = {}
    for r in runs:
        G = json.loads(fetch(r, 'blocks.json'))['gains']
        for B in G:
            J = json.loads(gzip.decompress(fetch(r, 'block%s.json.gz' % B)))
            if F(J['gain']) > 0 and B not in a.skip.split(','): trees[int(B)] = J
    ctx = {}; low = {}; jobs = []; ids = {e.m.cname[j]: ('c', int(j)) for j in e.ints}; ids.update({e.ext[q][3]: ('r', rows[e.M + q]) for q in range(e.ncut, len(e.ext))}); inv = {rows[e.M + q]: e.n + q for q in range(e.ncut, len(e.ext))}
    for B in range(nb + 1):
        q = ck.prepare(B, Q); Rm = np.flatnonzero((br == B) & (y != 0)); r0 = ck.value(q, {rows[int(i)]: int(y[i]) for i in Rm}, {}, {}); low[B] = r0
        if B in trees:
            assert trees[B]['block'] == B; L_ = ck.tree_leaves(trees[B]['nodes'], ids.__getitem__); print('block', B, trees[B]['name'], 'root value %.4f claimed gain %.3f leaves %d' % (float(r0), float(F(trees[B]['gain'])), len(L_)), flush=True); goal = r0 + F(trees[B]['gain']) - F(1, 100); jobs += [(B, box, rbox, goal, par) for box, rbox, n, par in L_][:a.limit or None]; ctx[B] = (Sub(e, B, bc, br, yl, y), q, ck, e, rows, inv)
    root = base + sum(low.values()); print('ROOT %.6f' % float(root), root, flush=True); leafjob.ctx = ctx; mn = {}; fail = collections.Counter(); cnt = collections.Counter(); e.g = None
    def init():
        for c in ctx.values(): c[0].start()
    last = time.time()
    with mp.get_context('fork').Pool(a.procs, init) as P:
        for t, r in zip(jobs, P.imap(leafjob, jobs, 8)):
            B = t[0]; cnt[B] += 1
            if r[0].startswith('FAIL'):
                fail[B] += 1
                if fail[B] < 4: print('block', B, r[0][-300:], flush=True)
            elif r[1] is not None: mn[B] = min(mn.get(B, r[1]), r[1])
            if time.time() - last > 300: last = time.time(); print('%.0fs' % (time.time() - T0), {b: (cnt[b], round(float(mn[b] - low[b]), 3) if b in mn else None, fail[b]) for b in cnt}, flush=True)
            if time.time() - T0 > a.minutes * 60: break
    tot = root; res = {}; want = collections.Counter(t[0] for t in jobs)
    for B in trees:
        ok = cnt[B] == want[B] and not fail[B] and B in mn and not a.limit; g = mn[B] - low[B] if B in mn else F(0); res[B] = dict(ok=ok, leaves=cnt[B], of=want[B], fail=fail[B], gain=str(g)); print('REPLAY block', B, 'ACCEPTED' if ok else 'INCOMPLETE', 'leaves %d of %d fail %d gain %.4f' % (cnt[B], want[B], fail[B], float(g)), flush=True)
        if ok: tot += max(g, F(0))
    json.dump(dict(L=str(tot), root=str(root), blocks=res), open('out/strong.json', 'w')); print('VERIFIED L = %.6f' % float(tot), tot, '%.0fs' % (time.time() - T0), flush=True)
if __name__ == '__main__': main()
