"""Block bound. The rows that tie the plants together (shared components, components without lots, total weekly load and rounding cuts over them)
keep the root dual y*. What is left splits into independent blocks; every block gets its own branch and bound and the gains add up:
    bound = value(y*) + sum over blocks ( min over leaves value_B(leaf) - value_B(y*) ).   All values are exact integers."""
import argparse, heapq, gzip, pickle, multiprocessing as mp, traceback
from bnb import *
import scipy.sparse as sp
def partition(e):
    m = e.m; s = e.c.s; R = e.R; K = set(); haswh = set()
    for k, ch in enumerate(s.chains):
        if s.kind[k] == 'WH':
            for t, i in enumerate(ch):
                for j, v in s.rows[i]:
                    if v == -1 and not m.isint[j]:
                        for i2, _ in m.col[j]:
                            if i2 in s.chain and s.kind[s.chain[i2]] == 'BOM': haswh.add(s.chain[i2])
    plant = {}
    for q, k in enumerate([k for k in range(len(s.chains)) if s.kind[k] == 'FG']):
        for i in s.chains[k]:
            for j, v in s.rows[i]:
                if m.isint[j]: plant[j] = q // 5
    for k, ch in enumerate(s.chains):
        if s.kind[k] == 'BOM' and (k not in haswh or len({plant[j] for i in ch for j, _ in s.rows[i] if j in plant}) > 1): K |= set(ch)
    for i in range(s.M):
        if i not in s.chain and len(s.rows[i]) > 12: K.add(i)
    for q, (d, *_, tag) in enumerate(e.ext):
        if len({plant[j] for j in d if j in plant}) > 1: K.add(e.M + q)
    par = list(range(e.n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    cols = [[] for _ in range(R)]
    for j in range(e.n):
        for i, _ in m.col[j]: cols[i].append(j)
    for q, (d, *_) in enumerate(e.ext): cols[e.M + q] = list(d)
    for i in range(R):
        if i in K or not cols[i]: continue
        a = find(cols[i][0])
        for j in cols[i][1:]:
            b = find(j)
            if a != b: par[b] = a
    root = np.array([find(j) for j in range(e.n)]); cnt = collections.Counter(); has = collections.Counter()
    for j in e.ints: has[root[j]] += 1
    ids = {r: q for q, r in enumerate(sorted(has, key=lambda r: -has[r]))}; bc = np.array([ids.get(r, len(ids)) for r in root]); br = np.full(R, len(ids))
    for i in range(R):
        if i in K: br[i] = -1
        elif cols[i]: br[i] = bc[cols[i][0]]
    return bc, br, len(ids), plant, cols
class Sub(Engine):
    def __init__(b, e, B, bc, br, yl, y):
        b.__dict__.update(e.__dict__); b.full = e; b.B = B; b.yl0 = yl.copy(); b.y0 = y; b.J = np.flatnonzero(bc == B); b.Rm = br == B; b.ints = np.array([j for j in e.ints if bc[j] == B]); inJ = np.zeros(e.n, bool); inJ[b.J] = True
        # exact data restricted to the block
        ps = e.pos; ln = np.diff(np.r_[e.st, len(e.ri)]); keepc = inJ[ps]; owner = np.repeat(np.arange(len(ps)), ln); ke = keepc[owner]; b.bpos = ps[keepc]; b.bri = e.ri[ke]; b.bav = e.av[ke]; b.bst = np.cumsum(np.r_[0, ln[keepc]])[:-1]; b.bcost = e.cost[b.J]; b.jx = {int(j): q for q, j in enumerate(b.J)}; b.bposx = np.array([b.jx[int(j)] for j in b.bpos])
        b.bL = e.L[b.J]; b.bU = e.Uu[b.J]; b.bbu = e.bad_u[b.J]; b.bbl = e.bad_l[b.J]
        # block LP cut out of the search LP, coupling rows priced
        lp = e.g.getLp(); M_ = sp.csc_matrix((np.array(lp.a_matrix_.value_), np.array(lp.a_matrix_.index_), np.array(lp.a_matrix_.start_)), shape=(lp.num_row_, lp.num_col_)); A = e.A; own = np.full(lp.num_col_, -1); own[:len(A.old)] = bc[np.array(A.old)]
        for p, q in A.ocol.items(): own[q] = bc[p]
        assert (own >= 0).all(); rowb = np.full(lp.num_row_, -9); coo = M_.tocoo()
        rk = np.array([br[i] for i in A.rows] + [-5] * (e.nA - len(A.rows)) + list(br[e.M:])); b.lc = np.flatnonzero(own == B); touch = np.zeros(lp.num_row_, bool); touch[coo.row[own[coo.col] == B]] = True; lr = np.flatnonzero(touch & (rk != -1)); b.lr = lr
        mix = touch & (rk != -1); oth = np.zeros(lp.num_row_, bool); oth[coo.row[own[coo.col] != B]] = True; assert not (mix & oth).any(), 'row shared between blocks'
        yk = np.where(rk == -1, yl, 0.0); cost = np.array(lp.col_cost_) - M_.T @ yk; S_ = M_[lr][:, b.lc].tocsc(); n2 = highspy.HighsLp(); n2.num_col_ = len(b.lc); n2.num_row_ = len(lr); n2.col_cost_ = cost[b.lc]; n2.col_lower_ = np.array(lp.col_lower_)[b.lc]; n2.col_upper_ = np.array(lp.col_upper_)[b.lc]; n2.row_lower_ = np.array(lp.row_lower_)[lr]; n2.row_upper_ = np.array(lp.row_upper_)[lr]
        n2.a_matrix_.format_ = highspy.MatrixFormat.kColwise; n2.a_matrix_.start_ = S_.indptr; n2.a_matrix_.index_ = S_.indices; n2.a_matrix_.value_ = S_.data; b.lp = n2; b.cost0 = cost[b.lc]; rx = {int(r): q for q, r in enumerate(lr)}; cx = {int(q): x for x, q in enumerate(b.lc)}
        b.ncol = {int(j): cx[int(e.newcol[j])] for j in b.ints}; b.xrow = {q: rx[e.nA + q] for q in range(len(e.ext)) if e.nA + q in rx}; op = set(e.open_.tolist()); b.opn = np.array([x for x, q in enumerate(b.lc) if q in op], dtype=np.int32)
        b.zmap = [(x, A.old[q]) for x, q in enumerate(b.lc) if q < len(A.old)]; b.zx = np.array([x for x, _ in b.zmap]); b.zj = np.array([j for _, j in b.zmap])
    def start(b):
        g = highspy.Highs(); g.setOptionValue('output_flag', False); g.setOptionValue('threads', 1); g.passModel(b.lp); g.setOptionValue('dual_feasibility_tolerance', 1e-9); g.setOptionValue('primal_feasibility_tolerance', 1e-7); b.g = g; b.cur = {}; b.sh = b.eps; return g
    def shift(b, eps):
        b.sh = eps
        if len(b.opn): b.g.changeColsCost(len(b.opn), b.opn, b.cost0[b.opn] + b.eps - eps)
    def one(b, k, bd):
        f = lambda v, d: d if v is None else float(v)
        if k < b.n: l, u = bd or (b.lb[k], b.ub[k]); b.g.changeColBounds(b.ncol[k], f(l, -INF), f(u, INF))
        else: l, u = bd or (None, None); b.g.changeRowBounds(b.xrow[k - b.n], f(l, -INF), f(u, INF))
    def bvalue(b, y, box, fac=1):
        e = b.full; yo = y.astype(object); lo, hi, nlo, nhi = e.LO, e.HI, e.nlo, e.nhi; L, U = b.bL, b.bU; rk = [k for k in box if k >= e.n]; ck = [k for k in box if k < e.n]
        if rk:
            lo, hi, nlo, nhi = lo.copy(), hi.copy(), nlo.copy(), nhi.copy()
            for k in rk: l, u = box[k]; r = e.M + k - e.n; nlo[r] = l is None; nhi[r] = u is None; lo[r] = 0 if l is None else int(l) * e.DB; hi[r] = 0 if u is None else int(u) * e.DB
        if ck:
            L, U = L.copy(), U.copy()
            for k in ck: l, u = box[k]; L[b.jx[k]] = int(l) * e.DB; U[b.jx[k]] = int(u) * e.DB
        kill = b.Rm & (((y > 0) & nlo) | ((y < 0) & nhi))
        if kill.any(): y = np.where(kill, 0, y); yo = y.astype(object)
        nz = np.flatnonzero((y != 0) & b.Rm); val = int(np.sum(yo[nz] * np.where(y[nz] > 0, lo[nz], hi[nz]))) * e.DA if len(nz) else 0
        d = b.bcost * fac; d[b.bposx] = d[b.bposx] - np.add.reduceat(b.bav * yo[b.bri], b.bst); neg = d < 0; pos = d > 0
        if ((neg & b.bbu) | (pos & b.bbl)).any(): return None, 1
        val += int(np.sum(d[neg] * U[neg])) + int(np.sum(d[pos] * L[pos])); return F(val, Q * e.DA * e.DB), None
    def full_y(b, yb, fac=1):
        yl = b.yl0.copy() if fac else np.zeros_like(b.yl0); yl[b.lr] = yb; y = b.full.lift(yl, fac); return np.where(b.Rm | (b.y0 != 0) & ~b.Rm, np.where(b.Rm, y, b.y0 * fac), 0)
    def solve(b, box, basis=None):
        b.setbox(box)
        if basis is not None: b.g.setBasis(basis)
        for a in range(5):
            b.g.setOptionValue('time_limit', b.g.getRunTime() + 60); b.g.run(); st = b.g.getModelStatus()
            if st == MS.kInfeasible:
                r = b.g.getDualRay()
                if r[1]:
                    ray = np.array(r[2]); ray = ray / max(1e-300, np.abs(ray).max())
                    for sg in (1, -1):
                        for sc in (1e3, 1.0, 1e6):
                            y = b.full_y(sg * sc * ray, 0); v, miss = b.bvalue(y, box, 0)
                            if v is not None and v > 0: return 'inf', None, None, y
                    if getattr(b, 'ylb', None) is not None:
                        best = None
                        for sg in (1, -1):
                            for sc in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
                                y = b.full_y(b.ylb + sg * sc * ray); v, miss = b.bvalue(y, box)
                                if v is not None and (best is None or v > best[0]): best = (v, y)
                        if best: return 'ok', best[0], None, best[1]
                return 'inf?', None, None, None
            if st != MS.kOptimal: b.g.clearSolver(); b.failed = getattr(b, 'failed', 0) + 1; continue
            sol = b.g.getSolution(); yb = np.array(sol.row_dual); y = b.full_y(yb); v, miss = b.bvalue(y, box)
            if v is not None: b.ylb = yb; break
            b.shift(b.sh * 8 if b.sh else 1e-8)
        else: return 'open', None, None, None
        z = np.zeros(b.n); z[b.zj] = np.array(sol.col_value)[b.zx]; b.lpobj = b.g.getInfo().objective_function_value
        if b.sh != b.eps: b.shift(b.eps)
        return 'ok', v, z, y
    def value(b, y, box, fac=1): return b.bvalue(y, box, fac)
def pay(e, bc, y, X, B):
    """exact cost of the best known solution inside block B at the coupling prices"""
    J = np.flatnonzero(bc == B); K = None; tot = F(0)
    for j in J:
        if X[j]: tot += X[j] * (e.m.cost[j] - sum((v * F(int(y[i]), Q) for i, v in e.colall(j) if e.br[i] == -1), F(0)))
    return tot
def job(a):
    B, minutes, args = a; e, bc, br, yl, y, X, name = job.ctx
    try:
        T0 = time.time(); b = Sub(e, B, bc, br, yl, y); b.start(); v0, _ = b.bvalue(y, {}); px = pay(e, bc, y, X, B) - v0; args.target = 0.0; w = Worker(b, args); w.e = b; st, v, z, _ = b.solve({}); lp0 = b.lpobj; v1 = v
        room = float(px); args.target = lp0 + room; print('block %d %s: ints %d LP %dx%d root %s value-V0 %.3f best solution pays %.2f  %.1fs' % (B, name[B], len(b.ints), b.lp.num_row_, b.lp.num_col_, st, float(v - v0), room, time.time() - T0), flush=True)
        N = [dict(b=max(v, v0), box={}, bas=None)]; heap = [(N[0]['b'], 0)]; done = 0; fin = []; stuck = 0; goal = v0 + px; last = time.time(); hist = []; lim = args.goal * px + v0 if args.goal else goal
        def bound(): return min([h[0] for h in heap[:1]] + [f for f in fin] + [goal])
        while heap and time.time() - T0 < minutes * 60 and heap[0][0] < lim:
            bb, i = heapq.heappop(heap); r = w.node(N[i]['box'], N[i]['bas'], None); done += 1; N[i]['bas'] = None
            if r.get('dead'): N[i]['dead'] = True
            elif 'k' not in r:
                N[i]['b'] = max(N[i]['b'], r.get('b') or N[i]['b']); fin.append(N[i]['b']); N[i]['leaf'] = r['stuck'][-300:] if isinstance(r['stuck'], str) else 1; stuck += 1
                if r['stuck'] != 'integral': print('block', B, 'leaf', r['stuck'][-200:], float(N[i]['b'] - v0), flush=True)
            else:
                k = r['k']; box = N[i]['box']; l, u = box.get(k) or ((e.lb[k], e.ub[k]) if k < e.n else (None, None)); ks = []
                for (b_, bas), bx in zip(r['kids'], ({**box, k: (l, F(r['fl']))}, {**box, k: (F(r['fl'] + 1), u)})):
                    q = len(N); ks.append(q)
                    if b_ is None: N.append(dict(b=goal, box=bx, bas=None, dead=True)); continue
                    b_ = max(b_, N[i]['b']); N.append(dict(b=b_, box=bx, bas=bas))
                    if b_ < goal: heapq.heappush(heap, (b_, q))
                    else: N[q]['bas'] = None
                N[i].update(k=k, fl=r['fl'], kids=ks)
            if time.time() - last > 240: last = time.time(); print('block %d %.0fs nodes %d open %d gain %.2f of %.2f' % (B, time.time() - T0, done, len(heap), float(bound() - v0), room), flush=True)
        g = bound() - v0; nm = lambda k: e.m.cname[k] if k < e.n else e.ext[k - e.n][3]; q = [dict(b=str(x['b'] - v0)) for x in N]
        for i, x in enumerate(N):
            if 'kids' in x: q[i].update(v=nm(x['k']), f=int(x['fl']), l=x['kids'][0], r=x['kids'][1])
            elif x.get('dead'): q[i]['dead'] = True
        with gzip.open('out/block%d.json.gz' % B, 'wt') as f: json.dump(dict(block=B, name=name[B], gain=str(g), nodes=q), f)
        use = collections.Counter(nm(x['k'])[0] + (nm(x['k']).split(',')[1] if ',' in nm(x['k']) else ':%s%d' % (e.c.kindof.get(x['k'], 'y'), e.c.tau.get(x['k'], -9))) for x in N if 'kids' in x).most_common(9)
        print('BLOCK %d %s DONE nodes %d open %d finished leaves %d gain %.3f of %.3f  %.0fs' % (B, name[B], done, len(heap), len(fin), float(g), room, time.time() - T0), use, 'lp retries', getattr(b, 'failed', 0), flush=True); return B, g, px
    except Exception: print('block', B, traceback.format_exc()[-1500:], flush=True); return B, F(0), F(0)
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--sb', type=int, default=8); a.add_argument('--sbit', type=int, default=100); a.add_argument('--thin', type=int, default=9); a.add_argument('--procs', type=int, default=4); a.add_argument('--blocks', default=''); a.add_argument('--each', type=float, default=0); a.add_argument('--goal', type=float, default=0); a = a.parse_args(); T0 = time.time()
    e = Engine(a.model, thin=a.thin); X = e.c.sol(); U = check_primal.check(e.m, X)[0]; e.start(); st, v, z, y = e.solve({}); y = e.clean(y, {}); V0, _ = e.value(y, {}); print('root', float(V0), 'gap', float(U - V0), '%.0fs' % (time.time() - T0), flush=True); yl = e.yl.copy()
    pos = [collections.defaultdict(list) for _ in range(1)][0]
    for q, (d, *_) in enumerate(e.ext):
        for j, v_ in d.items(): pos[j].append((e.M + q, v_))
    e.colall = lambda j: list(e.m.col[j]) + pos.get(j, []); bc, br, nb, plant, cols = partition(e); e.br = br; fgq = {}
    for q, k in enumerate([k for k in range(len(e.c.s.chains)) if e.c.s.kind[k] == 'FG']):
        for i in e.c.s.chains[k]:
            for j, _ in e.c.s.rows[i]:
                if e.m.isint[j]: fgq[j] = divmod(q, 5)
    name = {}; tot = F(0); pt = F(0)
    for B in range(nb + 1): name[B] = ','.join(sorted({'%d.%d' % fgq[j] for j in np.flatnonzero(bc == B) if j in fgq})) or 'supply'
    sizes = collections.Counter(bc.tolist()); print('blocks', nb, {B: (name[B], sizes[B]) for B in range(nb + 1)}, 'coupling rows', int((br == -1).sum()), flush=True)
    # exact additivity check: coupling rows + all blocks = value(y)
    rk = [i for i in np.flatnonzero(y) if br[i] == -1]; vk = sum((F(int(y[i]), Q) * (e.lo[i] if y[i] > 0 else e.hi[i]) for i in rk), F(0)) + e.m.offset; act = {i: F(0) for i in rk}
    pays = {}
    for B in range(nb + 1):
        b = Sub.__new__(Sub); b.full = e; b.J = np.flatnonzero(bc == B); b.Rm = br == B; inJ = np.zeros(e.n, bool); inJ[b.J] = True; ln = np.diff(np.r_[e.st, len(e.ri)]); keepc = inJ[e.pos]; ke = np.repeat(keepc, ln); b.bpos = e.pos[keepc]; b.bri = e.ri[ke]; b.bav = e.av[ke]; b.bst = np.cumsum(np.r_[0, ln[keepc]])[:-1]; b.bcost = e.cost[b.J]; jx = {int(j): q for q, j in enumerate(b.J)}; b.jx = jx; b.bposx = np.array([jx[int(j)] for j in b.bpos], dtype=int); b.bL = e.L[b.J]; b.bU = e.Uu[b.J]; b.bbu = e.bad_u[b.J]; b.bbl = e.bad_l[b.J]
        v0 = b.bvalue(y, {})[0] if len(b.bpos) else F(0); tot += v0; pays[B] = pay(e, bc, y, X, B) - v0
    print('additive', tot + vk == V0, float(tot + vk - V0), 'pays', {name[B]: round(float(p), 1) for B, p in pays.items() if p}, 'coupling slack', float(U - V0 - sum(pays.values())), flush=True)
    want = [int(q) for q in a.blocks.split(',')] if a.blocks else [B for B in sorted(range(nb), key=lambda B: -pays[B]) if pays[B] > 20]; job.ctx = (e, bc, br, yl, y, X, name); left = a.minutes - (time.time() - T0) / 60 - 4; each = a.each or left * a.procs / max(a.procs, len(want)); keep = e.g; os.makedirs('out', exist_ok=True)
    e.g.getLp(); res = []
    with mp.get_context('fork').Pool(a.procs, maxtasksperchild=1) as P:
        for r in P.imap_unordered(job, [(B, each, a) for B in want], 1): res.append(r); L = V0 + sum(g for _, g, _ in res); print('BOUND %.4f gap %.1f rel %.3g after %d blocks' % (float(L), float(U - L), float((U - L) / U), len(res)), flush=True); json.dump({'bound': str(L), 'gains': {str(B): str(g) for B, g, _ in res}}, open('out/blocks.json', 'w'))
    pickle.dump((y, yl), open('out/dual.pkl', 'wb'))
if __name__ == '__main__': main()
