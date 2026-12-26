"""Cuts from the exact residue programme of one plant: sum of line costs at prices d + priced component stock >= g (customer side stays linear in the LP)."""
from fdp import *
SCL = 1024; F0, F1 = 240, 6810
def glib():
    if not hasattr(glib, 'L'):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gdp.cpp'); so = os.path.join(tempfile.mkdtemp(), 'gdp.so'); subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', so, src]); glib.L = ctypes.CDLL(so)
    return glib.L
class Residue:
    def __init__(z, b, t0=0, t1=51):
        z.b = b; z.e = b.e; z.t0 = t0; z.t1 = t1; z.den = Q * b.e.DA; z.n = 0; flib(); glib(); z.pool = ThreadPoolExecutor(4)
        for p in range(4):
            for r in b.raw[p]: u = [int(r['use'].get((p, k), 0)) for k in (0, 1, 4)]; L = int(r['lot']); assert (5 * u[0] - F0 * u[2]) % L == 0 and (2 * u[1] - F1 * u[2]) % L == 0 and (NC * u[2]) % L == 0 and all(x['J0'] == 0 for x in r['weeks'])
    def reduced(z, y):
        """reduced costs without line rows, hull rows and programme cuts"""
        e = z.e; y = y.copy(); y[z.b.zero] = 0; y[z.b.hullrows] = 0
        for q in range(e.ncut):
            if e.ext[q][3][0] == 'D': y[e.M + q] = 0
        yo = y.astype(object); d = e.cost.copy(); d[e.pos] = d[e.pos] - np.add.reduceat(e.av * yo[e.ri], e.st); return d
    def tables(z, p, d, cap):
        """line tables of the plant: like Blocks.tables, one plant only"""
        keep = z.b.line; z.b.line = {(p, t): [l for l in keep[p, t] if l['prods'] != (2, 3)] for t in range(z.t0, z.t1)}
        try: return z.b.tables(d, {}, int(cap * MU))
        finally: z.b.line = keep
    def run(z, p, d, cap=3000, back=False, fixed=None):
        b = z.b; T0 = int(cap * UN); tab = z.tables(p, d, cap); off = [0]; x0 = []; x1 = []; pc = []; off4 = [0]; x4 = []; pc4 = []; mn = F(0); W = range(z.t0, z.t1)
        for t in W:
            G = {}
            for l in b.line[p, t]:
                if l['prods'] == (2, 3): continue
                m0, pts, cs = tab[l['ints']]; mn += F(m0, MU); c = np.minimum(cs // (MU // UN), IB).astype(np.int32); two = len(pts) == 2; g = np.full((int(pts[0].max()) + 1, int(pts[1].max()) + 1 if two else 1), IB, np.int32); g[pts[0], pts[1] if two else 0] = c; g = np.ascontiguousarray(g)
                if two in G: H = G[two]; C = np.zeros((H.shape[0] + g.shape[0] - 1, H.shape[1] + g.shape[1] - 1), np.int32); flib().conv2(P_(H), *H.shape, P_(g), *g.shape, P_(C), T0); g = C
                G[two] = g
            i, j = np.nonzero(G[True] < T0); c = G[True][i, j]; o = np.argsort(c, kind='stable'); x0.append(i[o]); x1.append(j[o]); pc.append(c[o]); off.append(off[-1] + len(o)); g = G[False].ravel(); i = np.flatnonzero(g < T0); o = i[np.argsort(g[i], kind='stable')]; x4.append(o); pc4.append(g[o]); off4.append(off4[-1] + len(o))
        raws = sorted(b.raw[p], key=lambda r: -r['lot']); use = [int(r['use'].get((p, k), 0)) for k in (0, 1, 4) for r in raws]; tb = np.zeros((len(W), 706), np.int64); pr = {}
        for n, t in enumerate(W):
            o = 0
            for r in raws: lot = int(r['lot']); s = max(0, min(int(d[j] * UN // z.den) for j in r['weeks'][t]['st'])); pr[r['kw'], t] = s; tb[n, o:o + lot] = s * np.arange(lot); o += lot
        n = len(W); keep = np.zeros((n + 1) * 10 * NC, np.int32) if back else None; w = np.zeros(1, np.int64); cl = i32(np.full(n, T0)); fixed = (z.t0 == 0) if fixed is None else fixed
        v = glib().gdp(n, NC, F0, F1, P_(i64(off)), P_(i32(np.concatenate(x0))), P_(i32(np.concatenate(x1))), P_(i32(np.concatenate(pc))), P_(cl), P_(i64(off4)), P_(i32(np.concatenate(x4))), P_(i32(np.concatenate(pc4))), P_(cl), P_(i32(use)), P_(i32([620, 56, 30])), P_(i32(np.minimum(tb, IB // 4))), 706, P_(i32([0, 620, 676])), int(fixed), P_(keep) if back else None, P_(w)); z.work = int(w[0]); return F(int(v), UN), mn, pr
    def cut(z, p, d, g, mn, pr, tag=None):
        """valid row over the original columns scaled by SCL"""
        b = z.b; co = {}; z.n += 1; mic = lambda j: F(int(d[j] * MU // z.den), MU)
        for t in range(z.t0, z.t1):
            for l in b.line[p, t]:
                if l['prods'] == (2, 3): continue
                for j in l['ints'] + (l['o'],) + ((l['u'],) if l['u'] is not None else ()): co[j] = mic(j)
            for r in b.raw[p]:
                for j in r['weeks'][t]['st']: assert j not in co; co[j] = F(pr[r['kw'], t], UN)
        return {j: v * SCL for j, v in co.items() if v}, (g + mn) * SCL, tag or 'D%d,%d' % (p, z.n)
