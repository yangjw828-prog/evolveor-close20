"""Exact tolls and potentials for a given support, written as an original-name .sol (checked by tools/check_primal.py)."""
from core import *
def exact_witness(net, TL, support, out):
    ub = np.zeros(net.m); ub[list(support)] = inf
    while True:
        ok, t = TL.feas(ub)
        if not ok: return False
        for den in (1, 2, 6, 60, 1000):          # tolls in units of 1/(SC*den)
            ti = np.rint(np.maximum(t, 0) * SC * den); ti[ub == 0] = 0
            if np.abs(ti - np.maximum(t, 0) * SC * den).max() > 1e-3 * den and den < 1000: continue
            ti = ti.astype(np.int64); l = net.l * den; lb = np.where(net.lb == NONE, NONE, net.lb * den); d = np.zeros((net.K, net.n), np.int64); good = True
            for k in range(net.K):
                A = [(int(net.u[a]), int(net.h[a]), int(l[a] + ti[a])) for a in range(net.m)] + [(int(net.h[a]), int(net.u[a]), -int(lb[k, a] + ti[a])) for a in range(net.m) if lb[k, a] != NONE]
                D = [0] * net.n; ch = True
                for _ in range(net.n + 1):
                    ch = False
                    for u, h, c in A:
                        if D[u] + c < D[h]: D[h] = D[u] + c; ch = True
                    if not ch: break
                if ch: good = False; break
                d[k] = D
            if good:
                q = SC * den; m = net.M
                with open(out, 'w') as f:
                    f.write('=obj= %d\n' % len(support))
                    for a in support: f.write('%s 1\n' % net.xname[a])
                    for a in range(net.m):
                        if ti[a]: assert a in set(support) and ti[a] <= 1000 * q; f.write('%s %s\n' % (m.cname[net.arcs[a]], F(int(ti[a]), q)))
                    for (k, v), j in net.pivar.items():
                        if d[k][v]: f.write('%s %s\n' % (m.cname[j], F(int(d[k][v]), q)))
                return True
        raise RuntimeError('rounding failed')
if __name__ == '__main__':
    net = Net(sys.argv[1]); S = net.incumbent(sys.argv[2]); print(len(S)); print(exact_witness(net, Toll(net), S, sys.argv[3]))
