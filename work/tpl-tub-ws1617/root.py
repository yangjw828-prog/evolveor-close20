"""Root LP of the aggregated model: value, per-course gap table, fractional structure."""
import sys, time, collections, argparse, multiprocessing as mp
import numpy as np
import agg, lpm, check_primal
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--minutes', type=float); a = ap.parse_args()
C = collections.Counter; dd = collections.defaultdict; t0 = time.time()
A = agg.load(a.model); L = lpm.build(A); print('%.0fs' % (time.time() - t0), 'cols', len(L.cn), 'rows', len(L.rn), 'nnz', len(L.rv), 'cols', C(n[0] for n in L.cn), 'rows', C(n[0] for n in L.rn), flush=True)
xo = check_primal.read_sol(A.m, a.model.replace('.mps.gz', '.sol.gz')); y = lpm.project(A, L, xo)
import scipy.sparse as sp
M = sp.csr_matrix((L.rv, (L.ri, L.rj)), shape=(len(L.rn), len(L.cn))); act = M @ y; c = np.array(L.c, float)
print('projected U', c @ y, 'row viol', np.maximum(np.array(L.lo) - act, act - np.array(L.hi)).max(), 'bound viol', np.maximum(np.array(L.l) - y, y - np.array(L.u)).max(), flush=True)
def work(meth, q):
    t = time.time(); h = L.highs(); h.setOptionValue('output_flag', True); h.setOptionValue('log_to_console', False); h.setOptionValue('log_file', 'out/highs-%s.log' % meth)
    h.setOptionValue('threads', 1 if meth != 'hipo' else 2)
    if meth in ('ipm', 'hipo'): h.setOptionValue('solver', meth)
    elif meth == 'pdlp': h.setOptionValue('solver', 'pdlp'); h.setOptionValue('primal_feasibility_tolerance', 1e-5); h.setOptionValue('dual_feasibility_tolerance', 1e-5)
    else: h.setOptionValue('solver', 'simplex'); h.setOptionValue('simplex_strategy', 1)
    st = h.run(); s = h.getSolution(); q.put((meth, str(h.getModelStatus()), h.getInfo().objective_function_value, time.time() - t, np.array(s.col_value), np.array(s.row_dual)))
q = mp.Queue(); ps = [mp.Process(target=work, args=(k, q)) for k in ('ipm', 'simplex', 'pdlp')]; [p.start() for p in ps]
got = None
while time.time() - t0 < a.minutes * 60:
    try: meth, st, ob, tt, x, du = q.get(timeout=30)
    except Exception:
        if not any(p.is_alive() for p in ps): break
        continue
    print('LP', meth, st, ob, '%.0fs' % tt, flush=True)
    if 'kOptimal' in st and meth != 'pdlp': got = (x, du); break
[p.terminate() for p in ps]
import os
for f in sorted(os.listdir('out')):
    if f.startswith('highs-'): print('==', f); print(''.join(open('out/' + f).readlines()[-25:]))
if got is None: sys.exit('no LP')
x, du = got; np.savez_compressed('out/root.npz', x=x, du=du)
def tab(x):
    t = dd(lambda: dd(float))
    for j in np.flatnonzero(np.abs(x) > 1e-9):
        n = L.cn[j]; v = A.gv[n[1]] if n[0] in 'cz' else (n[2] if n[0] in 'xa' else n[1]); t[v][n[0]] += L.c[j] * x[j]
    return t
tl, tu = tab(x), tab(y); fr = dd(C)
for j in range(len(x)):
    if L.int[j] and abs(x[j] - round(x[j])) > 1e-6: n = L.cn[j]; v = A.gv[n[1]] if n[0] in 'cz' else (n[2] if n[0] in 'xa' else n[1]); fr[v][n[0]] += 1
tot = 0
for v in sorted(A.T):
    d = {k: round(tu[v][k] - tl[v][k], 2) for k in 'xacdwb'}; s = sum(tu[v][k] - tl[v][k] for k in 'xacdwb'); tot += s
    print('v', v, 'U-LP %.2f' % s, d, 'frac', dict(fr[v]), 'T', L.T[v], 'preN', sum(n for (vv, P), n in L.preN.items() if vv == v), 'nfrac', [(P, round(x[L.cid['n', v, P]], 3), int(y[L.cid['n', v, P]])) for P in L.byP[v] if abs(x[L.cid['n', v, P]] - round(x[L.cid['n', v, P]])) > 1e-6][:12])
print('total diff', tot); dual = dd(float); dn = C()
for i in np.flatnonzero(np.abs(du) > 1e-7): dual[L.rn[i][0]] += abs(du[i]); dn[L.rn[i][0]] += 1
print('dual mass', dict(dual), dict(dn))
