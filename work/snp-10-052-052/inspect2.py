"""Second structure dump: coarse classes with full samples, LP versus incumbent cost by class."""
import sys, os, argparse, collections, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from fractions import Fraction as F
import numpy as np, highspy, mps, check_primal
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
t0 = time.time(); m = mps.read(a.model); n = len(m.cname); k = len(m.rname)
rows = [[] for _ in range(k)]
for j, c in enumerate(m.col):
    for i, v in c: rows[i].append((j, v))
f = lambda v: 'inf' if v is None else ('0' if v == 0 else '1' if v == 1 else 'v')
cc = [('I' if m.isint[j] else 'C', f(m.ub[j]), (m.cost[j] > 0)) for j in range(n)]
sense = lambda i: 'E' if m.lo[i] == m.hi[i] else 'R' if m.lo[i] is not None and m.hi[i] is not None else 'G' if m.lo[i] is not None else 'L'
rc = [(sense(i), (m.lo[i] if m.lo[i] is not None else m.hi[i]) > 0) for i in range(k)]
sg = lambda v: '+' if v > 0 else '-'
def canon(xs):
    d = {}
    for x in sorted(set(xs), key=repr): d[x] = len(d)
    return [d[x] for x in xs]
ci = canon(cc); ri = canon(rc)
for rnd in range(1):
    ri = canon([(ri[i], tuple(sorted({(ci[j], sg(v)) for j, v in rows[i]}))) for i in range(k)])
    ci = canon([(ci[j], tuple(sorted({(ri[i], sg(v)) for i, v in m.col[j]}))) for j in range(n)])
R = collections.defaultdict(list); C = collections.defaultdict(list)
for i, x in enumerate(ri): R[x].append(i)
for j, x in enumerate(ci): C[x].append(j)
def rs(i, lim=40):
    return '%s [R%d] %s %s : ' % (m.rname[i], ri[i], None if m.lo[i] is None else float(m.lo[i]), None if m.hi[i] is None else float(m.hi[i])) + ' '.join('%+.12g*%s(C%d)' % (float(v), m.cname[j], ci[j]) for j, v in rows[i][:lim]) + (' ...%d' % len(rows[i]) if len(rows[i]) > lim else '')
def cs(j): return '%s C%d %s [%s,%s] cost %s : ' % (m.cname[j], ci[j], 'I' if m.isint[j] else 'C', m.lb[j], m.ub[j], m.cost[j]) + ' '.join('%s(R%d):%.12g' % (m.rname[i], ri[i], float(v)) for i, v in m.col[j][:40])
print('=== R'); 
for x, l in sorted(R.items(), key=lambda t: t[1][0]):
    rh = [float(m.lo[q] if m.lo[q] is not None else m.hi[q]) for q in l]
    print('R%d n=%d %s nnz %d..%d rhs %g..%g rows %s..%s cols %s' % (x, len(l), sense(l[0]), min(len(rows[q]) for q in l), max(len(rows[q]) for q in l), min(rh), max(rh), m.rname[l[0]], m.rname[l[-1]], collections.Counter(('C%d' % ci[j]) + sg(v) for q in l for j, v in rows[q]).most_common(12)))
print('=== C')
for x, l in sorted(C.items(), key=lambda t: t[1][0]):
    co = [float(m.cost[q]) for q in l]; ub = [float(m.ub[q]) if m.ub[q] is not None else 1e99 for q in l]
    print('C%d n=%d %s ub %g..%g cost %g..%g nnz %d..%d %s..%s rows %s' % (x, len(l), 'I' if m.isint[l[0]] else 'C', min(ub), max(ub), min(co), max(co), min(len(m.col[q]) for q in l), max(len(m.col[q]) for q in l), m.cname[l[0]], m.cname[l[-1]], collections.Counter(('R%d' % ri[i]) + sg(v) for q in l for i, v in m.col[q]).most_common(12)))
print('=== SR')
for x, l in sorted(R.items(), key=lambda t: t[1][0]):
    for i in sorted({l[0], l[len(l) // 3], l[2 * len(l) // 3], l[-1]}): print(rs(i))
print('=== SC')
for x, l in sorted(C.items(), key=lambda t: t[1][0]):
    for j in sorted({l[0], l[len(l) // 3], l[2 * len(l) // 3], l[-1]}): print(cs(j))
sys.stdout.flush()
x = [float(v) for v in check_primal.read_sol(m, a.model.replace('.mps.gz', '.sol.gz'))]
h = highspy.Highs(); lp = highspy.HighsLp(); inf = highspy.kHighsInf; g = lambda v, d: d if v is None else float(v)
lp.num_col_ = n; lp.num_row_ = k; lp.col_cost_ = np.array([float(c) for c in m.cost])
lp.col_lower_ = np.array([g(v, -inf) for v in m.lb]); lp.col_upper_ = np.array([g(v, inf) for v in m.ub])
lp.row_lower_ = np.array([g(v, -inf) for v in m.lo]); lp.row_upper_ = np.array([g(v, inf) for v in m.hi])
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = np.cumsum([0] + [len(c) for c in m.col])
lp.a_matrix_.index_ = np.array([i for c in m.col for i, _ in c]); lp.a_matrix_.value_ = np.array([float(v) for c in m.col for _, v in c])
h.passModel(lp); h.setOptionValue('output_flag', False); h.run(); y = np.array(h.getSolution().col_value); print('LP', h.getInfo().objective_function_value, time.time() - t0)
print('=== COST by class: incumbent, LP, nz inc, nz lp, sum inc, sum lp')
for z, l in sorted(C.items(), key=lambda t: -abs(sum(float(m.cost[q]) * (x[q] - y[q]) for q in t[1]))):
    co = [float(m.cost[q]) for q in l]
    print('C%d n=%d inc %.2f lp %.2f diff %.2f nz %d %d sum %.3f %.3f' % (z, len(l), sum(c * x[q] for c, q in zip(co, l)), sum(c * y[q] for c, q in zip(co, l)), sum(c * (x[q] - y[q]) for c, q in zip(co, l)), sum(x[q] != 0 for q in l), sum(abs(y[q]) > 1e-9 for q in l), sum(x[q] for q in l), sum(y[q] for q in l)))
np.savez_compressed('out/lp.npz', x=y, d=np.array(h.getSolution().row_dual)); print('time', time.time() - t0)
