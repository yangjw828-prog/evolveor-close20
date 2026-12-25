"""Plain HiGHS / SCIP run on the original model with the incumbent as start: locates bound and improved points."""
import sys, os, argparse, time
from snp import *
import check_primal, numpy as np
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--solver', default='highs'); a = a.parse_args()
s = S(a.model); m = s.m; X = np.array([float(v) for v in check_primal.read_sol(m, 'data/%s.sol.gz' % os.path.basename(a.model)[:-7])])
def dump(x, f): open(f, 'w').writelines('%s %r\n' % (m.cname[j], float(round(x[j]) if m.isint[j] else x[j])) for j in range(s.n) if x[j] != 0)
if a.solver == 'highs':
    import highspy
    h = highs(m, relax=False); h.setOptionValue('time_limit', a.minutes * 60); h.setOptionValue('mip_rel_gap', 1e-7)
    sol = highspy.HighsSolution(); sol.col_value = list(X); print('start', h.setSolution(sol)); h.run(); i = h.getInfo()
    print('dual', i.mip_dual_bound, 'primal', i.objective_function_value); dump(np.array(h.getSolution().col_value), 'out/float.sol')
else:
    os.system(sys.executable + ' -m pip -q install pyscipopt'); import pyscipopt
    q = pyscipopt.Model(); q.readProblem(a.model); q.setParam('limits/time', a.minutes * 60); q.setParam('limits/gap', 1e-7); q.setParam('display/freq', 50)
    sol = q.createSol(); vs = {v.name: v for v in q.getVars()}
    for j in np.flatnonzero(X): q.setSolVal(sol, vs[m.cname[j]], X[j])
    print('start accepted', q.addSol(sol)); q.optimize(); print('dual', q.getDualbound(), 'primal', q.getPrimalbound(), 'nodes', q.getNNodes())
    best = q.getBestSol(); dump(np.array([q.getSolVal(best, vs[c]) for c in m.cname]), 'out/float.sol')
