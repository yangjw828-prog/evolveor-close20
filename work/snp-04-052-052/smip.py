"""HiGHS or SCIP on the strengthened formulation with the incumbent as start."""
import argparse
from core import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--solver', default='highs'); a.add_argument('--resume'); a = a.parse_args()
c = Core(a.model); m = c.m; XF = c.sol(); X = np.array([float(v) for v in XF]); c.root(); h = c.mip()
if a.solver == 'highs':
    h.setOptionValue('time_limit', a.minutes * 60); h.setOptionValue('mip_rel_gap', 1e-7)
    sol = highspy.HighsSolution(); sol.col_value = list(X); h.setSolution(sol); h.run(); i = h.getInfo()
    print('dual', i.mip_dual_bound, 'primal', i.objective_function_value); x = np.array(h.getSolution().col_value)
else:
    h.writeModel('/tmp/strong.mps'); os.system(sys.executable + ' -m pip -q install pyscipopt'); import pyscipopt
    q = pyscipopt.Model(); q.readProblem('/tmp/strong.mps'); q.setParam('limits/time', a.minutes * 60); q.setParam('limits/gap', 1e-7); q.setParam('display/freq', 100)
    vs = q.getVars(); print(vs[0].name, len(vs)); vs = {v.name: v for v in vs}; sol = q.createSol()
    nm = (lambda j: 'c%d' % j) if 'c0' in vs else (lambda j: m.cname[j])
    for j in np.flatnonzero(X): q.setSolVal(sol, vs[nm(j)], X[j])
    print('start accepted', q.addSol(sol), flush=True); q.optimize(); print('dual', q.getDualbound(), 'primal', q.getPrimalbound(), 'nodes', q.getNNodes())
    best = q.getBestSol(); x = np.array([q.getSolVal(best, vs[nm(j)]) for j in range(c.s.n)])
r = c.exact(x)
if r: import exactfix; exactfix.write(c, r[1], 'out/best.sol')
