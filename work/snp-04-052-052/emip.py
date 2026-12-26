"""Early part of one plant block as a mixed integer programme: only production, lots and weekly totals up to week T are integer, the rest stays linear
(residue programme rows included). Floating point study of how much the early weeks can give; HiGHS and SCIP side by side on the same file."""
import subprocess, blkp
from blk import *
def early(e, x, tau): 
    o = {y: j for j, y in e.c.bin.items()}
    if x < e.n: return e.c.tau.get(x, e.c.tau.get(o.get(x, -1), -1)) + 2 <= tau
    k, t = e.ext[x - e.n][3][1:].split(','); return int(t) + (2 if e.c.s.kind[int(k)] == 'WH' else 0) <= tau
def build(b, e, T, X, lp0, path):
    """writes the model; returns the value of the best known early decisions"""
    lp = b.lp; I = [int(j) for j in b.ints if early(e, int(j), T)]; g = highspy.Highs(); g.setOptionValue('output_flag', False); g.setOptionValue('threads', 1); g.passModel(lp); g.changeObjectiveOffset(-lp0)
    names = []
    for q in range(e.ncut, len(e.ext)):
        k = e.n + q
        if q in b.xrow and early(e, k, T): g.addVar(-INF, INF); c = g.getNumCol() - 1; g.changeCoeff(b.xrow[q], c, -1.0); g.changeRowBounds(b.xrow[q], 0.0, 0.0); names.append(c); v = sum(int(X[j]) for j in e.ext[q][0]); g.changeColBounds(c, 0.0, 1e6)
    ix = np.array([b.ncol[j] for j in I] + names, dtype=np.int32); keep = {j: (b.lp.col_lower_[b.ncol[j]], b.lp.col_upper_[b.ncol[j]]) for j in I}
    for j in I: g.changeColBounds(b.ncol[j], float(X[j]), float(X[j]))
    g.run(); ub = g.getInfo().objective_function_value; sol = np.array(g.getSolution().col_value)
    for j in I: g.changeColBounds(b.ncol[j], *keep[j])
    g.changeColsIntegrality(len(ix), ix, np.array([highspy.HighsVarType.kInteger] * len(ix))); g.writeModel(path); return ub, sol, names
def solve(path, how, minutes, ub, sol, prio, tag, thr=1):
    T0 = time.time(); log = 'out/%s.log' % tag
    if how == 'highs':
        g = highspy.Highs(); g.setOptionValue('output_flag', False); g.readModel(path)
        for k, v in dict(threads=thr, mip_rel_gap=0.0, mip_abs_gap=1.0, time_limit=minutes * 60.0, log_file=log, output_flag=True, log_to_console=False, mip_feasibility_tolerance=1e-6).items(): g.setOptionValue(k, v)
        s = highspy.HighsSolution(); s.col_value = list(sol); g.setSolution(s); g.run(); i = g.getInfo(); r = (i.mip_dual_bound, i.objective_function_value, i.mip_node_count)
    else:
        import pyscipopt; M = pyscipopt.Model(); M.hideOutput(); M.readProblem(path); M.setLogfile(log); M.hideOutput(False); M.setObjlimit(ub + 0.5); M.setParam('limits/time', minutes * 60.0); M.setParam('limits/absgap', 1.0); M.setParam('display/freq', 500); M.setParam('randomization/randomseedshift', 1)
        for v in M.getVars():
            n = v.name
            if n in prio: M.chgVarBranchPriority(v, 10)
        M.optimize(); r = (M.getDualbound(), M.getPrimalbound(), M.getNNodes())
    print('EMIP %s dual %.2f primal %.2f known early %.2f nodes %d %.0fs' % (tag, *r[:2], ub, r[2], time.time() - T0), flush=True)
def tree(B, minutes, a, ctx):
    e, bc, br, yl, y, X, name = ctx; b = Sub(e, B, bc, br, yl, y); b.start(); v0, _ = b.bvalue(y, {}); px = float(pay(e, bc, y, X, B) - v0); b.solve({}); lp0 = b.lpobj; ps = []; cx = mp.get_context('spawn')
    for T in map(int, a.weeks.split(',')):
        path = 'out/b%d_%d.mps' % (B, T); ub, sol, nm = build(b, e, T, X, lp0, path); g = highspy.Highs(); g.setOptionValue('output_flag', False); g.readModel(path); L = g.getLp(); nn = set(np.array(L.col_names_)[nm].tolist()) if len(L.col_names_) else set(); print('block %d %s weeks <= %d: %d integers + %d totals, known early decisions give %.2f of %.2f' % (B, name[B], T, sum(1 for t in L.integrality_ if t == highspy.HighsVarType.kInteger) - len(nm), len(nm), ub, px), flush=True)
        for how in a.how.split(','): p = cx.Process(target=solve, args=(path, how, minutes - 2, ub, sol, nn, 'b%d_T%d_%s' % (B, T, how), a.thr)); p.start(); ps.append(p)
    [p.join(minutes * 60 + 300) for p in ps]
    for f in sorted(os.listdir('out')):
        if f.endswith('.log'): L = open('out/' + f, errors='replace').read().splitlines(); L = [l for l in L if '|' in l or '%' in l]; k = max(1, len(L) // 25); print('----', f); print('\n'.join(l[:170] for l in L[::k] + L[-2:]), flush=True)
    for f in os.listdir('out'):
        if f.endswith('.mps'): subprocess.call(['gzip', '-f', 'out/' + f])
    return F(0), F(1), False
if __name__ == '__main__':
    subprocess.call([sys.executable, '-m', 'pip', '-q', 'install', 'pyscipopt']); blkp.tree = tree; blkp.main(extra=lambda a: (a.add_argument('--weeks', default='8,12'), a.add_argument('--how', default='highs,scip'), a.add_argument('--thr', type=int, default=1)))
