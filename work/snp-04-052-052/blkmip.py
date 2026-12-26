"""How low can a block go at fixed coupling prices? MIP on the block LP (plus root programme cuts), started from the best known solution. Diagnosis only."""
import bac, blkp
from bac import *
def tree(B, minutes, a, ctx):
    e, bc, br, yl, y, X, name = ctx; T0 = time.time(); b = Sub(e, B, bc, br, yl, y); b.start(); v0, _ = b.bvalue(y, {}); px = float(pay(e, bc, y, X, B) - v0); b.solve({}); lp0 = b.lpobj; plant = int(name[B][0]) if '.4' in name[B] else None; Node.blocks = Blocks(e, False); w = Node(b, a, plant); g = b.g; w.loc = []; g.run(); z, cv = w.point()
    if plant is not None:
        for _ in range(3): q = w.programme(z, tuple(w.R)); w.push(q); g.run(); z, cv = w.point()
    print('block %d %s root with cuts +%.2f best solution pays %.2f' % (B, name[B], g.getInfo().objective_function_value - lp0, px), flush=True)
    ix = np.array(sorted(b.ncol[int(j)] for j in b.ints), dtype=np.int32); g.changeColsIntegrality(len(ix), ix, np.array([highspy.HighsVarType.kInteger] * len(ix))); sol = np.array([float(X[int(j)]) for j in b.ints]); at = np.array([b.ncol[int(j)] for j in b.ints], dtype=np.int32)
    g.setOptionValue('threads', a.procs); g.setOptionValue('output_flag', True); g.setOptionValue('time_limit', g.getRunTime() + minutes * 60); g.setOptionValue('mip_rel_gap', 1e-9); g.setOptionValue('mip_heuristic_effort', 0.25); g.setOptionValue('simplex_iteration_limit', 2147483647)
    try: print('start', g.setSolution(len(at), at, sol))
    except Exception as x: print('start failed', repr(x))
    g.run(); i = g.getInfo(); print('BLOCKMIP %d %s primal +%.2f dual +%.2f known +%.2f nodes %d %.0fs' % (B, name[B], i.objective_function_value - lp0, i.mip_dual_bound - lp0, px, i.mip_node_count, time.time() - T0), flush=True); return F(0), F(1), False
if __name__ == '__main__': blkp.tree = tree; blkp.main(extra=lambda a: (a.add_argument('--rounds', type=int, default=4), a.add_argument('--dfreq', type=int, default=12)))
