"""Strict upper bounds: fix the integers of every published solution, rebuild the rest over Q."""
import argparse, glob, json, os
from common import *
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a = a.parse_args()
m = mps.read(a.model); best = None; res = []
fs = sorted(glob.glob(a.model.replace('.mps.gz', '.*.sol.gz')) + glob.glob(a.model.replace('.mps.gz', '.sol.gz')))
for p in fs:
    x = check_primal.read_sol(m, p); obj, bad = check_primal.check(m, x)
    print('==', p, 'printed point', float(obj), 'violations', len(bad), 'max', float(max([b[2] for b in bad], default=0)), flush=True)
    res.append((float(obj), p, x))
for ob, p, x in sorted(res, key=lambda r: r[0])[:2]:
    xi = {j: round(x[j]) for j in range(len(x)) if m.isint[j]}
    print('rounded ints moved', max(abs(x[j] - v) for j, v in xi.items()) * 1.0)
    y = exact_fixed(m, xi)
    if y is None: continue
    obj, bad = check_primal.check(m, y); print('EXACT', p, float(obj), str(obj)[:200], 'violations', len(bad), [(b[0], b[1], float(b[2])) for b in bad[:5]], flush=True)
    if not bad and (best is None or obj < best): best = obj; write_sol(m, y, 'out/best.sol')
print('BEST', best and float(best))
