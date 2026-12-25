"""Final verdict from the original MPS + solution + certificate, recomputing everything."""
import json, sys
import mps, check_primal, check_bound
m = mps.read(sys.argv[1]); exp = sys.argv[4] if len(sys.argv) > 4 else None
if exp and exp != m.sha256: sys.exit('model hash mismatch')
U, bad = check_primal.check(m, check_primal.read_sol(m, sys.argv[2]))
raw, L, h = check_bound.Checker(m).run(json.load(open(sys.argv[3])))
if raw is None: v = 'CONTRADICTION: certificate says infeasible' if not bad else 'INFEASIBLE_PROVED'
elif bad: v = 'OPEN: witness not exactly feasible'
elif L > U: v = 'CONTRADICTION: L > U'
elif L == U: v = 'CLOSED_EQUAL'
elif 10**6 * (U - L) < abs(U): v = 'CLOSED_WITHIN_1E-6'
else: v = 'OPEN'
print(json.dumps({'verdict': v, 'U': str(U), 'L': str(L), 'rel_gap': float((U - L) / abs(U)) if raw is not None and U else None}, indent=1))
sys.exit(not v.startswith(('CLOSED', 'INFEASIBLE_PROVED')))
