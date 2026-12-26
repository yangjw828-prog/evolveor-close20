"""Exact global lower bound from a window cost split. usage: certify.py model.mps.gz lag.out outdir [threads eps tl_search tl_attempt [incumbent.sol]]
L = offset + sum(beta_K) + sum over uncovered columns of the box minimum, where the window costs add up exactly to c."""
import glob, hashlib, json, os, shutil, subprocess, sys, tempfile
from fractions import Fraction as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
mp, lag, od = sys.argv[1:4]; th, eps, tl1, tl2 = (sys.argv[4:8] + ['4', '0.01', '600', '300'][len(sys.argv[4:8]):])[:4]; h = os.path.dirname(os.path.abspath(__file__)); S = 10 ** 18
m = mps.read(mp); n = len(m.cname); row = [[] for _ in m.rname]
def I(q): q = q * S; assert q.denominator == 1; return int(q)
for j in range(n):
    assert m.lb[j].denominator == m.ub[j].denominator == 1
    for i, a in m.col[j]: row[i].append((j, I(a)))
fix = {j for j in range(n) if m.lb[j] == m.ub[j]}; assert all(not m.col[j] for j in fix) and all(m.isint[j] and m.lb[j] == 0 for j in range(n) if j not in fix)
assert all(l is not None and u is None for l, u in zip(m.lo, m.hi))
L = open(lag).read().split('\n'); K = int(L[0].split()[0]); W = []
for t in L[1:K + 1]: t = t.split(); W.append([(int(t[1 + 2 * k]), round(F(float(t[2 + 2 * k])) * 10 ** 9) * 10 ** 9) for k in range(int(t[0]))])
tot = [0] * n; last = {}
for k, w in enumerate(W):
    assert len({j for j, _ in w}) == len(w)
    for p, (j, c) in enumerate(w): tot[j] += c; last[j] = (k, p)
for j, (k, p) in last.items(): W[k][p] = (j, W[k][p][1] + I(m.cost[j]) - tot[j])
tot = [0] * n
for w in W:
    for j, c in w: tot[j] += c
assert all(tot[j] == I(m.cost[j]) for j in last)
with open(od + '/v.in', 'w') as f:
    f.write('%d %d\n%s\n' % (n, len(row), ' '.join(str(int(u)) for u in m.ub)))
    for i, r in enumerate(row): f.write('%d %d %s\n' % (len(r), I(m.lo[i]), ' '.join('%d %d' % q for q in r)))
    f.write('%d\n' % K)
    for w in W: f.write('%d %s\n' % (len(w), ' '.join('%d %d' % q for q in w)))
    if len(sys.argv) > 8: f.write('inc %s\n' % ' '.join(str(int(x)) for x in check_primal.read_sol(m, sys.argv[8])))
subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-std=c++17', '-pthread', '-o', od + '/vwin', h + '/vwin.cpp'], check=True)
subprocess.run(['g++', '-O2', '-std=c++17', '-o', od + '/tcheck', h + '/tcheck.cpp'], check=True)   # independent checker: no search code
td = tempfile.mkdtemp(prefix='trees'); subprocess.run([od + '/vwin', od + '/v.in', td + '/v.out', th, eps, tl1, tl2]); shutil.copy(td + '/v.out', od + '/v.out'); r = open(od + '/v.out').read().split('\n')[:K]
c = subprocess.run([od + '/tcheck', od + '/v.in', '-', td + '/v.out', td], capture_output=True, text=True); open(od + '/tcheck.txt', 'w').write(c.stdout + c.stderr); print(c.stdout[-3000:])
for t in sorted(glob.glob(td + '/tree_*.txt')): print(os.path.basename(t), os.path.getsize(t), hashlib.sha256(open(t, 'rb').read()).hexdigest())
ver = {}
for t in c.stdout.split('\n'):
    if t.startswith('VERIFIED '): k, bf = map(int, t.split()[1:3]); ver[k] = bf
ok = c.returncode == 0 and len(ver) == K and all(r[k].startswith('OK %d ' % ver[k]) for k in range(K)); shutil.rmtree(td, ignore_errors=True)
if not ok: sys.exit('not all windows verified by the independent checker')
b = m.offset + sum(F(ver[k], 10 ** 6) for k in range(K)) + sum(min(m.cost[j] * m.lb[j], m.cost[j] * m.ub[j]) for j in range(n) if j not in last)
print(json.dumps({'model_sha256': m.sha256, 'L': str(b), 'L_float': float(b), 'windows': r}, indent=1)); json.dump({'model_sha256': m.sha256, 'L': str(b), 'L_float': float(b), 'verified_by': 'tcheck.cpp', 'windows': r}, open(od + '/window_bound.json', 'w'))
