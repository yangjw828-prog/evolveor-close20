"""Exact lower bound from a cells log.  usage: cert_cells.py model.mps.gz out.json --minutes M --dir D (blocks.txt, log.*.gz) [--T 1 --procs 4 --tl 600]
The block costs add up exactly to c (checked in rationals); rcheck replays the log in integers and lists the block bounds it uses; every such
bound is proved by vedge and its tree is checked by tedge (separate code).  Result: L = offset + const + min(T', bound)."""
import argparse, glob, gzip, json, os, subprocess, sys
from fractions import Fraction as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float, default=0); a.add_argument('--dir'); a.add_argument('--T', default='1'); a.add_argument('--procs', type=int, default=4); a.add_argument('--tl', default='600'); a.add_argument('--resume', default=''); a = a.parse_args()
h = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cells'); od = os.path.dirname(os.path.abspath(a.out)); S = 10 ** 18; U6 = 10 ** 12
m = mps.read(a.model); n = len(m.cname); row = [[] for _ in m.rname]
def I(q): q = q * S; assert q.denominator == 1; return int(q)
for j in range(n):
    assert m.lb[j].denominator == m.ub[j].denominator == 1 and m.lb[j] <= m.ub[j]
    for i, v in m.col[j]: row[i].append((j, I(v)))
free = [j for j in range(n) if m.lb[j] < m.ub[j]]; fix = [j for j in range(n) if m.lb[j] == m.ub[j]]
assert all(m.isint[j] and m.lb[j] == 0 for j in free) and all(not m.col[j] for j in fix) and all(l is not None and u is None for l, u in zip(m.lo, m.hi))
t = open(a.dir + '/blocks.txt').read().split('\n'); K = int(t[0]); par = []; W = []
for s in t[1:K + 1]: s = s.split(); par.append(int(s[0])); W.append({int(s[2 + 3 * k]): round(F(float(s[3 + 3 * k])) * 10 ** 6) * U6 for k in range(int(s[1]))})
tot = [0] * n; first = {}
for k, w in enumerate(W):
    for j, c in w.items(): tot[j] += c; first.setdefault(j, k)
for j, k in first.items(): W[k][j] += I(m.cost[j]) - tot[j]
for j in first: assert sum(w.get(j, 0) for w in W) == I(m.cost[j]) and m.lb[j] < m.ub[j]
const = m.offset + sum(min(m.cost[j] * m.lb[j], m.cost[j] * m.ub[j]) for j in range(n) if j not in first)
x0 = check_primal.read_sol(m, 'data/supportcase39.sol.gz'); U = m.offset + sum(m.cost[j] * x0[j] for j in range(n)); T6 = (U - F(a.T) - const) * 10 ** 6; T6 = -((-T6.numerator) // T6.denominator)
td = '/tmp/cert'; os.makedirs(td, exist_ok=True)
with open(td + '/model.in', 'w') as f:
    f.write('%d %d\n%s\n' % (n, len(row), ' '.join(str(int(u)) for u in m.ub)))
    for i, r in enumerate(row): f.write('%d %d %s\n' % (len(r), I(m.lo[i]), ' '.join('%d %d' % q for q in r)))
    f.write('%d\n' % K)
    for w in W: f.write('%d %s\n' % (len(w), ' '.join('%d %d' % q for q in sorted(w.items()))))
with open(td + '/struct', 'w') as f: f.write('%d %d\n%s\n' % (K, n, ' '.join(str(int(u)) for u in m.ub)) + ''.join('%d %d %s\n' % (par[k], len(W[k]), ' '.join(map(str, sorted(W[k])))) for k in range(K)))
assert all(m.lb[j] == 0 for j in range(n)) or all(not any(j in w for w in W) for j in fix)
subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-std=c++17', '-o', td + '/vedge', h + '/vedge.cpp'], check=True)
for p in ('tedge', 'rcheck'): subprocess.run(['g++', '-O2', '-std=c++17', '-o', td + '/' + p, h + '/' + p + '.cpp'], check=True)
log = b''
for g in sorted(glob.glob(a.dir + '/log.*.gz')):
    p = subprocess.run(['gzip', '-dc', g], capture_output=True); log += p.stdout[:p.stdout.rfind(b'\n') + 1]
badf = td + '/bad'; open(badf, 'w').close(); done = set(); badset = set()
for rnd in range(6):
    r = subprocess.run([td + '/rcheck', td + '/struct', str(T6), td + '/claims', badf], input=log, capture_output=True).stdout.decode(); print(r, flush=True); assert 'REJECT' not in r
    L6 = int(r.split('\nL ')[1]); need = [l for l in open(td + '/claims') if int(l.split()[0]) not in done]
    # renumber for an even spread over the processes
    ids = [int(l.split()[0]) for l in need]
    with open(td + '/c2', 'w') as f: f.writelines('%d %s' % (q, l.split(' ', 1)[1]) for q, l in enumerate(need))
    P = [subprocess.Popen('ulimit -s unlimited; %s/vedge %s/model.in %s/c2 %d %d %s | %s/tedge %s/model.in %s/c2 %d %d' % (td, td, td, q, a.procs, a.tl, td, td, td, q, a.procs), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for q in range(a.procs)]
    new = set()
    for p in P:
        o, e = p.communicate(); print(e[-300:], flush=True)
        for l in o.split('\n'):
            if l.startswith('V '): done.add(ids[int(l[2:])])
            elif l.startswith('R '): new.add(ids[int(l[2:])])
    miss = {i for i in ids if i not in done}; print('round %d: claims %d, verified %d, not verified %d' % (rnd, len(ids), len(ids) - len(miss), len(miss)), flush=True)
    if not miss: break
    badset |= miss; open(badf, 'w').write('\n'.join(map(str, sorted(badset))))
else: sys.exit('claims left unverified')
L = const + F(L6, 10 ** 6); res = {'model_sha256': m.sha256, 'U': str(U), 'L': str(L), 'L_float': float(L), 'gap_float': float(U - L), 'closed': bool((U - L) / abs(U) < F(1, 10 ** 6)), 'claims_verified': len(done), 'verified_by': 'rcheck + tedge'}
json.dump(res, open(od + '/cells_bound.json', 'w'), indent=1); json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=1))
