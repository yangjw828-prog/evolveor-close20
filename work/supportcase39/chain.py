"""Exact lower bound from a chain of window cost splits with domain tightening.
usage: chain.py model.mps.gz out.json --minutes M --splits a.lag,b.lag,... [--delta 1 --tl1 600 --tl2 300 --eps 0.01]

Round r works on proven domains D_r (D_1 = the column bounds) with split r (window costs c^K adding up exactly to c):
  beta_K  : window bounds on D_r, found by vwin and accepted only if tcheck (independent) verifies the search tree;
  L_r     = offset + sum_K beta_K + sum over uncovered columns of min_{D_r} c_j x_j  (a lower bound on D_r);
  G       = T - L_r with T = U - delta.
Any feasible x with c.x < T lies in D_r (induction) and has  sum_K (c^K x^K - beta_K) + sum_unc (c_j x_j - min) < G, all terms >= 0.
For a window K, multipliers y >= 0 on its relaxed rows (outside columns at their most favourable value in D_r) give exactly
  c^K x^K >= z_K + |d_j| dev   whenever x_j lies dev or more away from the bound that d_j = (c^K - yA)_j points to,
so values with  sum_K max(0, z_K + |d_j^K| dev - beta_K) >= G  are removed; uncovered columns lose values with |c_j| dev >= G;
then exact activity propagation on all rows. D_{r+1} is the result. Final bound: min(T, L_R); closed if L_R >= T.
All arithmetic on bounds is exact (integers); HiGHS only proposes multipliers."""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
from fractions import Fraction as F
import numpy as np, highspy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--splits'); a.add_argument('--delta', default='1')
a.add_argument('--tl1', default='600'); a.add_argument('--tl2', default='300'); a.add_argument('--eps', default='0.01'); a.add_argument('--resume', default=''); a = a.parse_args()
h = os.path.dirname(os.path.abspath(__file__)); od = os.path.dirname(a.out); S = 10 ** 18; Y = 10 ** 9
m = mps.read(a.model); n = len(m.cname); R = len(m.rname)
def I(q): q = q * S; assert q.denominator == 1; return int(q)
row = [[] for _ in range(R)]
for j in range(n):
    assert m.lb[j].denominator == m.ub[j].denominator == 1
    for i, v in m.col[j]: row[i].append((j, I(v)))
cr = [[] for _ in range(n)]
for i, r in enumerate(row):
    for j, _ in r: cr[j].append(i)
assert all(l is not None and u is None for l, u in zip(m.lo, m.hi)) and all(m.isint[j] or m.lb[j] == m.ub[j] for j in range(n))
rb = [I(v) for v in m.lo]; cint = [I(v) for v in m.cost]
x0 = check_primal.read_sol(m, 'data/supportcase39.sol.gz'); U = m.offset + sum(m.cost[j] * x0[j] for j in range(n)); T = U - F(a.delta)
lo = [int(v) for v in m.lb]; up = [int(v) for v in m.ub]
F2 = ['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-std=c++17', '-pthread']
subprocess.run(F2 + ['-o', od + '/vwin', h + '/vwin.cpp'], check=True); subprocess.run(['g++', '-O2', '-std=c++17', '-o', od + '/tcheck', h + '/tcheck.cpp'], check=True)
def split(path):
    t = open(os.path.join(h, path)).read().split('\n'); K = int(t[0].split()[0]); W = []
    for s in t[1:K + 1]: s = s.split(); W.append([(int(s[1 + 2 * k]), round(F(float(s[2 + 2 * k])) * Y) * Y) for k in range(int(s[0]))])
    tot = [0] * n; last = {}
    for k, w in enumerate(W):
        assert len({j for j, _ in w}) == len(w)
        for p, (j, c) in enumerate(w): tot[j] += c; last[j] = (k, p)
    for j, (k, p) in last.items(): W[k][p] = (j, W[k][p][1] + cint[j] - tot[j])
    tot = [0] * n
    for w in W:
        for j, c in w: tot[j] += c
    assert all(tot[j] == cint[j] for j in last)
    return W, set(last)
def relaxed(cols, i):   # sum_{j in K} a_ij x_j >= b_i - sum_{j not in K} max(a l, a u)
    b = rb[i]; t = []
    for j, v in row[i]:
        if j in cols: t.append((j, v))
        else: b -= max(v * lo[j], v * up[j])
    return b, t
def propagate():
    for _ in range(1000):
        chg = False
        for i in range(R):
            mx = sum(max(v * lo[j], v * up[j]) for j, v in row[i])
            if mx < rb[i]: return False
            for j, v in row[i]:
                old = max(v * lo[j], v * up[j]); r = rb[i] - (mx - old)            # v x_j >= r
                if v > 0:
                    t = -((-r) // v)
                    if t > lo[j]: lo[j] = t; chg = True
                else:
                    t = r // v
                    if t < up[j]: up[j] = t; chg = True
                if lo[j] > up[j]: return False
                mx += max(v * lo[j], v * up[j]) - old
        if not chg: return True
    return True
log = {'model_sha256': m.sha256, 'U': str(U), 'T': str(T), 'rounds': []}; res = None
for rn, sp in enumerate(a.splits.split(',')):
    W, cov = split(sp); K = len(W); td = tempfile.mkdtemp(prefix='chain')
    with open(td + '/v.in', 'w') as f:
        f.write('%d %d\n%s\n' % (n, R, ' '.join(str(v) for v in up)))
        for i, r in enumerate(row): f.write('%d %d %s\n' % (len(r), rb[i], ' '.join('%d %d' % q for q in r)))
        f.write('%d\n' % K)
        for w in W: f.write('%d %s\n' % (len(w), ' '.join('%d %d' % q for q in w)))
        f.write('inc %s\n' % ' '.join(str(int(v)) for v in x0))
    with open(td + '/dom', 'w') as f: f.write(''.join('%d %d\n' % (lo[j], up[j]) for j in range(n)))
    shutil.copy(td + '/dom', '%s/round%d.dom' % (od, rn + 1))
    subprocess.run([od + '/vwin', td + '/v.in', td + '/v.out', '4', a.eps, a.tl1, a.tl2, td + '/dom'])
    c = subprocess.run([od + '/tcheck', td + '/v.in', td + '/dom', td + '/v.out', td], capture_output=True, text=True); print(c.stdout[-2500:], flush=True)
    shutil.copy(td + '/v.out', '%s/round%d.vout' % (od, rn + 1)); ver = {}
    for t in c.stdout.split('\n'):
        if t.startswith('VERIFIED '): k, bf = map(int, t.split()[1:3]); ver[k] = bf
    shutil.rmtree(td, ignore_errors=True)
    if len(ver) < K: log['rounds'].append({'split': sp, 'error': 'unverified windows %s' % sorted(set(range(K)) - set(ver))}); break
    Lr = m.offset + sum(F(ver[k], 10 ** 6) for k in range(K)) + sum(min(m.cost[j] * lo[j], m.cost[j] * up[j]) for j in range(n) if j not in cov); G = T - Lr
    res = min(T, Lr); rec = {'split': sp, 'L_round': str(Lr), 'L_round_float': float(Lr), 'G_float': float(G), 'domain_size': sum(up[j] - lo[j] for j in range(n)), 'windows': K}
    log['rounds'].append(rec); print(json.dumps(rec), flush=True)
    if G <= 0: log['closed'] = True; break
    if rn == len(a.splits.split(',')) - 1: break
    # tightening: per column and side, the windows' reduced-cost increases add up
    G27 = G * S * Y; agg = {}
    for k, w in enumerate(W):
        cols = {j for j, _ in w}; cl = sorted(cols); ix = {j: q for q, j in enumerate(cl)}; ck = dict(w); rows = sorted({i for j in cl for i in cr[j]}); rel = [relaxed(cols, i) for i in rows]
        hs = highspy.Highs(); hs.setOptionValue('output_flag', False); lp = highspy.HighsLp(); lp.num_col_ = len(cl); lp.num_row_ = len(rows)
        lp.col_cost_ = np.array([ck[j] / S for j in cl]); lp.col_lower_ = np.array([float(lo[j]) for j in cl]); lp.col_upper_ = np.array([float(up[j]) for j in cl])
        lp.row_lower_ = np.array([b / S for b, _ in rel]); lp.row_upper_ = np.full(len(rows), highspy.kHighsInf); st = [0]; ix2 = []; vv = []
        for b, t in rel: ix2 += [ix[j] for j, _ in t]; vv += [v / S for _, v in t]; st.append(len(ix2))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_ = np.array(st); lp.a_matrix_.index_ = np.array(ix2, dtype=np.int32); lp.a_matrix_.value_ = np.array(vv)
        hs.passModel(lp); hs.run(); yd = hs.getSolution().row_dual
        d = {j: ck[j] * Y for j in cl}; z = 0
        for q, (b, t) in enumerate(rel):
            mq = int(round(yd[q] * Y))
            if mq <= 0: continue
            z += mq * b
            for j, v in t: d[j] -= mq * v
        z += sum(d[j] * (lo[j] if d[j] > 0 else up[j]) for j in cl); gk = ver[k] * 10 ** 21 - z     # beta_K - z_K at scale 1e27
        for j in cl:
            if d[j] != 0 and lo[j] < up[j]: agg.setdefault((j, d[j] < 0), []).append((abs(d[j]), gk))
    nlo, nup = lo[:], up[:]
    for (j, side), L in agg.items():
        f = lambda dev: sum(max(0, dd * dev - g) for dd, g in L); rg = up[j] - lo[j]
        if f(rg) < G27: continue
        a0, b0 = 0, rg                                                       # f(a0) < G27 <= f(b0)
        while b0 - a0 > 1:
            mid = (a0 + b0) // 2
            if f(mid) < G27: a0 = mid
            else: b0 = mid
        if side: nlo[j] = max(nlo[j], up[j] - a0)
        else: nup[j] = min(nup[j], lo[j] + a0)
    for j in range(n):
        if j in cov or m.cost[j] == 0 or lo[j] == up[j]: continue
        dev = -((-G) // abs(m.cost[j])) - 1                                    # largest dev with |c_j| dev < G
        if m.cost[j] < 0: nlo[j] = max(nlo[j], up[j] - dev)
        else: nup[j] = min(nup[j], lo[j] + dev)
    lo, up = nlo, nup
    if any(lo[j] > up[j] for j in range(n)) or not propagate(): log['closed'] = True; res = T; log['rounds'].append({'after': sp, 'empty_domain': True}); break
    print('round %d: domain size %d' % (rn + 1, sum(up[j] - lo[j] for j in range(n))), flush=True)
if res is not None: log['L'] = str(res); log['L_float'] = float(res); log['gap_float'] = float(U - res)
json.dump(log, open(od + '/chain.json', 'w'), indent=1); print(json.dumps(log, indent=1))
