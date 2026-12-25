"""Local branching around the witness: is there a support of size <= target with at most r witness arcs removed?
Covers generated here are globally valid and are returned with the pool."""
import argparse, json, gzip, time, math, os, random, multiprocessing as mp
from core import *
from bc import wnet, int_covers, W
import witness

def reduce_local(sets, inc):
    S = [frozenset(q) for q in sets]
    while True:
        keep = []; occ = collections.defaultdict(list)
        for s in sorted(set(S), key=len):
            if any(keep[r] <= s for e in s for r in occ.get(e, ())): continue
            for e in s: occ[e].append(len(keep))
            keep.append(s)
        S = keep; cols = {e: set(r) for e, r in occ.items()}; dead = set()
        for e in sorted((e for e in cols if e not in inc), key=lambda e: (len(cols[e]), e)):      # witness arcs are never dropped: they are counted
            for f in S[next(iter(cols[e]))]:
                if f != e and f not in dead and cols[e] <= cols[f] and (len(cols[e]) < len(cols[f]) or f in inc or e > f): dead.add(e); break
        if not dead: return S
        S = [s - dead for s in S]

def job(a):
    model, sol, sets, inc, r, T, seed, lim = a; net, TL = wnet(model, sol); rnd = random.Random(seed); t0 = time.time(); I = set(inc); S = reduce_local(sets, I); cols = sorted({e for s in S for e in s}); rnd.shuffle(cols); ix = {e: i for i, e in enumerate(cols)}; n = len(cols)
    h = highspy.Highs(); 
    for k, v in dict(output_flag=False, threads=1, random_seed=seed % 9999, time_limit=float(lim)).items(): h.setOptionValue(k, v)
    h.addVars(n, np.zeros(n), np.ones(n))
    for i in range(n): h.changeColCost(i, 1.0); h.changeColIntegrality(i, highspy.HighsVarType.kInteger)
    rnd.shuffle(S)
    for s in S: h.addRow(1.0, inf, len(s), np.array([ix[e] for e in s], np.int32), np.ones(len(s)))
    q = [ix[e] for e in cols if e in I]; out0 = len(I) - len(q); h.addRow(float(len(q) - r), inf, len(q), np.array(q, np.int32), np.ones(len(q)))   # arcs of the witness in no cover cannot help
    h.addRow(-inf, float(T), n, np.arange(n, dtype=np.int32), np.ones(n)); h.run(); st = str(h.getModelStatus()).split('.')[-1]; info = h.getInfo(); x = np.array(h.getSolution().col_value); tm = time.time() - t0; bd = info.mip_dual_bound; ob = info.objective_function_value
    if st == 'kInfeasible': return r, st, None, None, [], None, tm, tm, (len(S), n, out0)
    if info.primal_solution_status != 2: return r, st, None, bd, [], None, tm, tm, (len(S), n, out0)
    sup = [cols[i] for i in range(n) if x[i] > 0.5]; ok, cv = int_covers(TL, net, sup, rnd, 5); return r, st, ob, bd, [sorted(int(e) for e in c) for c in cv], [int(e) for e in sup] if ok else None, tm, time.time() - t0, (len(S), n, out0)

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--pool'); a.add_argument('--target', type=int, default=119); a.add_argument('--r', type=int, default=6); a.add_argument('--step', type=int, default=3); a.add_argument('--procs', type=int, default=4); a.add_argument('--lim', type=float, default=600); a.add_argument('--resume'); a = a.parse_args()
    t0 = time.time(); os.makedirs('out', exist_ok=True); sol = a.model.replace('.mps.gz', '.sol.gz'); lib('neg'); lib('sep'); d = json.load(gzip.open(a.pool, 'rt'))
    if isinstance(d, dict): d = [[e for e, v in c] for c, p in zip(d['co'], d['par']) if p is None]
    pool = {frozenset(q) for q in d}; net = Net(a.model); inc = net.incumbent(sol); TL = Toll(net); T = a.target; log = lambda *z: print('%6.0fs' % (time.time() - t0), *z, flush=True)
    P = mp.Pool(a.procs); r0 = a.r; seed = 0; jobs = []; bestr = 0; last = time.time()
    while time.time() - t0 < a.minutes * 60:
        while len(jobs) < a.procs:
            seed += 1; have = [j[1] for j in jobs]; r = min([r0 + a.step * i for i in range(a.procs)], key=lambda v: (have.count(v), v)); jobs.append((P.apply_async(job, ((a.model, sol, [sorted(q) for q in pool], inc, r, T, seed, a.lim),)), r))
        for J in jobs[:]:
            if not J[0].ready(): continue
            jobs.remove(J); r, st, ob, bd, cv, sup, tm, t, sz = J[0].get(); n0 = len(pool); pool |= {frozenset(q) for q in cv}; log('r=%d %s obj %s bound %s size %s tm %.1f t %.1f new %d pool %d' % (r, st, ob, bd, sz, tm, t, len(pool) - n0, len(pool)))
            if sup:
                log('*** feasible support of size', len(sup), sup); inc = sup; T = len(sup) - 1; witness.exact_witness(net, TL, sup, 'out/best.sol'); r0 = a.r
            elif st == 'kInfeasible': bestr = max(bestr, r); r0 = max(r0, r + a.step); log('no support of size <= %d within removal radius %d (float)' % (T, r))
        if time.time() - last > 60: json.dump([sorted(int(e) for e in q) for q in pool], gzip.open('out/pool.json.gz', 'wt')); last = time.time()
        time.sleep(0.05)
    json.dump([sorted(int(e) for e in q) for q in pool], gzip.open('out/pool.json.gz', 'wt')); P.terminate()
main() if __name__ == '__main__' else None
