"""Implicit hitting set. Master: min |S| hitting every cover found so far. Separator: tolls supported on S?
Every cover P means: no feasible toll vector is supported outside P, hence sum_{P} x >= 1."""
import argparse, json, time, multiprocessing as mp, random, collections, os
from core import *
from red import reduce
W = {}
def start(model, sol):
    if W: return
    net = Net(model); W['inc'] = net.incumbent(sol); W['net'] = net; W['toll'] = Toll(net)
    W['toll'].feas(np.full(net.m, inf))

def lp_master(pool):
    f, S = reduce(pool, False); cols = sorted({e for s in S for e in s}); ix = {e: i for i, e in enumerate(cols)}
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1)
    if cols: h.addVars(len(cols), np.zeros(len(cols)), np.ones(len(cols)))
    for i in range(len(cols)): h.changeColCost(i, 1.0)
    for s in S: h.addRow(1.0, inf, len(s), np.array([ix[e] for e in s], np.int32), np.ones(len(s)))
    return f, S, cols, h

def task(a):
    model, sol, pool, seed, mode, lim, U = a; start(model, sol); net, TL = W['net'], W['toll']; rnd = random.Random(seed); nr = np.random.default_rng(seed); t0 = time.time()
    f, S, cols, h = lp_master(pool); m = net.m; out = {}; info = {'mode': mode, 'core': (len(S), len(cols)), 'forced': len(f)}
    if mode == 'mip':
        # permuted copy so that different seeds return different optimal solutions
        rnd.shuffle(cols); ix = {e: i for i, e in enumerate(cols)}; S = list(S); rnd.shuffle(S)
        h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.setOptionValue('random_seed', seed % 10000); h.setOptionValue('time_limit', float(lim))
        h.addVars(len(cols), np.zeros(len(cols)), np.ones(len(cols)))
        for i in range(len(cols)): h.changeColCost(i, 1.0); h.changeColIntegrality(i, highspy.HighsVarType.kInteger)
        for s in S: h.addRow(1.0, inf, len(s), np.array([ix[e] for e in s], np.int32), np.ones(len(s)))
    h.run(); sv = h.getSolution().col_value; x = np.zeros(m); x[list(f)] = 1
    if len(sv): x[cols] = np.maximum(np.array(sv), 0)
    I = h.getInfo(); info['obj'] = len(f) + I.objective_function_value; info['bound'] = len(f) + I.mip_dual_bound if mode == 'mip' else info['obj']; info['tmaster'] = time.time() - t0; info['status'] = str(h.getModelStatus()).split('.')[-1]
    del h; best = None; t1 = time.time()
    if mode == 'lp':
        for F_, c in net.cycles(x + 1e-9, 0.98, 2, 5000).items(): out[F_] = 's'
        T = t1 + max(8, 1.5 * (time.time() - t1)); fail = 0
        while time.time() < T and fail < 60:
            tau = rnd.choice([1.0, 0.9, 0.7, 0.5, 0.34, 0.2, 0.1, 0.05]); z = x + nr.random(m) * rnd.choice([0, 0.01, 0.05, 0.2]); fail += 1
            ok, y = TL.feas(np.where(z >= tau, inf, 0.0))
            if ok: continue
            P0 = TL.cut(y); Q = TL.minimal(P0, sorted(P0, key=lambda a: -z[a]))
            if x[list(Q)].sum() < 0.99 and Q not in out: out[Q] = 'm'; fail = 0
    else:
        x = np.round(x); fr = collections.Counter(e for s in S for e in s); first = True
        while time.time() < t1 + max(6, 0.3 * (t1 - t0)):
            cur = x.copy()
            while True:
                ok, y = TL.feas(np.where(cur > 0, inf, 0.0))
                if ok: break
                P0 = TL.cut(y); r = nr.random(m); Q = TL.minimal(P0, sorted(P0, key=lambda a: r[a] - 0.3 * (a in cols))); out[Q] = 'i'
                c = [a for a in Q if a in fr] or list(Q); cur[rnd.choices(c, [1 + fr[a] for a in c])[0]] = 1
            if first and cur.sum() == x.sum(): info['OPT'] = [int(a) for a in np.flatnonzero(x)]
            first = False
            for e in sorted(np.flatnonzero(cur), key=lambda a: rnd.random()):          # primal: drop redundant arcs
                cur[e] = 0; ok, y = TL.feas(np.where(cur > 0, inf, 0.0))
                if not ok:
                    cur[e] = 1
            v = int(cur.sum())
            if best is None or v < best[0]: best = (v, [int(a) for a in np.flatnonzero(cur)])
            if 'OPT' in info: break
    info['best'] = best; info['t'] = time.time() - t0; info['cycles'] = len(TL.rows)
    return [sorted(int(a) for a in q) for q in out], info

def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--lp', type=int, default=40); a.add_argument('--procs', type=int, default=4); a.add_argument('--miplim', type=float, default=1200); a.add_argument('--pool'); a = a.parse_args()
    sol = a.model.replace('.mps.gz', '.sol.gz'); t0 = time.time(); os.makedirs('out', exist_ok=True)
    pool = {}; 
    if a.pool:
        import gzip
        for q in json.load(gzip.open(a.pool, 'rt')): pool[frozenset(q)] = 0
    lib('neg'); lib('sep'); best = (120, None); LB = 0; seed = 0
    def save(): 
        import gzip
        json.dump([sorted(q) for q in pool], gzip.open('out/pool.json.gz', 'wt')); json.dump({'LB_float': LB, 'best': best}, open('out/ihs.json', 'w'))
    with mp.Pool(a.procs) as W_:
        jobs = []; nlp = 0; last = time.time(); done = False
        while time.time() - t0 < a.minutes * 60 and not done:
            while len(jobs) < a.procs:
                seed += 1; mode = 'lp' if nlp < a.lp and not a.pool else 'mip'; nlp += 1
                jobs.append((W_.apply_async(task, ((a.model, sol, [sorted(q) for q in pool] or [[0]], seed, mode, a.miplim, best[0]),)), len(pool)))
            for J in jobs[:]:
                if J[0].ready():
                    jobs.remove(J); cs, I = J[0].get(); new = 0
                    for q in cs:
                        if frozenset(q) not in pool: pool[frozenset(q)] = seed; new += 1
                    if I['mode'] == 'mip' and J[1]: LB = max(LB, I['bound'])
                    if I['best'] and I['best'][0] < best[0]: best = I['best']; print('*** better support found', best, flush=True)
                    if 'OPT' in I: print('*** master solution is feasible, status', I['status'], len(I['OPT']), I['OPT'], flush=True); done = I['status'] == 'kOptimal'
                    print('%.0fs %s core %s forced %d obj %.3f bound %.3f %s tm %.1f t %.1f new %d pool %d best %s LB %.2f cyc %d' % (time.time() - t0, I['mode'], I['core'], I['forced'], I['obj'], I['bound'], I['status'], I['tmaster'], I['t'], new, len(pool), I['best'] and I['best'][0], LB, I['cycles']), flush=True)
                    if I['mode'] == 'mip' and I['bound'] > best[0] - 1 + 1e-6: print('master bound reaches', best[0], flush=True); done = True
            if time.time() - last > 60: save(); last = time.time()
            time.sleep(0.05)
        save(); W_.terminate()
main() if __name__ == '__main__' else None
