"""Replay tree.json.gz: the LP engine only proposes multipliers; cuts, coverage and every leaf value are checked by check_strong."""
import argparse, gzip, multiprocessing as mp
from strong import *
import check_strong
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--resume'); a.add_argument('--thin', type=int, default=0); a = a.parse_args(); T0 = time.time()
J = json.load(gzip.open('prev/tree.json.gz', 'rt')); e = Engine(a.model, thin=a.thin); m = e.m; assert J['model_sha256'] == m.sha256; goal = F(J['bound']); print('claimed', float(goal)); json.dump({'tree': 0}, open('out/none.json', 'w'))
S_ = check_strong.Strong(mps.read(a.model)); ck = S_; ck.costly = {j for j, v in enumerate(m.cost) if v}
for d, lo, _, tag in e.ext[:e.ncut]: pass
nm = {}
for q in range(e.ncut):
    d, lo, _, tag = e.ext[q]
    if tag in e.c.mult: ck.add_cut({'name': tag, 'mult': e.c.mult[tag][0], 'flip': e.c.mult[tag][1]}); assert ck.lo[-1] == lo and {j: v for j, v in ck.rows[-1].items() if v} == d; nm[e.M + q] = tag
    elif tag.startswith('LEM'): ck.add_cut({'name': tag, 'lemma': dict(x[1] for x in [(z[0][2], z[1]) for z in e.c.lemmas])[tag], 'lo': str(lo)}); nm[e.M + q] = tag
    else: ck.add_cut({'name': 'HULL%d' % q, 'hull': {m.cname[j]: str(v) for j, v in d.items()}, 'lo': str(lo)}); nm[e.M + q] = 'HULL%d' % q
print('cuts verified', e.ncut, '%.0fs' % (time.time() - T0), flush=True)
expr = {x[3]: (e.n + e.ncut + q, x[0]) for q, x in enumerate(e.ext[e.ncut:])}; leaves = []; stk = [(J['tree'], {}, [])]
while stk:
    q, box, loc = stk.pop()
    if 'v' in q:
        assert type(q['f']) is int; k, row = expr[q['v']] if q['v'] in expr else (m.cid[q['v']], {m.cid[q['v']]: F(1)}); assert all(m.isint[j] and v.denominator == 1 for j, v in row.items())
        l, u = box.get(k) or ((m.lb[k], m.ub[k]) if k < e.n else (None, None)); stk += [(q['l'], {**box, k: (l, F(q['f']))}, loc), (q['r'], {**box, k: (F(q['f'] + 1), u)}, loc)]      # x <= f or x >= f+1 on an integer form
    else: leaves.append((box, bool(q.get('dead')), F(q['b'])))
print('leaves', len(leaves), flush=True)
def leaf(t):
    box, dead, b = t; st, v, z, y = e.solve(box)
    if y is None: return ('FAIL ' + st, None)
    loc = []; mult = {}
    for i in np.flatnonzero(y):
        w = str(F(int(y[i]), Q))
        if i < e.M: mult[m.rname[i]] = w
        elif i in nm: mult[nm[i]] = w
        else: 
            l, u = box.get(e.n + i - e.M, (None, None))
            if (l if y[i] > 0 else u) is not None: mult['@%d' % len(loc)] = w; loc.append((e.ext[i - e.M][0], l, u))
    cb = {k: v for k, v in box.items() if k < e.n}
    try: r = ck.leaf(mult, cb, loc, st != 'inf')
    except check_strong.Bad as x: return ('FAIL ' + str(x), None)
    return ('empty' if r > 0 else 'FAIL farkas', None) if st == 'inf' else ('ok', r)
def init(): e.start()
mn = None; fail = []; n = 0
with mp.Pool(4, init) as P:
    for t, r in zip(leaves, P.imap(leaf, leaves, 4)):
        n += 1
        if r[0].startswith('FAIL'): fail.append((r[0], float(t[2])))
        elif r[1] is not None: mn = r[1] if mn is None else min(mn, r[1])
        if n % 500 == 0: print('%.0fs checked %d min %.3f fail %d' % (time.time() - T0, n, float(mn), len(fail)), flush=True)
        if time.time() - T0 > a.minutes * 60: fail.append(('time', n)); break
print('REPLAY', 'ACCEPTED' if not fail else 'INCOMPLETE', 'leaves', n, 'L =', mn, float(mn), 'fails', fail[:5]); json.dump({'accepted': not fail, 'leaves': n, 'L': str(mn)}, open('out/strong.json', 'w'))
