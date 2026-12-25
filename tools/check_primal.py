"""Zero-tolerance check of a .sol(.gz) file. Values may be decimals or fractions p/q."""
import gzip, json, sys
from fractions import Fraction as F
import mps

def read_sol(m, path):
    x = [F(0)] * len(m.cname); seen = set()
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt') as f:
        for line in f:
            t = line.split()
            if not t or t[0].startswith('#') or t[0].lower() in ('=obj=', 'objective'): continue
            if t[0] not in m.cid: raise ValueError('unknown column ' + t[0])
            if t[0] in seen: raise ValueError('duplicate column ' + t[0])
            seen.add(t[0]); x[m.cid[t[0]]] = F(t[1])
    return x

def check(m, x):
    bad = []; act = [F(0)] * len(m.rname); obj = m.offset
    for j, v in enumerate(x):
        if (m.lb[j] is not None and v < m.lb[j]) or (m.ub[j] is not None and v > m.ub[j]):
            d = m.lb[j] - v if m.lb[j] is not None and v < m.lb[j] else v - m.ub[j]
            bad.append(('bound', m.cname[j], d))
        if m.isint[j] and v.denominator != 1: bad.append(('integrality', m.cname[j], abs(v - round(v))))
        if v:
            obj += m.cost[j] * v
            for i, a in m.col[j]: act[i] += a * v
    for i, a in enumerate(act):
        if m.lo[i] is not None and a < m.lo[i]: bad.append(('row', m.rname[i], m.lo[i] - a))
        if m.hi[i] is not None and a > m.hi[i]: bad.append(('row', m.rname[i], a - m.hi[i]))
    return obj, bad

if __name__ == '__main__':
    m = mps.read(sys.argv[1]); obj, bad = check(m, read_sol(m, sys.argv[2]))
    bad.sort(key=lambda b: -b[2])
    print(json.dumps({'model_sha256': m.sha256, 'feasible_exact': not bad, 'objective_min_sense': str(obj),
        'objective_float': float(obj), 'violations': len(bad),
        'worst': [(k, n, float(d)) for k, n, d in bad[:10]], 'warnings': m.warnings}, indent=1))
    sys.exit(bool(bad))
