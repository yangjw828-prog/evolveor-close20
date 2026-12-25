"""Exact MPS reader. All numbers are Fractions; nothing is rounded.

Model is always minimisation (a MAX model is negated, flag `negated`).
Rows are ranges lo <= a.x <= hi with None for infinity.
"""
import gzip, hashlib, sys
from fractions import Fraction as F
sys.set_int_max_str_digits(1000000)

class Model:
    def __init__(s):
        s.name = ''; s.negated = False; s.offset = F(0)
        s.rid = {}; s.rname = []; s.lo = []; s.hi = []
        s.cid = {}; s.cname = []; s.lb = []; s.ub = []; s.isint = []
        s.cost = []; s.col = []            # col[j] = list of (row, coef)
        s.warnings = []; s.sha256 = None

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

INF = {'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity', '1e30', '1e+30', '-1e30', '-1e+30'}

def num(t):
    if t.lower() in INF: return None
    v = F(t)
    return None if abs(v) >= F(10) ** 30 else v

def read(path):
    m = Model(); m.sha256 = sha256(path)
    op = gzip.open if str(path).endswith('.gz') else open
    sec = None; obj = None; free = set(); types = []; integer = False
    cache = {}; touched = set(); intmark = []
    def val(t):
        v = cache.get(t)
        if v is None:
            v = F(t); cache[t] = v
        return v
    with op(path, 'rt') as f:
        for line in f:
            if line[0] == '*' or not line.strip(): continue
            t = line.split()
            if line[0] not in ' \t':
                sec = t[0].upper()
                if sec == 'NAME': m.name = t[1] if len(t) > 1 else ''
                elif sec == 'OBJSENSE' and len(t) > 1: m.negated = t[1].upper().startswith('MAX')
                elif sec == 'ENDATA': break
                elif sec not in ('ROWS', 'COLUMNS', 'RHS', 'RANGES', 'BOUNDS', 'OBJSENSE'):
                    raise ValueError('unsupported MPS section ' + sec)
                continue
            if sec == 'OBJSENSE': m.negated = t[0].upper().startswith('MAX')
            elif sec == 'ROWS':
                k, r = t[0].upper(), t[1]
                if k == 'N':
                    if obj is None: obj = r
                    else: free.add(r)
                    continue
                if r in m.rid: raise ValueError('duplicate row ' + r)
                m.rid[r] = len(m.rname); m.rname.append(r); types.append(k)
                m.lo.append(F(0) if k in 'GE' else None); m.hi.append(F(0) if k in 'LE' else None)
            elif sec == 'COLUMNS':
                if len(t) >= 3 and t[1] == "'MARKER'":
                    integer = t[2] == "'INTORG'"; continue
                j = m.cid.get(t[0])
                if j is None:
                    j = m.cid[t[0]] = len(m.cname); m.cname.append(t[0]); m.lb.append(F(0)); m.ub.append(None)
                    m.isint.append(integer); m.cost.append(F(0)); m.col.append([])
                elif j != len(m.cname) - 1: raise ValueError('non-contiguous column ' + t[0])
                for r, v in zip(t[1::2], t[2::2]):
                    if r == obj: m.cost[j] += val(v)
                    elif r in free: pass
                    else: m.col[j].append((m.rid[r], val(v)))
            elif sec == 'RHS':
                if len(t) % 2: t = t[1:]
                for r, v in zip(t[::2], t[1::2]):
                    if r == obj: m.offset = -val(v); continue
                    if r in free: continue
                    i = m.rid[r]
                    if m.lo[i] is not None: m.lo[i] = val(v)
                    if m.hi[i] is not None: m.hi[i] = val(v)
            elif sec == 'RANGES':
                if len(t) % 2: t = t[1:]
                for r, v in zip(t[::2], t[1::2]):
                    i = m.rid[r]; v = val(v); k = types[i]
                    if k == 'G': m.hi[i] = m.lo[i] + abs(v)
                    elif k == 'L': m.lo[i] = m.hi[i] - abs(v)
                    elif v >= 0: m.hi[i] = m.lo[i] + v
                    else: m.lo[i] = m.hi[i] + v
            elif sec == 'BOUNDS':
                k = t[0].upper(); need = 2 if k in ('FR', 'MI', 'PL', 'BV') else 3
                name = t[-1] if need == 2 and t[-1] in m.cid else t[-2]
                if need == 2 and name not in m.cid: name = t[2]
                j = m.cid[name]; v = num(t[-1]) if need == 3 else None
                if k in ('UP', 'UI'):
                    if v is not None and v < 0 and m.lb[j] == 0 and j not in touched:
                        raise ValueError('ambiguous negative UP bound on ' + name)
                    m.ub[j] = v
                elif k in ('LO', 'LI'): m.lb[j] = v
                elif k == 'FX': m.lb[j] = m.ub[j] = v
                elif k == 'FR': m.lb[j] = m.ub[j] = None
                elif k == 'MI': m.lb[j] = None
                elif k == 'PL': m.ub[j] = None
                elif k == 'BV': m.lb[j], m.ub[j] = F(0), F(1)
                else: raise ValueError('unsupported bound type ' + k)
                if k in ('UI', 'LI', 'BV'): m.isint[j] = True
                touched.add(j)
    amb = [m.cname[j] for j in range(len(m.cname)) if m.isint[j] and j not in touched]
    if amb:
        # Readers disagree ([0,1] or [0,inf)). [0,inf) is a relaxation, so lower bounds stay valid.
        m.warnings.append('%d integer columns have no bound line; read as [0,inf), e.g. %s' % (len(amb), amb[0]))
    if m.negated:
        m.cost = [-c for c in m.cost]; m.offset = -m.offset
    return m
