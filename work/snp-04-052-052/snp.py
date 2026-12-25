"""Decode the planning structure of snp models from the raw matrix (no solver, exact numbers)."""
import sys, os, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps
from fractions import Fraction as F
class S:
    def __init__(s, path):
        s.m = m = mps.read(path); s.n = len(m.cname); s.M = len(m.rname)
        s.rows = [[] for _ in range(s.M)]
        for j, c in enumerate(m.col):
            for i, v in c: s.rows[i].append((j, v))
        s.num = lambda i: int(m.rname[i][2:])
        # chains of equality rows linked by a -1/+1 column in consecutive rows
        s.chain = {}; s.t = {}; s.chains = []
        cur = []
        for i in range(s.M):
            link = None
            if i and m.lo[i] == m.hi[i] == 0 and m.lo[i-1] == m.hi[i-1] == 0:
                prev = {j for j, v in s.rows[i-1] if v == -1 and not m.isint[j]}
                link = next((j for j, v in s.rows[i] if v == 1 and j in prev and len(m.col[j]) >= 2), None)
            if link is None:
                if len(cur) > 5: s.chains.append(cur)
                cur = [i]
            else: cur.append(i)
        if len(cur) > 5: s.chains.append(cur)
        for k, c in enumerate(s.chains):
            for t, i in enumerate(c): s.chain[i] = k; s.t[i] = t
        # block of a chain by contents
        s.kind = []
        for c in s.chains:
            ents = [e for i in c for e in s.rows[i]]
            ints = [(j, v) for j, v in ents if m.isint[j]]
            pos = sum(v > 0 for _, v in ints); neg = sum(v < 0 for _, v in ints)
            big = max(len(s.rows[i]) for i in c)
            s.kind.append('CUST' if not ints and big <= 4 else 'DC' if not ints else 'SUP' if pos and neg else 'BOM' if neg else ('FG' if max(sum(m.isint[j] for j, _ in s.rows[i]) for i in c) >= 3 else 'WH'))
    def show(s, i, k=70):
        m = s.m
        return '%s: %s in [%s,%s]' % (m.rname[i], ' '.join('%+g*%s(%s%s,%g)' % (float(v), m.cname[j], 'I' if m.isint[j] else 'C', '' if m.ub[j] is None else '<=%g' % float(m.ub[j]), float(m.cost[j])) for j, v in s.rows[i][:k]), m.lo[i] and float(m.lo[i]), m.hi[i] and float(m.hi[i]))
THREADS = [4]
def highs(m, relax=True, ints=None, threads=None):
    threads = threads or THREADS[0]
    import highspy, numpy as np
    inf = highspy.kHighsInf; f = lambda v, d: d if v is None else float(v); n = len(m.cname)
    lp = highspy.HighsLp(); lp.num_col_ = n; lp.num_row_ = len(m.rname)
    lp.col_cost_ = np.array([float(c) for c in m.cost]); lp.offset_ = float(m.offset)
    lp.col_lower_ = np.array([f(v, -inf) for v in m.lb]); lp.col_upper_ = np.array([f(v, inf) for v in m.ub])
    lp.row_lower_ = np.array([f(v, -inf) for v in m.lo]); lp.row_upper_ = np.array([f(v, inf) for v in m.hi])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.cumsum([0] + [len(c) for c in m.col])
    lp.a_matrix_.index_ = np.array([i for c in m.col for i, _ in c]); lp.a_matrix_.value_ = np.array([float(a) for c in m.col for _, a in c])
    if not relax or ints is not None:
        sel = set(range(n)) if ints is None else set(ints)
        lp.integrality_ = [highspy.HighsVarType.kInteger if m.isint[j] and j in sel else highspy.HighsVarType.kContinuous for j in range(n)]
    h = highspy.Highs(); h.setOptionValue('threads', threads); h.passModel(lp); return h
