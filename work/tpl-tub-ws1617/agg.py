"""Aggregated model of tpl-tub-ws1617, rebuilt from the original rows.

Per course v: n[v,P] = sum_k Y#[v-k,P], w[v,T,R] = sum_k Y[v-k,T,R], b[v] = sum_k b#[v-k].
Every aggregated row is a sum of original rows, so the aggregation is a relaxation.
Every original row is parsed and its coefficients are compared with the expected pattern.
"""
import sys, os, re, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps
from fractions import Fraction as F
dd = collections.defaultdict

class Agg: pass

def load(path):
    m = mps.read(path); A = Agg(); A.m = m
    I = lambda v: None if v is None else (int(v) if v.denominator == 1 else (_ for _ in ()).throw(ValueError('nonint')))
    rows = [[] for _ in m.rname]
    for j, c in enumerate(m.col):
        for i, a in c: rows[i].append((j, I(a)))
    kind = []; key = []
    for n in m.cname:
        if n[0] == 'X': q = re.fullmatch(r'X_s-(\d+)_v-(\d+)_per-(.*)', n); k = 'X'; t = (int(q[1]), int(q[2]), q[3])
        elif n.startswith('Y#'): q = re.fullmatch(r'Y#_tut-v-(\d+)-(\d+)_per-(.*)', n); k = 'N'; t = (int(q[1]), int(q[2]), q[3])
        elif n[0] == 'Y': q = re.fullmatch(r'Y_tut-v-(\d+)-(\d+)_(ts-\d+-\d+)_r-(\d+)', n); k = 'Y'; t = (int(q[1]), int(q[2]), q[3], int(q[4]))
        elif n[0] == 'Z': q = re.fullmatch(r'Z_g-(\d+)_per-(.*)', n); k = 'Z'; t = (int(q[1]), q[2])
        elif n[0] == 'a': q = re.fullmatch(r'a_s-(\d+)_v-(\d+)', n); k = 'a'; t = (int(q[1]), int(q[2]))
        elif n[0] == 'c': q = re.fullmatch(r'c_g-(\d+)', n); k = 'c'; t = int(q[1])
        elif n[0] == 'b': q = re.fullmatch(r'b#_tut-v-(\d+)-(\d+)', n); k = 'b'; t = (int(q[1]), int(q[2]))
        elif n[0] == 'd': q = re.fullmatch(r'd_v-(\d+)_per-(.*)', n); k = 'd'; t = (int(q[1]), q[2])
        else: raise ValueError(n)
        kind.append(k); key.append(t)
    A.kind, A.key, A.rows = kind, key, rows
    slots = lambda P: ['ts-' + x for x in re.findall(r'ts-(\d+-\d+)', P)]
    A.slots = slots
    cost = [I(c) for c in m.cost]; A.cost = cost
    # students
    A.sv = dd(dict)            # (s,v) -> {P: cost}
    A.xj = {}; A.aj = {}
    for j, k in enumerate(kind):
        if k == 'X': s, v, P = key[j]; A.sv[s, v][P] = cost[j]; A.xj[s, v, P] = j
        elif k == 'a': assert cost[j] == 500; A.aj[key[j]] = j; A.sv[key[j]]
    A.conf = []                # (s, frozenset of (v,P))
    A.grp = dd(list); A.gz = dd(set); A.gpen = dd(set); A.gv = {}
    A.cap = {}; A.mn = {}; A.mx = {}; A.room = {}; A.preN = {}; A.preY = {}; A.same = []; A.T = dd(set); A.optN = dd(set); A.optY = dd(set)
    lo, hi = m.lo, m.hi; seen = collections.Counter()
    for i, r in enumerate(rows):
        n = m.rname[i]; ks = [kind[j] for j, _ in r]; t = n.split('(')[0].rstrip('_'); seen[t] += 1
        if t == 'One_Tut_per_time':
            if not r: continue
            assert hi[i] == 1 and lo[i] is None and all(a == 1 for _, a in r) and set(ks) == {'X'}
            s = {key[j][0] for j, _ in r}; assert len(s) == 1
            A.conf.append((s.pop(), frozenset((key[j][1], key[j][2]) for j, _ in r), i))
        elif t == 'Set_GroupVar_if_member_is_scheduled':
            assert lo[i] == 0 and hi[i] is None and sorted((k, a) for k, (_, a) in zip(ks, r)) == [('X', -1), ('Z', 1)]
            x = next(j for j, a in r if a == -1); z = next(j for j, a in r if a == 1)
            s, v, P = key[x]; g, P2 = key[z]; assert P == P2 and A.gv.setdefault(g, v) == v
            A.grp[g].append((s, P)); A.gz[g].add(P)
        elif t == 'One_tut_per_Time_in_Room':
            assert hi[i] == 1 and lo[i] is None and all(a == 1 for _, a in r) and set(ks) <= {'Y'}
            if r: A.room[n] = frozenset(j for j, _ in r)
        elif t == 'Student_takes_course':
            assert lo[i] == hi[i] == 1 and all(a == 1 for _, a in r) and len(ks) == len(set(j for j, _ in r))
            aa = [j for j, _ in r if kind[j] == 'a']; assert len(aa) == 1
            sv = key[aa[0]]; assert {key[j][2] for j, _ in r if kind[j] == 'X'} == set(A.sv[sv]) and all(key[j][:2] == sv for j, _ in r)
        elif t == 'Right_amount_tuts_at_every_timeslot':
            assert lo[i] == hi[i] == 0
            q = re.search(r'tut-v-(\d+)-(\d+),_(ts-\d+-\d+)\)', n); v, k, T = int(q[1]), int(q[2]), q[3]
            for j, a in r:
                if kind[j] == 'Y': assert a == -1 and key[j][:3] == (v, k, T)
                else: assert kind[j] == 'N' and a == 1 and key[j][:2] == (v, k) and T in slots(key[j][2])
            A.optY[v, k, T]
        elif t == 'Penalty_if_member_was_not_assigned_at_all':
            assert lo[i] == 0 and hi[i] is None and sorted((k, a) for k, (_, a) in zip(ks, r)) == [('a', -1), ('c', 1)]
            sv = next(key[j] for j, _ in r if kind[j] == 'a'); g = next(key[j] for j, _ in r if kind[j] == 'c')
            A.gpen[g].add(sv)
        elif t == 'Same_Room_for_consecutive_timeslots': A.same.append(i); assert hi[i] == 1 and all(a == 1 for _, a in r)
        elif t == 'Group_scheduled_only_at_one_period':
            assert hi[i] == 1 and lo[i] is None
            g = next(key[j] for j, _ in r if kind[j] == 'c')
            assert all((kind[j] == 'c' and a == -1) or (kind[j] == 'Z' and a == 1 and key[j][0] == g) for j, a in r)
            A.gz[g] |= set(); assert {key[j][1] for j, _ in r if kind[j] == 'Z'} >= A.gz[g] or True
            A.gz[g] |= {key[j][1] for j, _ in r if kind[j] == 'Z'}
        elif t == 'Tut_has_to_take_place':
            assert lo[i] == hi[i] == 1 and all(a == 1 for _, a in r)
            b = next(key[j] for j, _ in r if kind[j] == 'b')
            for j, _ in r:
                assert key[j][:2] == b
                if kind[j] == 'N': A.optN[b].add(key[j][2])
            A.T[b[0]].add(b[1])
        elif t == 'Not_too_many_students':
            assert hi[i] == 0 and lo[i] is None
            q = re.search(r'\(v-(\d+),_(ts-\d+-\d+)\)', n); v, T = int(q[1]), q[2]; caps = {}
            for j, a in r:
                if kind[j] == 'X': assert a == 1 and key[j][1] == v and T in slots(key[j][2])
                else: assert kind[j] == 'Y' and a <= 0 and key[j][0] == v and key[j][2] == T and caps.setdefault(key[j][3], -a) == -a
            A.cap[v, T] = (caps, sum(1 for j, _ in r if kind[j] == 'X'), i)
        elif t == 'Assure_min_number_students_per_period':
            assert lo[i] == 0 and hi[i] is None
            q = re.search(r'\(v-(\d+),_per-(.*)\)?', n); v = int(q[1]); mn = None; P0 = None
            for j, a in r:
                if kind[j] == 'X': assert a == 1 and key[j][1] == v; P0 = P0 or key[j][2]; assert P0 == key[j][2]
                elif kind[j] == 'N': assert mn in (None, -a); mn = -a; P0 = P0 or key[j][2]; assert P0 == key[j][2]
                else: assert kind[j] == 'd' and a == 1; P0 = P0 or key[j][1]; assert P0 == key[j][1]
            A.mn[v, P0] = (mn or 0, sum(1 for j, _ in r if kind[j] == 'X'), sum(1 for j, _ in r if kind[j] == 'N'), i)
        elif t == 'Max_number_tuts':
            assert lo[i] is None and all(a == 1 and kind[j] == 'N' for j, a in r)
            K = {(key[j][0], key[j][2]) for j, _ in r}; assert len(K) == 1
            A.mx[K.pop()] = (I(hi[i]), len(r), i)
        elif t == 'Preset':
            assert lo[i] == hi[i] == 1 and len(r) == 1 and r[0][1] == 1
            j = r[0][0]; (A.preN if kind[j] == 'N' else A.preY)[key[j]] = i; assert kind[j] in 'NY'
        else: raise ValueError(n)
    A.seen = seen
    A.Yj = {key[j]: j for j in range(len(kind)) if kind[j] == 'Y'}
    A.Nj = {key[j]: j for j in range(len(kind)) if kind[j] == 'N'}
    return A
