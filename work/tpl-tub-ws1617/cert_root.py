"""Lift root duals of the aggregated LP (prev/root.npz) to original rows; writes a one-leaf certificate."""
import sys, json, numpy as np
from fractions import Fraction as F
import agg, lpm
A = agg.load(sys.argv[1]); m = A.m; L = lpm.build(A); du = np.load('prev/root.npz')['du']; assert len(du) == len(L.rn)
y = {}
def put(i, v):
    if (m.lo[i] if v > 0 else m.hi[i]) is not None: y[i] = y.get(i, 0) + v
for k in np.flatnonzero(np.abs(du) > 1e-9):
    n = L.rn[k]; v = F(round(float(du[k]) * 2**30), 2**30); t = n[0]
    if not v: continue
    if t == 'stu': put(m.rid['Student_takes_course_(s-%d,_v-%d)' % n[1:]], v)
    elif t == 'conf': put(n[2], v)
    elif t == 'grp': put(m.rid['Set_GroupVar_if_member_is_scheduled_(g-%d,_s-%d,_per-%s)' % n[1:]], v)
    elif t == 'gone': put(m.rid['Group_scheduled_only_at_one_period_(g-%d)' % n[1]], v)
    elif t == 'gpen': put(m.rid['Penalty_if_member_was_not_assigned_at_all(_g-%d,_s-%d)' % n[1:]], v)
    elif t == 'tut':
        for q in A.T[n[1]]: put(m.rid['Tut_has_to_take_place_(tut-v-%d-%d)' % (n[1], q)], v)
    elif t == 'amt':
        for q in A.T[n[1]]:
            if (n[1], q, n[2]) in A.optY: put(m.rid['Right_amount_tuts_at_every_timeslot_(tut-v-%d-%d,_%s)' % (n[1], q, n[2])], v)
    elif t == 'cap': put(A.cap[n[1], n[2]][2], -v)      # aggregated row is written with the opposite sign
    elif t == 'min': put(A.mn[n[1], n[2]][3], min(v, F(10)))
    elif t == 'room': put(m.rid[n[1]], v)
rc = lambda j: m.cost[j] - sum(y.get(i, 0) * a for i, a in m.col[j])
for (v, P), (mx, _, i) in A.mx.items():
    r = min([rc(j) for j, _ in A.rows[i]]); r = min(r, 0)
    if r: put(i, r)
for q, i in list(A.preN.items()) + list(A.preY.items()):
    j = A.rows[i][0][0]; r = rc(j)
    if r: put(i, r)
json.dump({'model_sha256': m.sha256, 'cuts': [], 'tree': {'mult': {m.rname[i]: str(v) for i, v in y.items() if v}}}, open(sys.argv[2], 'w'))
