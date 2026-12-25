"""Audit symmetry and per-course data; prints a table per course and decomposition of the incumbent."""
import sys, collections, re
import agg, check_primal
C = collections.Counter; dd = collections.defaultdict
A = agg.load(sys.argv[1]); m = A.m; path = sys.argv[1].replace('.mps.gz', '.sol.gz')
x = check_primal.read_sol(m, path); print('U', check_primal.check(m, x)[0], 'bad', len(check_primal.check(m, x)[1]))
print('students', len({s for s, v in A.sv}), 'pairs', len(A.sv), 'courses', len(A.T), 'groups', len(A.gz), 'courses per student', sorted(C(C(s for s, v in A.sv).values()).items()))
print('single-option/empty sv', sum(len(o) == 0 for o in A.sv.values()), sum(len(o) == 1 for o in A.sv.values()))
print('group sizes', sorted(C(len({s for s, P in A.grp[g]}) for g in A.gz).items()), 'groups with penalties', len(A.gpen))
gz = C()
for g in A.gz:
    mem = {s for s, P in A.grp[g]}; pen = {s for s, v in A.gpen.get(g, ())}; gz[(mem == pen, len(mem - pen), len(pen - mem))] += 1
print('group members vs penalty members', gz.most_common(8))
sg = C(); 
for g in A.gz:
    for s in {s for s, P in A.grp[g]}: sg[s, A.gv[g]] += 1
print('groups per (s,v)', C(sg.values()))
st = dd(set)
for s, v in A.sv: st[v].add(s)
cx = dd(int); ca = dd(int); cd = dd(int); cc = dd(int); cy = dd(int); nn = dd(int); wroom = dd(list)
for j, val in enumerate(x):
    if not val: continue
    k, q = A.kind[j], A.key[j]; val = int(val)
    if k == 'X': cx[q[1]] += A.cost[j]
    elif k == 'a': ca[q[1]] += val
    elif k == 'd': cd[q[0]] += val
    elif k == 'c': cc[A.gv[q]] += val
    elif k == 'Y': cy[q[0]] += A.cost[j]; wroom[q[0], q[2]].append(q[3])
    elif k == 'N': nn[q[0], q[2]] += 1
print('sum best X cost', sum(min(o.values()) for o in A.sv.values() if o))
for v in sorted(A.T):
    ks = A.T[v]; pn = {k for (vv, k, P) in A.preN if vv == v}; py = {(k, T) for (vv, k, T, r) in A.preY if vv == v}
    pats = C(frozenset(A.optN[v, k]) for k in ks if k not in pn); per = {P for k in ks for P in A.optN[v, k]}
    best = sum(min(A.sv[s, v].values()) for s in st[v] if A.sv[s, v])
    print('v', v, 'st', len(st[v]), 'tuts', len(ks), 'preN', len(pn), 'preY', len(py), 'per', len(per), 'free-patterns', len(pats), [len(p) for p in pats], 'min', sorted({A.mn[v, P][0] for P in per if (v, P) in A.mn}),
        'maxT', sorted(C(A.mx[v, P][0] for P in per if (v, P) in A.mx).items()), 'groups', sum(1 for g in A.gz if A.gv[g] == v),
        '| U: X', cx[v], '(best %d)' % best, 'a', ca[v], 'd', cd[v], 'c', cc[v], 'y', cy[v], 'n', sorted((n for (vv, P), n in nn.items() if vv == v), reverse=True))
# column symmetry of tutorials inside a course: compare room options and costs
bad = 0
for v in A.T:
    sig = dd(set)
    for (vv, k, T, r), j in A.Yj.items() if False else (): pass
opt = dd(dict)
for (v, k, T, r), j in A.Yj.items(): opt[v, k][T, r] = A.cost[j]
for v in A.T:
    pn = {k for (vv, k, P) in A.preN if vv == v}; s = {frozenset(opt[v, k].items()) for k in A.T[v] if k not in pn}
    if len(s) > 1: bad += 1; print('asymmetric rooms in', v, len(s))
print('courses with asymmetric free tutorials', bad)
rc = C(); 
for n, S in A.room.items(): rc[len({A.key[j][0] for j in S})] += 1
print('room rows by number of courses', sorted(rc.items())[:40], 'distinct', len(set(A.room.values())))
print('Y cost -1 by course', C(A.key[j][0] for j in A.Yj.values() if A.cost[j] == -1))
print('caps per course', {v: sorted({c for (vv, T), (cs, _, _) in A.cap.items() if vv == v for c in cs.values()}) for v in sorted(A.T)})
con = [c for c in A.conf]; big = [c for c in con if len({v for v, P in c[1]}) > 1]
print('conf rows', len(con), 'multi-course', len(big), 'distinct multi', len({(s, S) for s, S, i in big}))
per = C(P for (s, v), o in A.sv.items() for P in o); print('periods', len(per), per.most_common(200))
clis = C(re.search(r'cli-([\d-]+)', m.rname[i])[1] for s, S, i in A.conf); print('cliques', clis)
