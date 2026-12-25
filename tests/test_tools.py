"""Random small MIPs: certified bound must equal the HiGHS optimum; tampered certificates must fail."""
import copy, json, os, random, subprocess, sys, tempfile
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'); sys.path.insert(0, T)
import highspy, mps, check_bound, check_primal

def write(p, seed):
    r = random.Random(seed); n, k = 12, 8; out = ['NAME T', 'ROWS', ' N obj'] + [' %s r%d' % (r.choice('GGL') if i else 'E', i) for i in range(k)]
    typ = [o.split()[0] for o in out[3:]]; x0 = [r.randint(0, 2) for _ in range(n)]; act = [0] * k; out.append('COLUMNS'); out.append(" M1 'MARKER' 'INTORG'")
    for j in range(n):
        if j == n - 3: out.append(" M2 'MARKER' 'INTEND'")
        out.append(' x%d obj %s' % (j, r.randint(-9, 15) if seed % 2 else r.randint(-90, 150) / 10))
        for i in range(k):
            if r.random() < .5: a = r.randint(-5, 9); act[i] += a * x0[j]; out.append(' x%d r%d %d' % (j, i, a))
    out += ['RHS'] + [' rhs r%d %d' % (i, act[i] - (r.randint(0, 2) if typ[i] == 'G' else -r.randint(0, 2) if typ[i] == 'L' else 0)) for i in range(k)]
    out += [' rhs obj 3', 'BOUNDS'] + [(' PL bnd x%d' % j if seed % 4 == 3 and j == n - 1 else ' MI bnd x%d\n UP bnd x%d 3' % (j, j) if seed % 4 == 2 and j == n - 2 else ' UP bnd x%d %d' % (j, r.randint(2, 4))) for j in range(n)] + ['ENDATA']
    open(p, 'w').write('\n'.join(out) + '\n')

def bound(m, c): return check_bound.Checker(m).run(c)[1]
rejected = 0; n = 0
with tempfile.TemporaryDirectory() as d:
    for seed in range(40):
        p, c, sol = d + '/m.mps', d + '/c.json', d + '/s.sol'; write(p, seed); h = highspy.Highs(); h.setOptionValue('output_flag', False)
        h.setOptionValue('mip_rel_gap', 0.0); h.readModel(p); h.run(); opt = h.getInfo().objective_function_value
        subprocess.run([sys.executable, T + '/bb_cert.py', p, c, '--minutes', '1'], check=True, capture_output=True) if h.getModelStatus() == highspy.HighsModelStatus.kOptimal else None
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal: continue
        m = mps.read(p); cert = json.load(open(c)); L = bound(m, cert)
        assert abs(float(L) - opt) < 1e-5, (seed, float(L), opt)
        x = [f'{m.cname[j]} {round(v) if m.isint[j] else v!r}' for j, v in enumerate(h.getSolution().col_value)]
        open(sol, 'w').write('\n'.join(x)); obj, _ = check_primal.check(m, check_primal.read_sol(m, sol)); assert abs(float(obj) - opt) < 1e-5
        if 'expr' in cert['tree']:                       # tamper: drop a child, open a gap in the split
            n += 1
            for f in (lambda t: t.pop('left'), lambda t: t.update(floor=t['floor'] + .5)):
                bad = copy.deepcopy(cert); f(bad['tree'])
                try: bound(m, bad)
                except check_bound.Bad: rejected += 1
        bad = copy.deepcopy(cert); bad['model_sha256'] = 'x'
        try: bound(m, bad); raise AssertionError
        except check_bound.Bad: pass
        # CG cut from random non-negative row mixes must keep every enumerated feasible point (here: the optimum)
        ck = check_bound.Checker(m); r = random.Random(seed)
        for t in range(30):
            mu = {m.rname[i]: str((1 if m.lo[i] is not None else -1) * mps.F(r.randint(0, 6), 7)) for i in range(8)}
            try: ck.add_cut({'name': 'c%d' % t, 'mult': mu, 'flip': [x for x in m.cname if r.random() < .4]})
            except check_bound.Bad: continue
            v = [round(z) if m.isint[j] else z for j, z in enumerate(h.getSolution().col_value)]; i = ck.id['c%d' % t]
            assert sum(float(a) * v[j] for j, a in ck.rows[i].items()) >= float(ck.lo[i]) - 1e-6
assert rejected == 2 * n, (rejected, n)
print('ok: 40 models, %d tampered certificates rejected' % rejected)
