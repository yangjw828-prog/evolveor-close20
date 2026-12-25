"""Download an original .mps.gz (and optionally the newest MIPLIB solution) and verify its hash."""
import json, os, re, sys, urllib.request, urllib.error
import mps
B = 'https://miplib.zib.de/'
def get(u, p):
    with urllib.request.urlopen(u, timeout=300) as r, open(p, 'wb') as f:
        while b := r.read(1 << 20): f.write(b)
name = sys.argv[1]; plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plan.json')))
if name not in plan: sys.exit('not one of the 20 instances: ' + name)
os.makedirs('data', exist_ok=True); p = 'data/%s.mps.gz' % name; get(B + 'WebData/instances/%s.mps.gz' % name, p)
h = mps.sha256(p); want = plan[name]['sha256']; print('sha256', h)
if want is None: print('NOTE: no frozen hash for this model; record this one in plan.json')
elif h != want: sys.exit('HASH MISMATCH, expected ' + want)
import gzip, re
def try_sol(i):
    q = 'data/%s.%d.sol.gz' % (name, i)
    try:
        get(B + 'downloads/solutions/%s/%d/%s.sol.gz' % (name, i, name), q)
        with gzip.open(q, 'rt') as f: head = f.readline()      # the site answers 200 with HTML for missing files
        print('solution', i, head.strip()[:80]); return True
    except (urllib.error.HTTPError, gzip.BadGzipFile, UnicodeDecodeError):
        if os.path.exists(q): os.remove(q)
        return False
ok = [i for i in range(1, 16) if try_sol(i)]
print('valid solution ids', ok)
if ok: os.replace('data/%s.%d.sol.gz' % (name, ok[-1]), 'data/%s.sol.gz' % name)
