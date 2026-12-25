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
for i in range(12, 0, -1):
    try: get(B + 'downloads/solutions/%s/%d/%s.sol.gz' % (name, i, name), 'data/%s.sol.gz' % name); print('solution id', i); break
    except urllib.error.HTTPError: pass
else: print('no solution file found')
