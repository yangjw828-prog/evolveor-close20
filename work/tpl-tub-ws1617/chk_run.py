"""Run the independent checker on certificates of an earlier run."""
import sys, os, glob, subprocess, time
os.makedirs('out', exist_ok=True)
for f in sorted(glob.glob('prev/*cert*.json.gz')):
    t = time.time(); r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chk_dec.py'), sys.argv[1], f], capture_output=True, text=True); print(f, r.stdout[-3000:], r.stderr[-3000:], '%.0fs' % (time.time() - t), flush=True); open('out/check-' + os.path.basename(f)[:-8] + '.json', 'w').write(r.stdout + r.stderr[-2000:])
