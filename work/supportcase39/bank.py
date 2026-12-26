"""Exact window bounds for stored cost splits. usage: bank.py model out.json --minutes M --lags splits/a.out,splits/b.out [--tl1 s --tl2 s --eps e]"""
import argparse, os, subprocess, sys
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--lags'); a.add_argument('--tl1', default='600'); a.add_argument('--tl2', default='300'); a.add_argument('--eps', default='0.01'); a.add_argument('--resume', default=''); a = a.parse_args()
h = os.path.dirname(os.path.abspath(__file__)); od = os.path.dirname(a.out)
for lag in a.lags.split(','):
    d = os.path.join(od, os.path.splitext(os.path.basename(lag))[0]); os.makedirs(d, exist_ok=True)
    r = subprocess.run([sys.executable, h + '/certify.py', a.model, os.path.join(h, lag), d, '4', a.eps, a.tl1, a.tl2, 'data/supportcase39.sol.gz'], capture_output=True, text=True)
    open(d + '/certify.log', 'w').write(r.stdout + r.stderr); print(lag, r.returncode, r.stdout[-600:], r.stderr[-400:], flush=True)
