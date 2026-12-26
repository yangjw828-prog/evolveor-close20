"""Build windows and run the decomposition ascent (optionally with domain tightening) on the runner."""
import argparse, os, subprocess, sys
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float)
a.add_argument('--cap', default='12'); a.add_argument('--ethr', default='0.05'); a.add_argument('--beta', default='0.3'); a.add_argument('--tl', default='20'); a.add_argument('--eps', default='0.03'); a.add_argument('--t', default='0.001')
a.add_argument('--delta', default='-1'); a.add_argument('--period', default='0'); a.add_argument('--warm', default=''); a.add_argument('--domin', default=''); a.add_argument('--resume', default=''); a.add_argument('--merges', default='0'); a.add_argument('--mtl', default='60'); a = a.parse_args()
h = os.path.dirname(os.path.abspath(__file__)); od = os.path.dirname(a.out)
subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-std=c++17', '-pthread', '-o', od + '/lag', h + '/lag.cpp'], check=True)
subprocess.run([sys.executable, h + '/prep.py', a.model, 'data/supportcase39.sol.gz', od, a.cap, a.ethr, a.beta], check=True)
if a.warm:  # reuse a stored cost split (same file layout as windows.txt apart from the header line)
    t = open(os.path.join(h, a.warm) if not os.path.isabs(a.warm) else a.warm).read().split('\n'); t[0] = t[0].split()[0]; open(od + '/windows.txt', 'w').write('\n'.join(t))
cmd = [od + '/lag', od + '/model.txt', od + '/windows.txt', od + '/lag.out', str(a.minutes), '4', a.tl, a.eps, a.t, a.delta, a.period, od + '/dom.out']
cmd.append((os.path.join(h, a.domin) if not os.path.isabs(a.domin) else a.domin) if a.domin else '-'); cmd += [a.merges, a.mtl]
subprocess.run(cmd, check=True)
