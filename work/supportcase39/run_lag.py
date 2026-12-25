"""Build windows and run the decomposition ascent on the runner."""
import argparse, os, subprocess, sys
a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float)
a.add_argument('--cap', default='12'); a.add_argument('--ethr', default='0.05'); a.add_argument('--beta', default='0.3'); a.add_argument('--tl', default='20'); a.add_argument('--eps', default='0.03'); a.add_argument('--t', default='0.001'); a = a.parse_args()
h = os.path.dirname(os.path.abspath(__file__)); od = os.path.dirname(a.out)
subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-std=c++17', '-pthread', '-o', od + '/lag', h + '/lag.cpp'], check=True)
subprocess.run([sys.executable, h + '/prep.py', a.model, 'data/supportcase39.sol.gz', od, a.cap, a.ethr, a.beta], check=True)
subprocess.run([od + '/lag', od + '/model.txt', od + '/windows.txt', od + '/lag.out', str(a.minutes), '4', a.tl, a.eps, a.t], check=True)
