"""Tree of blocks with refined interface boxes: joint cost-split optimisation, then refinement of the boxes on the current minimising choice."""
import argparse, glob, json, os, re, subprocess, sys, time
t0 = time.time(); a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--minutes', type=float); a.add_argument('--split', default='k9.txt'); a.add_argument('--opt', type=float, default=30)
a.add_argument('--win', default='6'); a.add_argument('--T', default='1'); a.add_argument('--resume', default=''); a.add_argument('--env', default=''); a = a.parse_args()
h = os.path.dirname(os.path.abspath(__file__)); od = os.path.dirname(a.out); C = ['g++', '-O3', '-march=native', '-std=c++17', '-pthread']
import resource; resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)) if resource.getrlimit(resource.RLIMIT_STACK)[1] == resource.RLIM_INFINITY else None
for p in ('lagopt', 'cells'): subprocess.run(C + ['-o', '/tmp/' + p, h + '/cells/' + p + '.cpp'], check=True)
subprocess.run([sys.executable, h + '/prep.py', a.model, 'data/supportcase39.sol.gz', od, '10', '0.05', '0.3'], check=True, stdout=subprocess.DEVNULL); os.replace(od + '/model.txt', '/tmp/model.txt')
E = dict(os.environ, T=a.T, **dict(q.split('=') for q in a.env.split(':') if q)); w = os.path.join(h, 'cells', a.split); prev = os.path.dirname(a.resume) if a.resume else ''
if prev and glob.glob(prev + '/log.*.gz'): E.update(RAW='1', RESUME=prev); w = prev + '/blocks.txt'
elif a.opt > 0:
    subprocess.run(['/tmp/lagopt', '/tmp/model.txt', '-', w, od + '/opt.txt', str(a.opt * 60), a.win, '4'], check=True); w = od + '/opt.txt'
left = a.minutes * 60 - (time.time() - t0) - 120
p = subprocess.Popen(['/tmp/cells', '/tmp/model.txt', '-', w, str(left), '4', od], env=E, stdout=subprocess.PIPE, text=True); s = ''
for l in p.stdout: print(l, end='', flush=True); s += l
p.wait(); m = re.search(r'BOUND (\S+) UB (\S+) gap (\S+) best gap (\S+)', s); json.dump({'note': 'floating point value of the block bound; see check scripts for verification', 'best_gap_float': float(m[4]) if m else None}, open(a.out, 'w'))
if 'DONE' in s or 'CONSENSUS' in s: open(od + '/DONE', 'w').write('1')
sys.exit(p.returncode)
