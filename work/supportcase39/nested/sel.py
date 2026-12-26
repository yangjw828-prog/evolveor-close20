# keep only the subtree of one node: sel.py tree node -> list of nodes in order
import sys
par=[int(l.split()[2]) for l in open(sys.argv[1]) if l.startswith('S ')];k=int(sys.argv[2]);d={k}
for q in reversed(range(len(par))):
    if par[q] in d:d.add(q)
print(','.join(map(str,sorted(d))))
