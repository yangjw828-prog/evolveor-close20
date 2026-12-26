# tolag.py w.txt windows.txt ; back: tolag.py lag.out w.txt neww.txt back
import sys
if len(sys.argv)>4:
    L=open(sys.argv[1]).read().split('\n');K=int(L[0].split()[0]);W=[l.split() for l in open(sys.argv[2]).read().split('\n')[1:K+1]];out=['%d'%K]
    for a,l in zip(W,L[1:K+1]):
        fl={a[2+3*i]:a[4+3*i] for i in range(int(a[1]))};t=l.split();n=int(t[0]);q=[(t[1+2*i],t[2+2*i]) for i in range(n)];have={j for j,_ in q}
        q+=[(j,'0') for j in fl if j not in have];out.append('%s %d '%(a[0],len(q))+' '.join('%s %s %s'%(j,v,fl.get(j,'1')) for j,v in q))
    open(sys.argv[3],'w').write('\n'.join(out)+'\n')
else:
    L=open(sys.argv[1]).read().split('\n');K=int(L[0]);o=['%d'%K]
    for l in L[1:K+1]:t=l.split();o.append(t[1]+' '+' '.join(t[2+3*i]+' '+t[3+3*i] for i in range(int(t[1]))))
    open(sys.argv[2],'w').write('\n'.join(o)+'\n')
