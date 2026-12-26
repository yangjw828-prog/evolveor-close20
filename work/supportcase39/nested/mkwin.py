# usage: mkwin.py tree out tau cut iota   -> node costs r_k (sum = c), columns integer in node k when their weight is >= iota * largest weight
# weights exp(-dist/tau); node t's problem gets the total weight of its subtree (nested, nonnegative residuals)
import pickle,sys,numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
L=[l.split() for l in open(sys.argv[1])];tau,cutw=float(sys.argv[3]),float(sys.argv[4]);m,N=map(int,L[0]);F=[int(l[0]) for l in L[1:m+1]];p=m+1;p+=2
nodes=[]
for k in range(N):
    par=int(L[p][2]);q=[list(map(int,L[p+1+u]))[1:] for u in range(4)];p+=5+(4 if par>=0 else 0);nodes.append((par,*q))
desc=[{k} for k in range(N)]
for k in range(N):
    if nodes[k][0]>=0:desc[nodes[k][0]]|=desc[k]
T=[int(i) for i in T];fi={j:q for q,j in enumerate(F)};A=np.zeros((m,m))
for q,i in enumerate(T):
    for j,a in rows[i]:
        if j in fi:A[q,fi[j]]=abs(a)
ri,ci=linear_sum_assignment(-np.log(A+1e-12));rowof={k:q for q,k in zip(ri,ci)}   # site -> tight row index
B=A/np.sqrt((A**2).sum(1))[:,None];W=B@B.T;D=np.where(W>1e-6,-np.log(np.minimum(W,1)+1e-300)+1e-9,np.inf);np.fill_diagonal(D,0);D[~np.isfinite(D)]=0
D=dijkstra(D,directed=False)
own=[]
for k in range(N):
    e=set(nodes[k][4])
    for q in range(N):
        if nodes[q][0]==k:e-=set(nodes[q][4])
    own.append([rowof[fi[j]] for j in e if j in fi])
if any(not o for o in own):print('nodes without own sites',[k for k in range(N) if not own[k]])
dn=np.array([D[:,o].min(1) if o else np.full(m,99.) for o in own])           # node x row
def weights(d):
    w=np.exp(-(d-d.min(0))/tau);w[w<cutw]=0;return w/w.sum(0)
wr=weights(dn);cols=sorted({j for i in T for j,_ in rows[i]});ix={j:q for q,j in enumerate(cols)}
dc=np.full((N,len(cols)),np.inf);mx={}
for q,i in enumerate(T):
    for j,a in rows[i]:mx[j]=max(mx.get(j,0),abs(a))
for q,i in enumerate(T):
    for j,a in rows[i]:dc[:,ix[j]]=np.minimum(dc[:,ix[j]],dn[:,q]-np.log(abs(a)/mx[j]))
wc=weights(dc);iota=float(sys.argv[5]) if len(sys.argv)>5 else 0.5
R=[{} for _ in range(N)]
for q,i in enumerate(T):
    for k in np.flatnonzero(wr[:,q]>0):
        for j,a in rows[i]:R[k][j]=R[k].get(j,0)+wr[k,q]*y[i]*a
for q,j in enumerate(cols):
    if j in fi:continue
    for k in np.flatnonzero(wc[:,q]>0):R[k][j]=R[k].get(j,0)+wc[k,q]*rc[j]
tot=np.zeros(1024)
for r in R:
    for j,v in r.items():tot[j]+=v
top={j:int(np.argmax(wc[:,ix[j]])) for j in cols}
for j in range(1024):
    k=top.get(j,N-1);R[k][j]=R[k].get(j,0)+c[j]-tot[j]
with open(sys.argv[2],'w') as f:
    f.write('%d\n'%N)
    for k in range(N):
        fl=lambda j:int(j not in ix or wc[k,ix[j]]>=iota*wc[:,ix[j]].max())
        f.write('%d %d '%(nodes[k][0],len(R[k]))+' '.join('%d %.17g %d'%(j,R[k][j],fl(j)) for j in sorted(R[k]))+'\n')
print('regions',[len(r) for r in R],'tight rows',[int((wr[k]>0).sum()) for k in range(N)])
