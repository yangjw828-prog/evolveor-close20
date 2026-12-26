# usage: mkcost2.py tree pot tau cut   -> child costs from root LP duals; every row / column cost is spread over the tree nodes with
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
wc=weights(dc);out=open(sys.argv[2],'w');hs=[]
for k in range(N):
    if nodes[k][0]<0:cost={j:c[j] for j in range(1024)}
    else:
        S=sorted(desc[k]);cost={};sr=wr[S].sum(0);sc=wc[S].sum(0);hs.append(int((sr>0).sum()))
        for j in cols:
            if sc[ix[j]]>0 and j not in fi:cost[j]=sc[ix[j]]*rc[j]
        for q,i in enumerate(T):
            if sr[q]>0:
                for j,a in rows[i]:cost[j]=cost.get(j,0)+sr[q]*y[i]*a
    for j,v in sorted(cost.items()):
        if v!=0:out.write('%d %d %.17g\n'%(k,j,v))
print('rows in problems',hs)
