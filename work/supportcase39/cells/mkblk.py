# mkblk.py out grp tau cut iota [thr] : blocks of tight sites from an elimination tree of the thresholded coupling graph, costs spread over blocks
import pickle,sys,numpy as np,networkx as nx
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
out,grp,tau,cutw,iota=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]);thr=float(sys.argv[6]) if len(sys.argv)>6 else 0.02
F=[int(j) for j in F];T=[int(i) for i in T];fi={j:k for k,j in enumerate(F)};m=len(F);A=np.zeros((m,m))
for q,i in enumerate(T):
    for j,a in rows[i]:
        if j in fi:A[q,fi[j]]=abs(a)
rel=A/A.max(1)[:,None];Y=A*np.array([y[i] for i in T])[:,None]
G=nx.Graph();G.add_nodes_from(range(m))
for q in range(m):
    s=np.flatnonzero(rel[q]>thr)
    for a in s:
        for e in s:
            if a<e:G.add_edge(a,e)
while True:
    cc=list(nx.connected_components(G))
    if len(cc)==1:break
    s=cc[-1] if len(cc[-1])<len(cc[0]) else cc[0];best=(-1,)
    for u in s:
        for v in range(m):
            if v not in s:
                w=np.minimum(rel[:,u],rel[:,v]).max()
                if w>best[0]:best=(w,u,v)
    G.add_edge(best[1],best[2]);print('weak link',best[0])
H=G.copy();order=[];bag={}
while len(H):
    def fill(v):
        nb=list(H[v]);return sum(not H.has_edge(nb[i],nb[q]) for i in range(len(nb)) for q in range(i))
    v=min(H,key=lambda v:(fill(v),len(H[v]),v));nb=list(H[v]);bag[v]=nb;order.append(v)
    for i in range(len(nb)):
        for q in range(i):H.add_edge(nb[i],nb[q])
    H.remove_node(v)
pos={v:k for k,v in enumerate(order)};par={v:min(bag[v],key=lambda u:pos[u]) if bag[v] else None for v in order};own={v:{v} for v in order};top=order[-1]
print('width',max(map(len,bag.values())))
def below(v):
    s=set(own[v]);st=[u for u in par if par[u]==v]
    while st:
        u=st.pop();s|=own[u];st+=[w for w in par if par[w]==u]
    return s
def strength(v):
    s=below(v);k=np.array([q in s for q in range(m)]);return np.minimum(Y[:,k].sum(1),Y[:,~k].sum(1)).clip(0,6).sum()
while True:
    b_=None
    for v in par:
        p=par[v]
        if p is None:continue
        z=len(own[v])+len(own[p])
        if z>grp:continue
        s=strength(v)/z**0.7
        if b_ is None or s>b_[0]:b_=(s,v,p)
    if b_ is None:break
    _,v,p=b_;own[p]|=own.pop(v);par.pop(v)
    for u in par:
        if par[u]==v:par[u]=p
og=sorted(par,key=lambda v:pos[v]);idx={v:k for k,v in enumerate(og)};N=len(og);P=[-1 if par[v] is None else idx[par[v]] for v in og]
print('blocks',N,'par',P,'own',[len(own[v]) for v in og],'line strength',[round(strength(v),1) for v in og])
ri,ci=linear_sum_assignment(-np.log(A+1e-12));rowof={k:q for q,k in zip(ri,ci)}
B=A/np.sqrt((A**2).sum(1))[:,None];W=B@B.T;D=np.where(W>1e-6,-np.log(np.minimum(W,1)+1e-300)+1e-9,np.inf);np.fill_diagonal(D,0);D[~np.isfinite(D)]=0;D=dijkstra(D,directed=False)
dn=np.array([D[:,[rowof[k] for k in own[v]]].min(1) for v in og])
def weights(d):
    w=np.exp(-(d-d.min(0))/tau);w=w/w.sum(0);w[w<cutw]=0;return w/w.sum(0)
wr=weights(dn);cols=sorted({j for i in T for j,_ in rows[i]});ix={j:q for q,j in enumerate(cols)};dc=np.full((N,len(cols)),np.inf);mx={}
for i in T:
    for j,a in rows[i]:mx[j]=max(mx.get(j,0),abs(a))
for q,i in enumerate(T):
    for j,a in rows[i]:dc[:,ix[j]]=np.minimum(dc[:,ix[j]],dn[:,q]-np.log(abs(a)/mx[j]))
wc=weights(dc);R=[{} for _ in range(N)]
for q,i in enumerate(T):
    for k in np.flatnonzero(wr[:,q]>0):
        for j,a in rows[i]:R[k][j]=R[k].get(j,0)+wr[k,q]*y[i]*a
for q,j in enumerate(cols):
    if j in fi:continue
    for k in np.flatnonzero(wc[:,q]>0):R[k][j]=R[k].get(j,0)+wc[k,q]*rc[j]
tot=np.zeros(1024)
for r in R:
    for j,v in r.items():tot[j]+=v
top_={j:int(np.argmax(wc[:,ix[j]])) for j in cols}
# columns outside all tight rows: to the block with the nearest sites
XY=np.array([[j//32,j%32] for j in F])
for j in range(1024):
    if j in top_:k=top_[j]
    else:
        d=((XY-np.array([j//32,j%32]))**2).sum(1);k=next(q for q,v in enumerate(og) if int(d.argmin()) in own[v])
    R[k][j]=R[k].get(j,0)+c[j]-tot[j]
with open(out,'w') as f:
    f.write('%d\n'%N)
    for k in range(N):
        fl=lambda j:int(j not in ix or wc[k,ix[j]]>=iota*wc[:,ix[j]].max())
        f.write('%d %d '%(P[k],len(R[k]))+' '.join('%d %.17g %d'%(j,R[k][j],fl(j)) for j in sorted(R[k]))+'\n')
print('regions',[len(r) for r in R],'tight rows',[int((wr[k]>0).sum()) for k in range(N)],'sites in region',[sum(j in fi for j in r) for r in R])
own_=[own[v] for v in og];g=[[' .']*32 for _ in range(32)]
for k,j in enumerate(F):g[j//32][j%32]=' '+chr(65+next(q for q in range(N) if k in own_[q]))
print('\n'.join(''.join(a) for a in g))
