# usage: mktree.py out group root haloThr Dpiece  -> tree of row groups, column separators and pieces for the price step
import pickle,numpy as np,networkx as nx,sys
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
out,grp,rt,hth,D=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])
F=[int(j) for j in F];T=[int(i) for i in T];fi={j:k for k,j in enumerate(F)};m=len(F)
A=np.zeros((m,m))
for q,i in enumerate(T):
    for j,a in rows[i]:
        if j in fi:A[q,fi[j]]=abs(a)
W=A.T@A;dg=np.sqrt(np.diag(W));W=W/dg[:,None]/dg[None,:]
def graph(th):
    G=nx.Graph();G.add_nodes_from(range(m))
    for q in range(m):
        s=[k for k in range(m) if A[q,k]>th]
        for a in s:
            for e in s:
                if a<e:G.add_edge(a,e,w=max(1e-3,-np.log(min(1,W[a,e]+1e-12))))
    return G
G0=graph(0.0);G1=graph(hth)
def elim(order):
    H=G0.copy();bag={}
    for v in order:
        nb=list(H[v]);bag[v]=nb
        for i in range(len(nb)):
            for q in range(i):H.add_edge(nb[i],nb[q])
        H.remove_node(v)
    return bag
mode=sys.argv[6] if len(sys.argv)>6 else 'dist'
if mode=='dist':
    dist=nx.single_source_dijkstra_path_length(G0,rt,weight='w');order=sorted(range(m),key=lambda v:-dist[v])
else: # greedy min degree/fill, root last
    H=G0.copy();order=[]
    while len(H)>1:
        v=min((v for v in H if v!=rt),key=lambda v:(len(H[v]),));nb=list(H[v]);order.append(v)
        for i in range(len(nb)):
            for q in range(i):H.add_edge(nb[i],nb[q])
        H.remove_node(v)
    order.append(rt)
bag=elim(order);pos={v:k for k,v in enumerate(order)};par={v:(min(bag[v],key=lambda u:pos[u]) if bag[v] else None) for v in order}
ch={v:[] for v in order}
for v in order:
    if par[v] is not None:ch[par[v]].append(v)
sigr={}
for i in T:sigr[i]=min((fi[j] for j,_ in rows[i] if j in fi),key=lambda u:pos[u])
Fs=set(F)
up={v:par[v] for v in order};mem={v:[v] for v in order};nr={v:[i for i in T if sigr[i]==v] for v in order};top=order[-1]
for v in order:
    if up[v] is None and v!=top:up[v]=top
def kids(v):return [u for u in up if up[u]==v]
def merge(c_,p_): # c into p
    mem[p_]+=mem[c_];nr[p_]+=nr[c_]
    for u in kids(c_):up[u]=p_
    del up[c_],mem[c_],nr[c_]
def elimsites():
    dsc={v:[v] for v in up}
    od=sorted(up,key=lambda v:pos[v])
    for v in od:
        if up[v] is not None:dsc[up[v]]+=dsc[v]
    rowsof={}
    for v in up:
        for i in nr[v]:
            for j,_ in rows[i]:
                if j in fi:rowsof.setdefault(j,set()).add(v)
    own={v:0 for v in up}
    for j,s_ in rowsof.items():
        v=min(s_,key=lambda v:pos[v])
        while not s_<=set(dsc[v]):v=up[v]
        own[v]+=1
    return own
while True:
    e=[v for v in up if not nr[v] and v!=top]
    if e:merge(e[0],up[e[0]]);continue
    if not nr[top]:
        k=kids(top)
        if len(k)==1:merge(k[0],top);continue
    break
while True:
    own=elimsites();best=None
    for v in up:
        p_=up[v]
        if p_ is None:continue
        z=own[v]+own[p_]
        if z<=grp and (best is None or (z,pos[v])<best[0]):best=((z,pos[v]),v,p_)
    if best is None:break
    merge(best[1],best[2])
og=sorted(up,key=lambda v:pos[v]);idx={v:k for k,v in enumerate(og)};N=len(og);P=[idx[up[v]] if up[v] is not None else -1 for v in og];M=[sorted(mem[v]) for v in og]
sub=[set() for _ in range(N)];dep=[0]*N;desc=[{k} for k in range(N)]
for k in range(N):
    sub[k]|=set(M[k])
    if P[k]>=0:sub[P[k]]|=sub[k];desc[P[k]]|=desc[k]
for k in reversed(range(N)):dep[k]=0 if P[k]<0 else dep[P[k]]+1
sig=[-1]*len(rows);rn={}
for k,v in enumerate(og):
    for i in nr[v]:rn[i]=k;sig[i]=sigr[i]
colrows={}
for i in T:
    for j,_ in rows[i]:colrows.setdefault(j,[]).append(i)
S=[];E=[]
for k in range(N):
    s=[];e=[]
    for j,r in colrows.items():
        a=sum(rn[i] in desc[k] for i in r)
        if a==len(r):e.append(j)
        elif a:s.append(j)
    S.append(sorted(s));E.append(sorted(e))
Os=[sum(j in Fs for j in set(E[k])-set().union(*[E[q] for q in range(N) if P[q]==k])) for k in range(N)]
print('groups',N,'depth',max(dep),'own sites',Os,'rows',[len(nr[v]) for v in og])
print('par',P)
print('S sites/active/all',[(sum(j in Fs for j in s),int(sum(j not in Fs and abs(rc[j])<4 for j in s)),len(s)) for s in S])
print('max',max(sum(j in Fs for j in s) for s in S),'uncovered cols',1024-len(colrows))
# sites for the non tight rows / columns: nearest site, only used to say which columns are kept integer
cen=[]
for r in rows:
    w=np.array([abs(a) for _,a in r]);p=np.array([[j//32,j%32] for j,_ in r]);cen.append(w@p/w.sum())
cen=np.array(cen);sp_=np.array([[j//32,j%32] for j in F])
for i in range(len(rows)):
    if sig[i]<0:sig[i]=int(np.argmin(((sp_-cen[i])**2).sum(1)))
f=open(out,'w');Pr=lambda s:f.write('%d %s\n'%(len(s),' '.join(map(str,sorted(s)))))
f.write('%d %d\n'%(m,N))
for k in range(m):f.write('%d\n'%F[k])
f.write(' '.join(map(str,sig))+'\n')
f.write('%d '%len(T)+' '.join('%d %d'%(i,rn[i]) for i in T)+'\n')
def hop(s,G,d):
    seen=set(s);fr=set(s)
    for _ in range(d):fr={u for v in fr for u in G[v]}-seen;seen|=fr
    return seen
info=[]
for k in range(N):
    f.write('S %d %d\n'%(k,P[k]));Pr(M[k]);Pr(sub[k]);Pr(S[k]);Pr(E[k])
    if P[k]<0:continue
    Pr([]);Pr([]);Pr([]);Pr([])
f.close();print(info)
