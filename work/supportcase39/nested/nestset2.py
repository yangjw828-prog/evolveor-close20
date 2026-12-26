# usage: nestset.py group haloThr capN out intHaloThr   -> nested set structure from an elimination tree of the coupling graph
import pickle,numpy as np,networkx as nx,sys
from scipy.optimize import linear_sum_assignment
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
grp,hth,D,out=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),sys.argv[4];ith=float(sys.argv[5]);r=1
F=[int(j) for j in F];T=[int(i) for i in T];fi={j:k for k,j in enumerate(F)};m=len(F)
A=np.zeros((m,m))
for q,i in enumerate(T):
    for j,a in rows[i]:
        if j in fi: A[q,fi[j]]=abs(a)
ri,ci=linear_sum_assignment(-np.log(A+1e-12));site_row=[0]*m
for q,k in zip(ri,ci): site_row[k]=T[q]
def graph(th):
    G=nx.Graph();G.add_nodes_from(range(m))
    for q in range(m):
        s=[k for k in range(m) if A[q,k]>th]
        for a in s:
            for e in s:
                if a<e: G.add_edge(a,e)
    return G
G0=graph(0.0);G1=graph(hth);G2=graph(0.004);G3=graph(ith)
near=[min(range(m),key=lambda k:(j//32-F[k]//32)**2+(j%32-F[k]%32)**2) for j in range(1024)]
W=A.T@A;dg=np.sqrt(np.diag(W));W=W/dg[:,None]/dg[None,:]
for G in (G0,G2):
    for a,e in G.edges: G[a][e]['w']=max(1e-3,-np.log(min(1,W[a,e]+1e-12)))
# elimination by min-fill with ties broken towards small degree
rt=int(sys.argv[6]) if len(sys.argv)>6 else 70
dist=nx.single_source_dijkstra_path_length(G0,rt,weight='w');order=sorted(range(m),key=lambda v:-dist[v]);bag={};H=G2.copy()
for v in order:
    nb=list(H[v]);bag[v]=nb
    for i in range(len(nb)):
        for q in range(i): H.add_edge(nb[i],nb[q])
    H.remove_node(v)
pos={v:k for k,v in enumerate(order)};par={v:(min(bag[v],key=lambda u:pos[u]) if bag[v] else None) for v in order}
ch={v:[] for v in order}
for v in order:
    if par[v] is not None: ch[par[v]].append(v)
# contract: groups of up to grp sites along the tree
g={};mem=[]
for v in order:                                      # children before parents
    cand=[g[u] for u in ch[v]]; best=None
    if cand:
        k=min(cand,key=lambda q:len(mem[q])); 
        if len(mem[k])<grp and (len(cand)==1 or all(len(mem[q])<grp for q in cand) and sum(len(mem[q]) for q in cand)<grp): best=cand
    if best:
        k=best[0]
        for q in best[1:]:
            if q!=k:
                for u in mem[q]: g[u]=k
                mem[k]+=mem[q];mem[q]=[]
        mem[k].append(v);g[v]=k
    else: g[v]=len(mem);mem.append([v])
ids=[k for k in range(len(mem)) if mem[k]];gp={}
for k in ids:
    top=max(mem[k],key=lambda u:pos[u]);p=par[top];gp[k]=g[p] if p is not None else -1
order_g=sorted(ids,key=lambda k:max(pos[u] for u in mem[k]));
for k in ids:
    if gp[k]<0 and k!=order_g[-1]: gp[k]=order_g[-1]
sub={k:set(mem[k]) for k in ids}
for k in order_g:
    if gp[k]>=0: sub[gp[k]]|=sub[k]
depth={}
for k in reversed(order_g): depth[k]=0 if gp[k]<0 else depth[gp[k]]+1
print('groups',len(ids),'sizes',[len(mem[k]) for k in order_g],'depth',max(depth.values()),'roots',sum(gp[k]<0 for k in ids))
def hop(S,G,d):
    seen=set(S);fr=set(S)
    for _ in range(d): fr={u for v in fr for u in G[v]}-seen;seen|=fr
    return seen
allS=set(range(m));cols=[[j for j,_ in rows[site_row[k]]] for k in range(m)];yr=[y[site_row[k]] for k in range(m)]
def cs(S): return sorted({j for k in S for j in cols[k]})
def cost(S,om,Eset=None):
    d={}
    for k in S:
        for j,a in rows[site_row[k]]: d[j]=d.get(j,0)+om(k)*yr[k]*a
    return d

cen=[]
for r in rows:
    w=np.array([abs(a) for _,a in r]);p=np.array([[j//32,j%32] for j,_ in r]);cen.append(w@p/w.sum())
cen=np.array(cen);sp_=np.array([[j//32,j%32] for j in F]);sig=[int(np.argmin(((sp_-q)**2).sum(1))) for q in cen]
for k in range(m): sig[site_row[k]]=k
idx={k:q for q,k in enumerate(order_g)};f=open(out,'w');P=lambda S:f.write('%d %s\n'%(len(S),' '.join(map(str,sorted(S)))))
f.write('%d %d\n'%(m,len(ids)))
for k in range(m): f.write('%d '%F[k]);P(cols[k])
f.write(' '.join(map(str,near))+'\n'+' '.join(map(str,sig))+'\n')
Hsx={};info=[]
for k in order_g: Q=sub[k];Hsx[k]=hop(Q,G1,1)-Q
for k in order_g:
    Q=sub[k];comp=allS-Q;pk=gp[k];up=comp if pk<0 else ((sub[pk]|Hsx[pk])-Q)
    Hs=Hsx[k];Hp=hop(comp,G1,1)-comp;IS=Q|hop(Q,G3,1);IP=up if pk<0 else ((sub[pk]|hop(sub[pk],G3,1))-Q);IP=IP|(hop(IP,G3,1)&Q)
    f.write('S %d %d\n'%(idx[k],idx[pk] if pk>=0 else -1));P(mem[k]);P(Q);P(Hs);P(Hp);P(IS);P(IP);pcs=[]
    if comp:
        for cc in nx.connected_components(nx.Graph(G2.subgraph(Hs|Hp))):
            hs,hp=Hs&cc,Hp&cc
            if not hs or not hp: continue
            ds=nx.multi_source_dijkstra_path_length(G2,cc,weight='w');l=set(hs);rr=set(hp)
            for v,_ in sorted(ds.items(),key=lambda q:q[1]):
                if v in Q and len(l)<D: l.add(v)
                if v in up and len(rr)<D: rr.add(v)
            pcs.append((l,rr))
    f.write('%d\n'%len(pcs))
    for l,rr in pcs: P(l);P(rr)
    info.append((idx[k],idx[pk] if pk>=0 else -1,len(mem[k]),len(Q),len(Hs),len(Hp),[(len(l),len(rr)) for l,rr in pcs]))
f.close()
print(info)
