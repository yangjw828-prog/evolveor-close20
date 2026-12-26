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
H=G0.copy();order=[];bag={}
while H.number_of_nodes():
    best=None
    for v in H:
        nb=list(H[v]);fill=sum(1 for a in range(len(nb)) for e in range(a) if not H.has_edge(nb[a],nb[e]));k=(fill,len(nb))
        if best is None or k<best[0]: best=(k,v)
    v=best[1];nb=list(H[v]);bag[v]=nb
    for a in nb:
        for e in nb:
            if a<e: H.add_edge(a,e)
    H.remove_node(v);order.append(v)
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
order_g=sorted(ids,key=lambda k:max(pos[u] for u in mem[k]));sub={k:set(mem[k]) for k in ids}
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
idx={k:q for q,k in enumerate(order_g)};f=open(out,'w');f.write('%d\n'%len(ids));info=[]
for k in order_g:
    Q=sub[k];comp=allS-Q;Hs=hop(Q,G1,r)-Q;Hp=hop(comp,G1,r)-comp;IS=Q|hop(Q,G3,1);IP=comp|hop(comp,G3,1);Sx=Q|Hs;Px=comp|Hp;O=Hs|Hp
    cS=set(cs(Sx));cP=set(cs(Px)) if comp else set()
    if comp: C=cost(Sx,lambda s:0.5 if s in O else 1.0)
    else: C={j:c[j] for j in range(1024)};cS=set(range(1024))
    if comp:
        for j in cS:
            C[j]+=rc[j]*(0.5 if j in cP else 1.0)
            if j not in cP: C[j]=c[j] if abs(C[j]-c[j])<1e-6 else C[j]
    f.write('S %d %d %d\n'%(idx[k],idx[gp[k]] if gp[k]>=0 else -1,len(mem[k])))
    f.write('%d %s\n'%(len(C),' '.join('%d %.17g'%(j,C[j]) for j in sorted(C))))
    wi=lambda d,I:f.write('%d %s\n'%(sum(near[j] in I for j in d),' '.join(str(j) for j in sorted(d) if near[j] in I)))
    wi(C,IS);own=[j for j in range(1024) if near[j] in mem[k]];f.write('%d %s\n'%(len(own),' '.join(map(str,own))));core=[F[s] for s in mem[k]];f.write('%d %s\n'%(len(core),' '.join(map(str,core))))
    pcs=[]
    if comp:
        B=nx.Graph(G2.subgraph(Hs|Hp))
        for cc in nx.connected_components(B):
            hs,hp=Hs&cc,Hp&cc
            if not hs or not hp: continue
            ds=nx.multi_source_dijkstra_path_length(G2,cc,weight='w')
            l=set(hs);rr=set(hp)
            for v,_ in sorted(ds.items(),key=lambda q:q[1]):
                if v in Q and len(l)<D: l.add(v)
                if v in comp and len(rr)<D: rr.add(v)
            cl,cr=set(cs(l)),set(cs(rr));cL=cost(l,lambda s:0.5 if s in O else 1.0);cR=cost(rr,lambda s:0.5 if s in O else 1.0)
            for j in cl|cr:
                sh=0.5 if j in cl and j in cr else 1.0
                if j in cl: cL[j]+=sh*rc[j]
                if j in cr: cR[j]+=sh*rc[j]
            pcs.append((len(l),len(rr),len(cl&cr),cL,cR,IS&l,IP&rr))
    f.write('%d\n'%len(pcs))
    for p in pcs:
        for d,I2 in ((p[3],p[5]),(p[4],p[6])): f.write('%d %s\n'%(len(d),' '.join('%d %.17g'%(j,d[j]) for j in sorted(d))));wi(d,I2)
    info.append((idx[k],idx[gp[k]] if gp[k]>=0 else -1,len(mem[k]),len(Q),len(Hs),len(Hp),[p[:3] for p in pcs]))
f.close()
for q in info: print(*q)
