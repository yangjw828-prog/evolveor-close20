import sys,re,numpy as np,networkx as nx
src=open('nestset2.py').read();a=src.index("# elimination by min-fill");sys.argv=['x','3','0.01','8','/tmp/x','1'];exec(src[:a])
def elim(order,G):
    H=G.copy();pos={v:i for i,v in enumerate(order)};bag={}
    for v in order:
        nb=[u for u in H[v]];bag[v]=nb
        for i in range(len(nb)):
            for q in range(i): H.add_edge(nb[i],nb[q])
        H.remove_node(v)
    return bag
for G,nm in ((G2,'0.004'),(graph(0.01),'0.01')):
    for a_,e in G.edges: G[a_][e]['w']=max(1e-3,-np.log(min(1,W[a_,e]+1e-12)))
    G0w=G0
    res=[]
    for root in range(m):
        d=nx.single_source_dijkstra_path_length(G0,root,weight='w');order=sorted(range(m),key=lambda v:-d[v]);bag=elim(order,G);s=[len(bag[v]) for v in range(m)]
        res.append((max(s),sum(2.0**q for q in s),root))
    res.sort(key=lambda q:q[1]);print(nm,[(q[0],round(q[1]),q[2],(F[q[2]]//32,F[q[2]]%32)) for q in res[:6]],'worst',res[-1][:2])
