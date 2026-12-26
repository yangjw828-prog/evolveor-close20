import pickle,numpy as np,networkx as nx
from networkx.algorithms.approximation import treewidth_min_fill_in as tw
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'));Fs=set(F)
for th in (0,0.005,0.01,0.02,0.04):
    G=nx.Graph();G.add_nodes_from(F)
    for i in T:
        r=[j for j,a in rows[i] if j in Fs and abs(a)>th]
        for a in range(len(r)):
            for q in range(a): G.add_edge(r[a],r[q])
    w,D=tw(G);cc=[len(q) for q in nx.connected_components(G)];print(th,'comps',sorted(cc)[::-1][:12],'treewidth',w,'bags',len(D),'avgdeg',2*G.number_of_edges()/131)
# reduced cost of nonbasics: how many columns cheap
nb=[j for j in range(1024) if j not in Fs];r=abs(rc[nb]);print('nonbasic cols with |rc|<1,2,3,5:',[(r<t).sum() for t in (1,2,3,5)])
print('y',np.quantile(y[T],[0,.1,.25,.5,.75,.9,1]))
