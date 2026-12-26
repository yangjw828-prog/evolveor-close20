import pickle,numpy as np,scipy.sparse as sp,sys
sys.path.insert(0,'/home/claude/wt/supportcase39/work/supportcase39');sys.path.insert(0,'/home/claude/wt/supportcase39/tools')
import prep
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'))
I=[i for i,r in enumerate(rows) for _ in r];J=[q[0] for r in rows for q in r];V=[q[1] for r in rows for q in r]
A=sp.csr_matrix((V,(I,J)),shape=(len(rows),1024));A.sort_indices()
xl,y,rc,z=prep.rootlp(A,b,c);print('LP',z,'UB',c@x)
T=np.flatnonzero(y);F=np.flatnonzero(abs(xl-xl.round())>1e-6);print(len(T),len(F))
pickle.dump((xl,y,rc,T,F),open('/tmp/sc39lp.pkl','wb'))
B=abs(A);cen=[((B[i].indices//32)@B[i].data/B[i].sum(),(B[i].indices%32)@B[i].data/B[i].sum()) for i in T]
g=np.full((64,64),'.')
for r,cc in cen:
    g[int(round(2*r)),int(round(2*cc))]='#' if g[int(round(2*r)),int(round(2*cc))]=='.' else '@'
print('\n'.join(''.join(r) for r in g))
print('fractional cols map');h=np.full(1024,'.');h[F]='F';h[(xl>254.5)&(h!='F')]='1';print('\n'.join(''.join(r) for r in h.reshape(32,32)))
print('row index sample',[(int(i),round(c0*4,1),round(c1*4,1)) for i,(c0,c1) in list(zip(T,cen))[:12]])
print('rc quantiles',np.quantile(abs(rc[abs(rc)>1e-7]),[0,.02,.05,.1,.2,.3,.5,.9]))
for i in range(5): print(len(rows[i]),[round(q[1],4) for q in rows[i]][:8],b[i])
print([len(rows[i]) for i in T[:20]], [round(max(abs(q[1]) for q in rows[i]),3) for i in T[:20]])
