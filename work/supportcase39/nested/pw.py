import pickle,numpy as np,scipy.sparse as sp,sys
sys.path.insert(0,'/home/claude/wt/supportcase39/work/supportcase39');sys.path.insert(0,'/home/claude/wt/supportcase39/tools')
import prep
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
I=[i for i,r in enumerate(rows) for _ in r];J=[q[0] for r in rows for q in r];V=[q[1] for r in rows for q in r]
A=sp.csr_matrix((V,(I,J)),shape=(len(rows),1024));A.sort_indices()
cap,ethr,beta,out=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
I,cl,ext=prep.clusters(A,xl,y,cap,ethr);print(len(cl),[len(k) for k in cl],[len(e) for e in ext]);prep.windows(A,y,rc,I,cl,ext,beta,out)
