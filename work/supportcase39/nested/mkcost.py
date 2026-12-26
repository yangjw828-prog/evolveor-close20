# usage: mkcost.py tree pot beta thr  -> child costs from root LP duals: full rows of the subtree + share beta of coupled rows of the parent problem
import pickle,sys,numpy as np
c,b,rows,x=pickle.load(open('/tmp/sc39m.pkl','rb'));xl,y,rc,T,F=pickle.load(open('/tmp/sc39lp.pkl','rb'))
L=[l.split() for l in open(sys.argv[1])];beta,thr=float(sys.argv[3]),float(sys.argv[4]);beta2=float(sys.argv[5]) if len(sys.argv)>5 else 1.;m,N=map(int,L[0]);F=[int(l[0]) for l in L[1:m+1]];p=m+1;sig=list(map(int,L[p]));t=list(map(int,L[p+1]));rn={t[1+2*k]:t[2+2*k] for k in range(t[0])};p+=2
nodes=[]
for k in range(N):
    par=int(L[p][2]);q=[list(map(int,L[p+1+u]))[1:] for u in range(4)];p+=5+(4 if par>=0 else 0);nodes.append((par,*q))
desc=[{k} for k in range(N)]
for k in range(N):
    if nodes[k][0]>=0:desc[nodes[k][0]]|=desc[k]
Fs=set(F);out=open(sys.argv[2],'w')
def add(d,i,w):
    for j,a in rows[i]:d[j]=d.get(j,0)+w*y[i]*a
# share[k][i]: part of row i's cost that belongs to node k's problem
share=[None]*N;ch=[[q for q in range(N) if nodes[q][0]==k] for k in range(N)]
share[N-1]={i:1. for i in rn};Cols=[set(q[3])|set(q[4]) for q in nodes]
wt={}
for k in range(N):
    Ss=set(nodes[k][3])&Fs
    for i in rn:
        if rn[i] not in desc[k]:
            w=sum(abs(a) for j,a in rows[i] if j in Ss)/sum(abs(a) for j,a in rows[i] if j in Fs)
            if w>thr:wt[k,i]=w
# persistence: hr[k,i] = number of nested levels from k downwards on which row i is a halo row; hc likewise for columns outside E(k)
hr={};hc={};has=[set() for _ in range(N)]
for k in range(N):
    for i in rn:
        if (k,i) in wt:hr[k,i]=1+max([hr.get((q,i),0) for q in ch[k]]+[0])
    has[k]=set(nodes[k][3])
    for i in rn:
        if (k,i) in wt:has[k]|={j for j,_ in rows[i]}
    has[k]-=set(nodes[k][4])
    for j in has[k]:hc[k,j]=1+max([hc.get((q,j),0) for q in ch[k]]+[0])
alp=[None]*N;alp[N-1]={j:1. for j in range(1024)}
for p_ in reversed(range(N)):
    for k in ch[p_]:share[k]={};alp[k]={}
    for i,s in share[p_].items():
        ins=[k for k in ch[p_] if rn[i] in desc[k]];H=[(k,hr[k,i]) for k in ch[p_] if (k,i) in wt];tot=sum(h for _,h in H)
        if ins:share[ins[0]][i]=s*(1 if not H else 1-beta*0.5)
        r=s-(share[ins[0]][i] if ins else 0)
        for k,h in H:share[k][i]=r*h/(tot+1) if beta>=1 else r*beta*h/tot if beta>0 else 0
    for j,s in alp[p_].items():
        ins=[k for k in ch[p_] if j in nodes[k][4]];H=[(k,hc[k,j]) for k in ch[p_] if (k,j) in hc];tot=sum(h for _,h in H)
        if ins:alp[ins[0]][j]=s*(1 if not H else 0.5)
        r=s-(alp[ins[0]][j] if ins else 0)
        for k,h in H:alp[k][j]=r*h/(tot+1)
print('halo rows per node',[sum(rn[i] not in desc[k] for i in share[k]) for k in range(N)])
for k in range(N):
    if nodes[k][0]<0:cost={j:c[j] for j in range(1024)}
    else:
        cost={}
        for j,s in alp[k].items():cost[j]=s*rc[j] if j not in Fs else 0.
        for i,w in share[k].items():add(cost,i,w)
    for j,v in sorted(cost.items()):out.write('%d %d %.17g\n'%(k,j,v))
