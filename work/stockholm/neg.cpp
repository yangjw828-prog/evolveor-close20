// negative cycle detection for one commodity with tolls t (integers, scaled); forward cost l+t, backward used arc -(l'+t)
#include <vector>
#include <cstring>
using namespace std; typedef long long ll;
static int n,m,K; static vector<int> U,H; static vector<ll> Lf,Lb;
extern "C" void ninit(int n_,int m_,int K_,const int*u,const int*h,const ll*l,const ll*lb){n=n_;m=m_;K=K_;U.assign(u,u+m);H.assign(h,h+m);Lf.assign(l,l+m);Lb.assign(lb,lb+(ll)K*m);}
// writes cycles as: len, code... (code = 2*a+dir)
extern "C" int neg(int k,const ll*t,ll tol,int*out,int cap){
 vector<ll> d(n,0); vector<int> pa(n,-1); const ll*B=&Lb[(ll)k*m]; int cnt=0,pos=0; vector<char> usedn(n,0);
 vector<int> dn,sn; 
 for(int it=0;it<n+2;it++){ bool ch=false;
  for(int a=0;a<m;a++){ ll c=Lf[a]+t[a]; if(d[U[a]]+c<d[H[a]]){d[H[a]]=d[U[a]]+c;pa[H[a]]=2*a+1;ch=true;}
   if(B[a]>-(1LL<<50)){ ll b=B[a]+t[a]; if(d[H[a]]-b<d[U[a]]-0){ d[U[a]]=d[H[a]]-b; pa[U[a]]=2*a; ch=true;} } }
  if(!ch)return cnt;
  // look for cycles in predecessor graph
  vector<int> st(n,0); int cyc=0;
  for(int s=0;s<n;s++) if(!st[s]){ int v=s; while(v>=0&&!st[v]){st[v]=s+1; int p=pa[v]; v = p<0?-1:((p&1)?U[p>>1]:H[p>>1]);}
    if(v>=0&&st[v]==s+1){ // cycle through v
      vector<int> c; ll tot=0; int x=v; do{int p=pa[x]; c.push_back(p); if(p&1){tot+=Lf[p>>1]+t[p>>1]; x=U[p>>1];} else {tot-=B[p>>1]+t[p>>1]; x=H[p>>1];}}while(x!=v);
      if(tot<-tol){ if(pos+(int)c.size()+1>cap)return cnt; out[pos++]=c.size(); for(int q:c)out[pos++]=q; cnt++; } cyc++; } }
  if(cyc)return cnt; }
 return cnt;}
