// Single-commodity cycle separation. Find closed walks with negative length (used arcs may be walked backwards)
// whose set of forward arcs has small total weight.
#include <vector>
#include <queue>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <set>
using namespace std; typedef long long ll;
struct Arc{int u,h; ll l;}; static int n,m,K; static vector<Arc> A; static vector<vector<ll>> B; // B[k][a] = l' or -1
struct Out{int to; int a; int dir;}; static vector<vector<vector<Out>>> G;
extern "C" void init(int n_,int m_,int K_,const int*u,const int*h,const ll*l,const ll*lb){n=n_;m=m_;K=K_;A.resize(m);
 for(int a=0;a<m;a++)A[a]={u[a],h[a],l[a]}; B.assign(K,vector<ll>(m)); G.assign(K,vector<vector<Out>>(n));
 for(int k=0;k<K;k++)for(int a=0;a<m;a++){B[k][a]=lb[k*m+a]; G[k][A[a].u].push_back({A[a].h,a,1}); if(B[k][a]>-(1LL<<50))G[k][A[a].h].push_back({A[a].u,a,0});}}
struct Lab{float w; ll c; int v; int par; int a; int dir; bool dead;};
// labels ordered by weight; cost dominance. start arc a0 (u->h): search h -> u with total cost < -l.
// pot: K*n potentials (any), used only for the ordering inside equal weights; returns number of cycles written
extern "C" int sep(int k,int a0,const double*w,const int*allow,double thr,int maxcyc,const ll*pot,int*out,int cap,int maxlab){
 vector<Lab> L; vector<vector<int>> F(n); int s=A[a0].h,t=A[a0].u; const ll*p=pot+(ll)k*n; int pos=0,cnt=0;
 typedef pair<pair<double,ll>,int> Q; priority_queue<Q,vector<Q>,greater<Q>> q;
 double w0=w[a0]; if(w0>=thr)return 0;
 auto add=[&](double nw,ll nc,int v,int par,int a,int dir){ // dominance
  auto&f=F[v]; for(int i:f){if(!L[i].dead&&L[i].w<=nw+1e-7&&L[i].c<=nc)return;}
  size_t o=0; for(size_t i=0;i<f.size();i++){if(L[f[i]].w>=nw-1e-7&&L[f[i]].c>=nc)L[f[i]].dead=true; else f[o++]=f[i];} f.resize(o);
  L.push_back({(float)nw,nc,v,par,a,dir,false}); f.push_back(L.size()-1); q.push({{nw,nc-p[v]},(int)L.size()-1});};
 add(w0,A[a0].l,s,-1,a0,1);
 while(!q.empty()&&(int)L.size()<maxlab){int i=q.top().second;q.pop(); if(L[i].dead)continue; Lab x=L[i];
  if(x.v==t&&x.c<0){ // cycle
   int save=pos++; int c=0; for(int j=i;j>=0;j=L[j].par){ if(pos+1>=cap)return cnt; out[pos++]=L[j].a*2+L[j].dir;c++;} out[save]=c; cnt++; if(cnt>=maxcyc)return cnt; continue;}
  for(auto&o:G[k][x.v]){ if(o.dir){ if(!allow[o.a])continue; double nw=x.w+w[o.a]; if(nw>=thr)continue; // avoid immediate reversal
     if(x.a==o.a&&!x.dir)continue; add(nw,x.c+A[o.a].l,o.to,i,o.a,1);}
   else { if(x.a==o.a&&x.dir)continue; add(x.w,x.c-B[k][o.a],o.to,i,o.a,0);} } }
 return cnt;}
