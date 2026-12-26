#include "bb2.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <atomic>
#include "mod.inc"
// usage: hier dom lagfile tlwin tlset levw [maxsets]
struct Cut { std::map<int,D> a; D b; };
int main(int argc,char**v){ Mod m=readmod("model.txt"); if(std::string(v[1])!="-"){FILE*g=fopen(v[1],"r"); for(int j=0;j<m.n;j++) if(fscanf(g,"%lf %lf",&m.l[j],&m.u[j])!=2) return 1; fclose(g);} 
  D tlw=atof(v[3]),tls=atof(v[4]); int levw=atoi(v[5]); FILE*f=fopen(v[2],"r"); int K; char line[256]; if(!fgets(line,256,f)) return 1; K=atoi(line); std::vector<std::map<int,D>> w(K); std::vector<D> tot(m.n,0); std::vector<int> cnt(m.n,0);
  for(int k=0;k<K;k++){int nv; fscanf(f,"%d",&nv); for(int j=0;j<nv;j++){int a; D c; fscanf(f,"%d %lf",&a,&c); w[k][a]=c; tot[a]+=c; cnt[a]++; }} fclose(f);
  for(auto&q:w) for(auto&e:q) e.second+=(m.c[e.first]-tot[e.first])/cnt[e.first];
  std::vector<char> frac(m.n,0); {FILE*g=fopen("frac.txt","r"); int j; while(fscanf(g,"%d",&j)==1) frac[j]=1; fclose(g);} 
  auto build=[&](const std::map<int,D>&c, const std::vector<const Cut*>&cuts){ Win W; std::vector<int> pos(m.n,-1); for(auto&e:c){ int j=e.first; if(m.l[j]==m.u[j]) W.c0+=e.second*m.l[j]; else { pos[j]=W.n++; W.col.push_back(j); W.c.push_back(e.second); W.l.push_back(m.l[j]); W.u.push_back(m.u[j]); } }
    W.rs.push_back(0); auto addr=[&](auto&a,D b,int id,D s){ D lo=0; int in=0; for(auto&q:a){ int j=q.first; D x=q.second; if(pos[j]<0) b-=std::max(x*m.l[j],x*m.u[j]); else lo+=std::min(x*m.l[j],x*m.u[j]),in++; } if(!in||lo>=b-1e-9) return; for(auto&q:a) if(pos[q.first]>=0) W.ri.push_back(pos[q.first]),W.rv.push_back(q.second*s); W.rs.push_back(W.ri.size()); W.b.push_back(b*s); W.rid.push_back(id); };
    std::vector<char> seen(m.R,0); for(int j:W.col) for(int i:m.cr[j]) if(!seen[i]) seen[i]=1,addr(m.row[i],m.b[i],i,1.); int q=0; for(auto*c2:cuts){ D mx=0; for(auto&e:c2->a) mx=std::max(mx,std::fabs(e.second)); addr(c2->a,c2->b,-1-q++,0.2/mx);} return W; };
  D UB=0; for(int j=0;j<m.n;j++) UB+=m.c[j]*m.inc[j]; D rest=0; for(int j=0;j<m.n;j++) if(!cnt[j]) rest+=std::min(m.c[j]*m.l[j],m.c[j]*m.u[j]);
  // window values
  std::vector<D> val(K); std::vector<char> st(K); { std::atomic<int> nx(0); std::vector<std::thread> ts; for(int t=0;t<2;t++) ts.emplace_back([&]{ for(int k;(k=nx++)<K;){ Win W=build(w[k],{}); BB b(W); b.tl=tlw; b.eps=0.01; b.sbk=4; std::vector<D> p; D z=W.c0; bool ib=true; for(int j=0;j<W.n;j++){D x=m.inc[W.col[j]]; p.push_back(x); z+=W.c[j]*x; ib&=x>=W.l[j]&&x<=W.u[j];} if(ib) b.best=p,b.cut=z-b.eps; val[k]=b.run(); st[k]=b.stop||b.incomplete; } }); for(auto&t:ts) t.join(); }
  D sum=rest; int us=0; for(int k=0;k<K;k++) sum+=val[k],us+=st[k]; printf("windows %d unsolved %d gap %.3f\n",K,us,UB-sum);
  // window graph and DFS tree
  std::vector<std::vector<D>> ov(K,std::vector<D>(K,0)); for(int a=0;a<K;a++) for(int b=0;b<K;b++) if(a!=b) for(auto&e:w[a]) if(w[b].count(e.first)) ov[a][b]+=frac[e.first]?1:0.001;
  std::vector<int> vis(K,0),par(K,-1),post; std::vector<std::vector<int>> ch(K); std::vector<int> roots;
  std::function<void(int)> dfs=[&](int a){ vis[a]=1; std::vector<std::pair<D,int>> o; for(int b=0;b<K;b++) if(ov[a][b]>=1) o.push_back({-ov[a][b],b}); std::sort(o.begin(),o.end()); for(auto&q:o) if(!vis[q.second]) par[q.second]=a,ch[a].push_back(q.second),dfs(q.second); post.push_back(a); };
  for(;;){ int bst=-1; int bd=1<<30; for(int a=0;a<K;a++) if(!vis[a]){ int d=0; for(int b=0;b<K;b++) d+=ov[a][b]>=1; if(d<bd) bd=d,bst=a; } if(bst<0) break; roots.push_back(bst); dfs(bst); }
  printf("roots %zu; tree:",roots.size()); for(int a:post) printf(" %d(%d)",a,par[a]); puts("");
  std::vector<Cut> S(K); std::vector<std::vector<int>> mem(K); D gainsum=0; int cntsets=0,maxs=argc>6?atoi(v[6]):1000;
  for(int a:post){ Cut&c=S[a]; c.a=w[a]; D base=val[a]; mem[a]={a}; std::vector<const Cut*> cuts; for(int q:ch[a]) { base+=S[q].b; for(auto&e:S[q].a) c.a[e.first]+=e.second; mem[a].insert(mem[a].end(),mem[q].begin(),mem[q].end()); } if(ch[a].empty()){ c.b=val[a]; continue; }
    if(++cntsets>maxs) break; std::vector<int> depth(K,0); for(int q:mem[a]){ int d=0; for(int r=q;r!=a;r=par[r]) d++; depth[q]=d; if(q!=a) cuts.push_back(&S[q]); } std::vector<Cut> single; for(int q:mem[a]) single.push_back({w[q],val[q]}); for(auto&s:single) cuts.push_back(&s);
    Win W=build(c.a,cuts); std::vector<int> lev(W.n,1<<20); for(int j=0;j<W.n;j++) for(int q:mem[a]) if(w[q].count(W.col[j])) lev[j]=std::min(lev[j],depth[q]);
    D z=W.c0; bool ib=true; std::vector<D> p; for(int j=0;j<W.n;j++){D x=m.inc[W.col[j]]; p.push_back(x); z+=W.c[j]*x; ib&=x>=W.l[j]&&x<=W.u[j];} long nodes=0; D lb=base; auto T0=std::chrono::steady_clock::now(); auto el=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-T0).count();}; bool done=false; D step=1.5; D bestv=ib?z:INFD; std::string tr;
    while(!done){ BB b(W); b.eps=0.01; b.sbk=4; b.lev=lev; b.levw=levw; b.tl=tls-el(); D tg=std::min(base+step,bestv-0.01); b.cut=tg; D r=b.run(); nodes+=b.nodes; if(b.stop||b.incomplete){ lb=std::max(lb,r); tr+=" STOP"; break; } lb=std::max(lb,r); char h[40]; snprintf(h,40," %.1f:%ld",step,b.nodes); tr+=h; if(!b.best.empty()||tg>=bestv-0.011) done=true; step*=1.5; }
    c.b=lb; gainsum+=lb-base; printf("set %d size %zu cols %d rows %d base %.3f gain %.3f incexc %.3f nodes %ld time %.1f |%s\n",a,mem[a].size(),W.n,W.R(),base,lb-base,ib?z-base:-1.,nodes,el(),tr.c_str()); fflush(stdout); }
  printf("gap now %.3f\n",UB-sum-gainsum);
}
