// nested-set bounds along the elimination tree. usage: nest dom struct tlpiece tlset threads potfile [firstsets]
#include "bb3.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include "mod.inc"
typedef std::map<int,D> Vec; struct Cut { Vec a; D b; };
static Mod m; static int look=1, dcv=getenv("DC")?atoi(getenv("DC")):0, levwv=getenv("LW")?atoi(getenv("LW")):0; static double secs(){ static auto T=std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now()-T).count(); }
static Win build(const Vec&c, const std::vector<const Cut*>&cuts, const std::vector<char>*ii=nullptr){ Win W; std::vector<int> pos(m.n,-1); for(auto&e:c){ int j=e.first; if(m.l[j]==m.u[j]) W.c0+=e.second*m.l[j]; else { pos[j]=W.n++; W.col.push_back(j); W.c.push_back(e.second); W.l.push_back(m.l[j]); W.u.push_back(m.u[j]); if(ii) W.ci.push_back(!(*ii)[j]); } }
  W.rs.push_back(0); auto addr=[&](auto&a,D b,int id,D s){ D lo=0; int in=0; for(auto&q:a){ int j=q.first; D x=q.second; if(pos[j]<0) b-=std::max(x*m.l[j],x*m.u[j]); else lo+=std::min(x*m.l[j],x*m.u[j]),in++; } if(!in||lo>=b-1e-9) return; for(auto&q:a) if(pos[q.first]>=0) W.ri.push_back(pos[q.first]),W.rv.push_back(q.second*s); W.rs.push_back(W.ri.size()); W.b.push_back(b*s); W.rid.push_back(id); };
  std::vector<char> seen(m.R,0); for(int j:W.col) for(int i:m.cr[j]) if(!seen[i]) seen[i]=1,addr(m.row[i],m.b[i],i,1.); int q=0; for(auto*c2:cuts){ D mx=0; for(auto&e:c2->a) mx=std::max(mx,std::fabs(e.second)); addr(c2->a,c2->b,-1-q++,0.2/mx);} return W; }
static D dot(const std::vector<D>&a,const std::vector<D>&b){ D z=0; for(size_t i=0;i<a.size();i++) z+=a[i]*b[i]; return z; }
// two-window (or K-window) proximal bundle; costs updated in place; returns best bound, optimum gain
static D bundle(std::vector<Vec>&co,const std::vector<std::vector<char>>&ii,int maxit,D tl,D tlo,std::string&info,bool&ok){ int K=co.size(); std::vector<Win> W; for(size_t k=0;k<co.size();k++) W.push_back(build(co[k],{},&ii[k])); std::vector<int> cnt(m.n,0); for(auto&w:W) for(int j:w.col) cnt[j]++; D tp=1e-3; double t0=secs();
  std::vector<std::vector<std::vector<D>>> P(K); std::vector<std::vector<D>> la(K),ch(K),cn(K),xb(K); std::vector<D> val(K); std::vector<std::vector<int>> pool(K); long nodes=0; ok=true;
  for(int k=0;k<K;k++){ ch[k]=W[k].c; bool ib=true; std::vector<D> p; for(int j=0;j<W[k].n;j++){ D x=m.inc[W[k].col[j]]; p.push_back(x); ib&=x>=W[k].l[j]&&x<=W[k].u[j]; } if(ib) P[k].push_back(p),la[k].push_back(1.); }
  auto oracle=[&]{ D L=0; for(int k=0;k<K;k++){ Win&w=W[k]; BB b(w); b.tl=tlo; b.eps=0.02; b.sbk=4; for(int i:pool[k]) b.pool.push_back(i),b.inpool[i]=1; D bv=INFD; int bi=-1; for(size_t i=0;i<P[k].size();i++){ D z=dot(w.c,P[k][i])+w.c0; if(z<bv) bv=z,bi=i; } if(bi>=0) b.best=P[k][bi],b.cut=bv-b.eps; std::vector<std::vector<D>> nw; b.onsol=[&](const std::vector<D>&x,D){ nw.push_back(x); }; D r=b.run(); nodes+=b.nodes; if(b.stop||b.incomplete) ok=false; val[k]=r; L+=r; for(size_t i=nw.size()>6?nw.size()-6:0;i<nw.size();i++) P[k].push_back(nw[i]),la[k].push_back(0.); pool[k]=b.pool; if(pool[k].size()>200) pool[k].resize(200); }
    for(int k=0;k<K;k++){ D s=0; for(D q:la[k]) s+=q; if(s<=0&&!P[k].empty()) la[k].back()=1.; else if(s>0) for(D&q:la[k]) q/=s; } return L; };
  D cur=oracle(),first=cur; int it=1; for(;it<=maxit&&secs()-t0<tl;it++){ std::vector<D> av(m.n,0.); for(int k=0;k<K;k++){ xb[k].assign(W[k].n,0.); for(size_t i=0;i<P[k].size();i++) if(la[k][i]>0) for(int j=0;j<W[k].n;j++) xb[k][j]+=la[k][i]*P[k][i][j]; for(int j=0;j<W[k].n;j++) av[W[k].col[j]]+=xb[k][j]/cnt[W[k].col[j]]; }
    for(int sw=0;sw<20000;sw++){ D gq=0; for(int k=0;k<K;k++){ int n=W[k].n; cn[k].resize(n); for(int j=0;j<n;j++) cn[k][j]=ch[k][j]+tp*(xb[k][j]-av[W[k].col[j]]); int lo=0,hi=-1; D zl=1e300,zh=-1e300; for(size_t i=0;i<P[k].size();i++){ D z=dot(cn[k],P[k][i]); if(z<zl) zl=z,lo=i; if(la[k][i]>1e-12&&z>zh) zh=z,hi=i; }
        if(hi<0||lo==hi||zh-zl<1e-6) continue; gq+=(zh-zl)*la[k][hi]; D q=0; for(int j=0;j<n;j++){ D e=P[k][lo][j]-P[k][hi][j]; q+=e*e*(1-1./cnt[W[k].col[j]]); } D s=std::min(la[k][hi],q>0?(zh-zl)/(tp*q):1e9); la[k][lo]+=s; la[k][hi]-=s; for(int j=0;j<n;j++){ D e=s*(P[k][lo][j]-P[k][hi][j]); xb[k][j]+=e; av[W[k].col[j]]+=e/cnt[W[k].col[j]]; } } if(gq<0.005) break; }
    D md=0,nn=0; for(int k=0;k<K;k++){ D z=1e300; for(int j=0;j<W[k].n;j++){ D e=xb[k][j]-av[W[k].col[j]]; nn+=e*e; cn[k][j]=ch[k][j]+tp*e; } for(auto&p:P[k]) z=std::min(z,dot(cn[k],p)); md+=z+W[k].c0; W[k].c=cn[k]; }
    D L=oracle(),pr=md-cur; bool ser=L-cur>0.1*pr; if(ser){ cur=L; ch=cn; if(L>md-0.5*pr) tp*=1.6; } else if(L<cur-pr) tp*=0.6;
    if(getenv("TR")) printf("   it %d cur %.3f L %.3f md %.3f nn %.1f tp %.2g pats %zu %zu vals %.3f %.3f\n",it,cur,L,md,std::sqrt(nn),tp,P[0].size(),P[1].size(),val[0],val[1]);
    for(int k=0;k<K;k++) if(P[k].size()>100) for(size_t i=1;i<P[k].size()&&P[k].size()>70;) if(la[k][i]<=1e-12) P[k].erase(P[k].begin()+i),la[k].erase(la[k].begin()+i); else i++;
    if(pr<0.05) { if(nn<1) break; tp*=3; } }
  for(int k=0;k<K;k++) for(int j=0;j<W[k].n;j++) co[k][W[k].col[j]]=ch[k][j]; char h[160]; snprintf(h,160,"%.3f->%.3f (+%.3f) it %d nodes %ld time %.1f%s",first,cur,cur-first,it,nodes,secs()-t0,ok?"":" INEXACT"); info=h; return cur; }
struct Set { int par; std::vector<int> mem,Q,Hs,Hp,IS,IP,own,core,ch; Vec c; std::vector<char> ii; std::vector<std::pair<std::vector<int>,std::vector<int>>> pc; Cut cut; bool ok=false; };
int main(int argc,char**v){ m=readmod("model.txt"); if(std::string(v[1])!="-"){FILE*g=fopen(v[1],"r"); for(int j=0;j<m.n;j++) if(fscanf(g,"%lf %lf",&m.l[j],&m.u[j])!=2) return 1; fclose(g);} secs();
  D tlp=atof(v[3]),tls=atof(v[4]); int th=atoi(v[5]); int maxs=argc>7?atoi(v[7]):1<<30; look=argc>8?atoi(v[8]):1; FILE*f=fopen(v[2],"r"); int G,ms; if(fscanf(f,"%d %d",&ms,&G)!=2) return 1; std::vector<Set> S(G);
  auto ri=[&](std::vector<int>&x){ int k,j; fscanf(f,"%d",&k); x.clear(); while(k--) fscanf(f,"%d",&j),x.push_back(j); };
  std::vector<int> F(ms),near(m.n),sig(m.R); std::vector<std::vector<int>> sup(ms); for(int k=0;k<ms;k++) fscanf(f,"%d",&F[k]),ri(sup[k]); for(int&x:near) fscanf(f,"%d",&x); for(int&x:sig) fscanf(f,"%d",&x);
  for(int k=0;k<G;k++){ char t; int id; if(fscanf(f," %c %d %d",&t,&id,&S[k].par)!=3) return 1; Set&s=S[k]; ri(s.mem); ri(s.Q); ri(s.Hs); ri(s.Hp); ri(s.IS); ri(s.IP); int q; fscanf(f,"%d",&q); while(q--){ std::vector<int> a,b; ri(a); ri(b); s.pc.push_back({a,b}); } if(s.par>=0) S[s.par].ch.push_back(k); for(int j=0;j<m.n;j++) for(int x:s.mem) if(near[j]==x) s.own.push_back(j); for(int x:s.mem) s.core.push_back(F[x]); } fclose(f);
  D UB=0; for(int j=0;j<m.n;j++) UB+=m.c[j]*m.inc[j]; int lim=std::min(G,maxs);
  auto flag=[&](const std::vector<int>&a){ std::vector<char> r(ms,0); for(int x:a) r[x]=1; return r; };
  auto csup=[&](const std::vector<char>&a){ std::vector<char> r(m.n,0); for(int k=0;k<ms;k++) if(a[k]) for(int j:sup[k]) r[j]=1; return r; };
  auto intf=[&](const std::vector<char>&a){ std::vector<char> r(m.n,0); for(int j=0;j<m.n;j++) r[j]=a[near[j]]; return r; };
  bool have=false; { FILE*g=fopen(v[6],"r"); if(g){ have=true; int k,j; D x; while(fscanf(g,"%d %d %lf",&k,&j,&x)==3) S[k].c[j]=x; fclose(g); puts("costs read"); } }
  for(auto&s:S) s.ii=intf(flag(s.IS));
  if(!have){ for(int j=0;j<m.n;j++) S[G-1].c[j]=m.c[j]; std::vector<int> layer={G-1}; double gs=0;
    while(!layer.empty()){ std::atomic<int> nx(0); std::mutex mu; std::vector<std::thread> ts; std::vector<int> nl; for(int p:layer) for(int q:S[p].ch) nl.push_back(q);
      for(int t=0;t<th;t++) ts.emplace_back([&]{ for(int q0;(q0=nx++)<(int)layer.size();){ int p=layer[q0]; Vec cur=S[p].c; std::vector<int> cs=S[p].ch; std::sort(cs.begin(),cs.end(),[&](int a,int b){ return S[a].Q.size()>S[b].Q.size(); });
          for(int c:cs){ Win W=build(cur,{}); BB b(W); Node N; b.root(N); int st0=b.lp(N,true); if(st0) printf("cost LP of %d: status %d z %.4f dual %.4f\n",p,st0,N.z,b.wdual(N)); std::vector<std::pair<int,D>> y; std::vector<D> rc(m.n,0); for(int j=0;j<W.n;j++){ int k=N.nb[j]; if(k>=W.n) { if(N.d[j]>1e-9) y.push_back({W.rid[k-W.n],N.d[j]}); } else rc[W.col[k]]=N.d[j]; }
            for(auto&e:cur) if(m.l[e.first]==m.u[e.first]) rc[e.first]=0; Set&s=S[c]; auto fQ=flag(s.Q),fHs=flag(s.Hs),fHp=flag(s.Hp); std::vector<char> fS(ms),fP(ms); for(int k=0;k<ms;k++) fS[k]=fQ[k]||fHs[k],fP[k]=!fQ[k]||fHp[k]; auto cS=csup(fS),cP=csup(fP);
            auto costof=[&](const std::vector<char>&A,const std::vector<char>&B,const std::vector<char>&cA,const std::vector<char>&cB,bool sd){ Vec r; for(int j=0;j<m.n;j++) if(cA[j]&&cur.count(j)) r[j]=rc[j]*(cB[j]?((fQ[near[j]]!=0)==sd?1.:0.):1.); for(auto&e:y){ int k=sig[e.first]; if(!A[k]) continue; D om=B[k]?((fQ[k]!=0)==sd?1.:0.):1.; for(auto&q:m.row[e.first]) if(r.count(q.first)) r[q.first]+=om*e.second*q.second; } return r; };
            s.c=costof(fS,fP,cS,cP,true); for(auto&e:s.c) if(!cP[e.first]) e.second=cur[e.first]; auto iS=intf(flag(s.IS)),iP=intf(flag(s.IP));
            for(auto&pc:s.pc){ auto fL=flag(pc.first),fR=flag(pc.second); auto cL=csup(fL),cR=csup(fR); for(int j=0;j<m.n;j++) cL[j]&=cS[j],cR[j]&=cP[j]; Vec a=costof(fL,fR,cL,cR,true),bb=costof(fR,fL,cR,cL,false); auto a0=a; std::vector<Vec> co={a,bb}; std::string inf; bool ok; bundle(co,{iS,iP},40,tlp,tlp/8,inf,ok); for(auto&e:co[0]) if(s.c.count(e.first)&&a0.count(e.first)&&bb.count(e.first)) s.c[e.first]+=e.second-a0[e.first]; std::lock_guard<std::mutex> gd(mu); printf("cut %d in %d cols %zu %zu %s\n",c,p,a.size(),bb.size(),inf.c_str()); fflush(stdout); }
            for(auto&e:s.c) cur[e.first]-=e.second; } } });
      for(auto&t:ts) t.join(); layer=nl; }
    FILE*g=fopen(v[6],"w"); for(int k=0;k<G;k++) for(auto&e:S[k].c) fprintf(g,"%d %d %.17g\n",k,e.first,e.second); fclose(g); printf("costs done %.0fs\n",secs()); }
  std::vector<int> dep(G,0); std::vector<int> left(G); std::vector<int> ready; std::mutex mu; std::condition_variable cv; int done=0; for(int k=0;k<lim;k++){ left[k]=S[k].ch.size(); if(!left[k]) ready.push_back(k); }
  auto solve=[&](int a){ Set&s=S[a]; std::vector<int> mem,d; std::function<void(int,int)> rec=[&](int k,int dd){ mem.push_back(k); d.push_back(dd); for(int q:S[k].ch) rec(q,dd+1); }; rec(a,0); int md=0; for(int x:d) md=std::max(md,x); double t0=secs();
    std::vector<int> glev(m.n,1<<20); for(size_t q=0;q<mem.size();q++) for(int j:S[mem[q]].own) glev[j]=d[q]; for(int&x:glev) if(x==1<<20) x=0;
    int np=std::max(1,md-dcv+1); std::vector<Win> W(np); std::vector<char> in(m.n,0); std::vector<std::vector<int>> pos(np,std::vector<int>(m.n,-1));
    for(int p=0;p<np;p++){ int K=p+1+dcv; bool last=p==np-1; Vec w=s.c; D c0=0; for(size_t q=0;q<mem.size();q++) if(d[q]==K){ c0+=S[mem[q]].cut.b; for(auto&e:S[mem[q]].cut.a) w[e.first]-=e.second; } if(last) for(auto&e:s.c) in[e.first]=1;
      for(auto&e:w) if(std::fabs(e.second)>1e-9) in[e.first]=1; for(size_t q=0;q<mem.size();q++) if(d[q]<K) for(int x:S[mem[q]].mem) for(int j:sup[x]) if(s.c.count(j)) in[j]=1; Vec w2; for(auto&e:w) if(in[e.first]) w2[e.first]=e.second; W[p]=build(w2,{},&s.ii); W[p].c0+=c0; for(int j=0;j<W[p].n;j++) pos[p][W[p].col[j]]=j; }
    std::vector<std::vector<int>> pool(np); std::vector<int> L0; D bestv=INFD,incv; { Win&w=W[np-1]; D z=w.c0; bool ib=true; for(int j=0;j<w.n;j++){ D x=m.inc[w.col[j]]; z+=w.c[j]*x; ib&=x>=w.l[j]&&x<=w.u[j]; } incv=z; if(ib) bestv=z; }
    D root; { BB b(W[0]); Node N; b.root(N); b.lp(N,true); root=b.wdual(N); pool[0]=b.pool; }
    D sum=0; for(int q:s.ch) sum+=S[q].cut.b; long nodes=0,tr2=0,nf=0; D lb=root; bool fin=false,st=false; D step=2; std::string tr; std::vector<long> pn(np,0);
    while(!fin){ D shared=std::min(root+step,bestv-0.01),tg=shared; std::vector<BB*> B(np); for(int p=np-1;p>=0;p--){ BB*b=new BB(W[p],&shared); B[p]=b; b->eps=0.01; b->sbk=4; b->stage=p; b->levw=levwv; b->lev.resize(W[p].n); for(int j=0;j<W[p].n;j++) b->lev[j]=glev[W[p].col[j]]; b->tl=tls-(secs()-t0); for(int i:pool[p]) b->pool.push_back(i),b->inpool[i]=1; if(p+1<np){ b->nxt=B[p+1]; for(int j=0;j<W[p].n;j++) b->tonxt.push_back(pos[p+1][W[p].col[j]]); } }
      D r=B[0]->run(); st=B[0]->stop||B[0]->incomplete; long nn=0; for(int p=0;p<np;p++) nn+=B[p]->nodes,pn[p]+=B[p]->nodes,tr2+=B[p]->trans,nf+=B[p]->numfail; nodes+=nn; lb=std::max(lb,r); char h[60]; snprintf(h,60," %.1f:%ld",tg-root,nn); tr+=h; bool found=!B[np-1]->best.empty(); for(int p=0;p<np;p++){ if(B[p]->pool.size()<300) pool[p]=B[p]->pool; } if(st) tr+=B[0]->stop?" TIME":" NUM"; for(auto*b:B) delete b; if(st) break; if(found||tg>=bestv-0.011) fin=true; step*=1.5; }
    s.cut.a=s.c; s.cut.b=lb-1e-6; s.ok=!st; std::string ps; for(long x:pn) ps+=" "+std::to_string(x); std::lock_guard<std::mutex> gd(mu); printf("%.0fs set %d (sets %zu) cols %d rows %d root-gain %.3f total-gain %.3f inc-excess %.3f nodes %ld nf %ld time %.1f |%s | stages%s\n",secs(),a,mem.size(),W[np-1].n,W[np-1].R(),lb-root,lb-sum,incv-lb,nodes,nf,secs()-t0,tr.c_str(),ps.c_str()); if(s.par<0) printf("ROOT bound %.4f gap %.4f\n",lb,UB-lb); fflush(stdout); };
  std::vector<std::thread> ts; for(int t=0;t<th;t++) ts.emplace_back([&]{ for(;;){ int k; { std::unique_lock<std::mutex> lk(mu); cv.wait(lk,[&]{ return !ready.empty()||done>=lim; }); if(ready.empty()) return; k=ready.back(); ready.pop_back(); } solve(k); { std::lock_guard<std::mutex> lk(mu); done++; int p=S[k].par; if(p>=0&&p<lim&&--left[p]==0) ready.push_back(p); } cv.notify_all(); } });
  for(auto&t:ts) t.join(); }
