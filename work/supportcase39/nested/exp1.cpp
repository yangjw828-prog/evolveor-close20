#include "/home/claude/wt/supportcase39/work/supportcase39/bb.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include "mod.inc"
struct Cut { std::vector<std::pair<int,D>> a; D b; };
static void addcut(const Mod&m, Win&w, const Cut&c){ std::vector<int> pos(m.n,-1); for(int k=0;k<w.n;k++) pos[w.col[k]]=k; D b=c.b; int in=0; D mx=0; for(auto&q:c.a) if(pos[q.first]<0) b-=std::max(q.second*m.l[q.first],q.second*m.u[q.first]); else in++,mx=std::max(mx,std::fabs(q.second)); if(!in) return; D lo=0; for(auto&q:c.a) if(pos[q.first]>=0) lo+=std::min(q.second*m.l[q.first],q.second*m.u[q.first]); if(lo>=b) return; D s=0.2/mx; for(auto&q:c.a) if(pos[q.first]>=0) w.ri.push_back(pos[q.first]),w.rv.push_back(q.second*s); w.rs.push_back(w.ri.size()); w.b.push_back(b*s); w.rid.push_back(-1); }
int main(int argc,char**v){ Mod m=readmod("model.txt"); D tl=atof(v[1]); // args: tl domfile lagfile pairs...
  if(std::string(v[2])!="-"){FILE*g=fopen(v[2],"r"); for(int j=0;j<m.n;j++) if(fscanf(g,"%lf %lf",&m.l[j],&m.u[j])!=2) return 1; fclose(g);} 
  FILE*f=fopen(v[3],"r"); int K; char line[256]; fgets(line,256,f); K=atoi(line); std::vector<std::vector<int>> cs(K); std::vector<std::vector<D>> co(K); for(int k=0;k<K;k++){int nv; fscanf(f,"%d",&nv); cs[k].resize(nv); co[k].resize(nv); for(int j=0;j<nv;j++) fscanf(f,"%d %lf",&cs[k][j],&co[k][j]);}
  auto solve=[&](Win&w,const char*nm,D&val){ BB b(w); b.tl=tl; b.eps=0.01; b.sbk=4; std::vector<D> p; D z=0; bool ib=true; for(int j=0;j<w.n;j++){D x=m.inc[w.col[j]]; p.push_back(x); z+=w.c[j]*x; ib&=x>=w.l[j]&&x<=w.u[j];} if(ib) b.best=p,b.cut=z-b.eps; Node N; b.root(N); {BB q(w); q.root(N); q.lp(N,true);} D r=b.run(); val=r; printf("%s n %d R %d rootLP %.3f val %.3f %s nodes %ld time %.1f\n",nm,w.n,w.R(),N.z,r,b.stop?"STOP":b.incomplete?"INC":"ok",b.nodes,std::chrono::duration<double>(std::chrono::steady_clock::now()-b.t0).count()); fflush(stdout); return !b.stop&&!b.incomplete; };
  for(int q=4;q+1<argc;q+=2){ int A=atoi(v[q]),B=atoi(v[q+1]); Win a=mkwin(m,cs[A],co[A]),b=mkwin(m,cs[B],co[B]); D va,vb,vc; bool oa=solve(a,"A",va),ob=solve(b,"B",vb); std::map<int,D> cc; for(size_t j=0;j<cs[A].size();j++) cc[cs[A][j]]+=co[A][j]; for(size_t j=0;j<cs[B].size();j++) cc[cs[B][j]]+=co[B][j]; std::vector<int> ucol; std::vector<D> uco; int ov=cs[A].size()+cs[B].size()-cc.size(); for(auto&e:cc) ucol.push_back(e.first),uco.push_back(e.second);
    printf("merge %d+%d overlap %d sum %.3f\n",A,B,ov,va+vb); Win u=mkwin(m,ucol,uco); solve(u,"U plain",vc); Cut ca,cb; for(size_t j=0;j<cs[A].size();j++) ca.a.push_back({cs[A][j],co[A][j]}); ca.b=va; for(size_t j=0;j<cs[B].size();j++) cb.a.push_back({cs[B][j],co[B][j]}); cb.b=vb; addcut(m,u,ca); addcut(m,u,cb); solve(u,"U cuts ",vc); }
}
