// merge model in.txt out.txt maxnodes : join neighbouring tree nodes while the joined problem stays easy for direct branch and bound
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include "mod.inc"
static Mod m; typedef std::map<int, std::pair<D, int>> Reg;
static long cost(const Reg &r, long lim, D &gap) { std::vector<int> cols; std::vector<D> cc; for (auto &e : r) cols.push_back(e.first), cc.push_back(e.second.first); Win W = mkwin(m, cols, cc); for (auto &e : r) W.ci.push_back(!e.second.second); D lp; { BB b(W); Node N; b.root(N); b.lp(N, true); lp = N.z; } BB b(W); b.maxnodes = lim; b.eps = 0.005; b.sbk = 4; D z = b.run(); gap = z - lp; return b.stop ? lim * 10 : b.nodes; }
int main(int, char **v) { m = readmod(v[1]); FILE *f = fopen(v[2], "r"); int K; if (fscanf(f, "%d", &K) != 1) return 1; long N0 = atol(v[4]); std::vector<int> par(K); std::vector<Reg> r(K); for (int k = 0; k < K; k++) { int n; if (fscanf(f, "%d %d", &par[k], &n) != 2) return 1; while (n--) { int j, i; D x; if (fscanf(f, "%d %lf %d", &j, &x, &i) != 3) return 1; r[k][j] = {x, i}; } }
  std::vector<char> al(K, 1); std::vector<long> nd(K); std::vector<D> gp(K); for (int k = 0; k < K; k++) nd[k] = cost(r[k], 1000000, gp[k]); std::map<int, long> mc; std::map<int, D> mg; auto join = [&](int k) { Reg q = r[par[k]]; for (auto &e : r[k]) { auto &z = q[e.first]; z.first += e.second.first; z.second |= e.second.second; } return q; };
  for (;;) { int b = -1; long bc = N0; for (int k = 0; k < K; k++) if (al[k] && par[k] >= 0) { if (!mc.count(k)) mc[k] = cost(join(k), N0 + 1, mg[k]); long c = mc[k]; if (c <= bc) bc = c, b = k; } if (b < 0) break; int p = par[b]; r[p] = join(b); nd[p] = mc[b]; gp[p] = mg[b]; al[b] = 0; mc.erase(b); mc.erase(p); for (int k = 0; k < K; k++) if (al[k] && par[k] == b) par[k] = p; for (int k = 0; k < K; k++) if (al[k] && par[k] == p) mc.erase(k); }
  std::vector<int> id(K, -1); int c = 0; for (int k = 0; k < K; k++) if (al[k]) id[k] = c++; f = fopen(v[3], "w"); fprintf(f, "%d\n", c); for (int k = 0; k < K; k++) if (al[k]) { printf("block %d par %d cols %zu nodes %ld LPgap %.2f\n", id[k], par[k] < 0 ? -1 : id[par[k]], r[k].size(), nd[k], gp[k]); fprintf(f, "%d %zu", par[k] < 0 ? -1 : id[par[k]], r[k].size()); for (auto &e : r[k]) fprintf(f, " %d %.17g %d", e.first, e.second.first, e.second.second); fprintf(f, "\n"); } fclose(f); }
