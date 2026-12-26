// one model w.txt maxnodes [k..] : direct search of single blocks, warm start from the incumbent
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include "mod.inc"
int main(int c, char **v) { Mod m = readmod(v[1]); FILE *f = fopen(v[2], "r"); int K; if (fscanf(f, "%d", &K) != 1) return 1; long N0 = atol(v[3]); D tot = 0; for (int k = 0; k < K; k++) { int n, p; if (fscanf(f, "%d %d", &p, &n) != 2) return 1; std::vector<int> cols; std::vector<D> cc; std::vector<char> ci; D inc = 0; while (n--) { int j, i; D x; if (fscanf(f, "%d %lf %d", &j, &x, &i) != 3) return 1; cols.push_back(j); cc.push_back(x); ci.push_back(!i); inc += x * m.inc[j]; }
    Win W = mkwin(m, cols, cc); W.ci = ci; D lp; { BB b(W); Node N; b.root(N); b.lp(N, true); lp = N.z; } BB b(W); b.maxnodes = N0; b.eps = 0.005; b.sbk = 4; b.cut = inc; auto t0 = std::chrono::steady_clock::now(); D z = b.run(); tot += inc - z; printf("block %d par %d cols %d LPgap %.2f inc-bound %.3f nodes %ld%s numfail %ld time %.2f\n", k, p, W.n, z - lp, inc - z, b.nodes, b.stop ? " STOP" : "", b.numfail, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); fflush(stdout); } printf("gap sum %.3f\n", tot); }
