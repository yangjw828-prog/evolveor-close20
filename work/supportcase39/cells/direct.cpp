// direct model dom w.txt tl node...   : solve the subtree problem of each node directly (LP branch and bound)
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include "mod.inc"
int main(int c, char **v) { Mod m = readmod(v[1]); FILE *f = fopen(v[3], "r"); int K; fscanf(f, "%d", &K); std::vector<int> par(K); std::vector<std::map<int, D>> co(K); std::vector<std::map<int, int>> it(K);
  for (int k = 0; k < K; k++) { int n; fscanf(f, "%d %d", &par[k], &n); while (n--) { int j, i; D x; fscanf(f, "%d %lf %d", &j, &x, &i); co[k][j] = x; it[k][j] = i; } }
  for (int a = 5; a < c; a++) { int q = atoi(v[a]); std::vector<char> in(K, 0); in[q] = 1; for (int k = K - 1; k >= 0; k--) if (par[k] >= 0 && in[par[k]]) in[k] = 1; std::map<int, D> C; std::map<int, int> I; for (int k = 0; k < K; k++) if (in[k]) for (auto &e : co[k]) C[e.first] += e.second, I[e.first] |= it[k][e.first];
    std::vector<int> cols; std::vector<D> cc; for (auto &e : C) cols.push_back(e.first), cc.push_back(e.second); Win W = mkwin(m, cols, cc); for (auto &e : C) W.ci.push_back(!I[e.first]); D inc = 0; for (auto &e : C) inc += e.second * m.inc[e.first];
    D lp; { BB b(W); Node N; b.root(N); b.lp(N, true); lp = N.z; } BB b(W); b.tl = atof(v[4]); b.eps = 0.01; if (getenv("ALLINT")) W.ci.clear(); b.sbk = getenv("SBK") ? atoi(getenv("SBK")) : 4; auto t0 = std::chrono::steady_clock::now(); D r = b.run(); D t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("node %d cols %d int %ld rows %d LP->bound %.3f inc-LP %.3f inc-bound %.3f %s nodes %ld time %.1f\n", q, W.n, (long)std::count(W.ci.begin(), W.ci.end(), 0), W.R(), r - lp, inc - lp, inc - r, b.stop ? "STOP" : "ok", b.nodes, t); fflush(stdout); } }
