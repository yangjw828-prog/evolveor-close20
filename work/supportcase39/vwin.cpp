// Exact window bounds. Input (integers): S-scaled model and cost split; proves  min c^K x >= beta_K  for every window.
// Every pruned node is re-evaluated in 128-bit integers: weak duality over the node box with nonnegative rounded multipliers.
// Scales: rows a,b by 1e18, multipliers by 1e9, costs therefore by 1e27 (given as integer multiples of 1e-18).
#include "bb.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <string>
typedef __int128 I; typedef long long LL; static const I Y = 1000000000;
static I rd(FILE *f) { char s[64]; if (fscanf(f, "%63s", s) != 1) exit(2); bool g = s[0] == '-'; I v = 0; for (char *p = s + g; *p; p++) { if (*p < '0' || *p > '9') exit(2); v = v * 10 + (*p - '0'); } return g ? -v : v; }
static std::string str(I v) { bool g = v < 0; if (g) v = -v; std::string s; do { s.insert(s.begin(), char('0' + int(v % 10))); v /= 10; } while (v); return g ? "-" + s : s; }
struct Ex { std::vector<I> c, b; std::vector<I> a; };          // same layout as Win
int main(int argc, char **v) { // in out threads eps tl
  FILE *f = fopen(v[1], "r"); if (!f) return 1; int th = atoi(v[3]); D eps = atof(v[4]), tl = atof(v[5]); int n = (int)rd(f), R = (int)rd(f);
  std::vector<int> u(n); for (auto &x : u) x = (int)rd(f); std::vector<std::vector<std::pair<int, I>>> row(R); std::vector<I> rb(R); std::vector<std::vector<int>> cr(n);
  for (int i = 0; i < R; i++) { int k = (int)rd(f); rb[i] = rd(f); while (k--) { int j = (int)rd(f); I a = rd(f); row[i].push_back({j, a}); cr[j].push_back(i); } }
  int K = (int)rd(f); std::vector<Win> W(K); std::vector<Ex> E(K);
  for (int k = 0; k < K; k++) { Win &w = W[k]; Ex &e = E[k]; w.n = (int)rd(f); std::vector<int> pos(n, -1); for (int j = 0; j < w.n; j++) { int g = (int)rd(f); I c = rd(f); pos[g] = j; w.col.push_back(g); e.c.push_back(c); w.c.push_back((D)c / 1e18); w.l.push_back(0); w.u.push_back(u[g]); }
    w.rs.push_back(0); std::vector<char> seen(R, 0);
    for (int g : w.col) for (int i : cr[g]) if (!seen[i]) { seen[i] = 1; I fav = 0, lo = 0; for (auto &q : row[i]) if (pos[q.first] < 0) { if (q.second > 0) fav += q.second * u[q.first]; } else if (q.second < 0) lo += q.second * u[q.first];
        I b = rb[i] - fav; if (lo >= b) continue; for (auto &q : row[i]) if (pos[q.first] >= 0) { w.ri.push_back(pos[q.first]); w.rv.push_back((D)q.second / 1e18); e.a.push_back(q.second); } w.rs.push_back(w.ri.size()); w.b.push_back((D)b / 1e18); e.b.push_back(b); } }
  std::vector<std::string> out(K); std::atomic<int> nx(0), fails(0); std::vector<std::thread> ts;
  for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int k; (k = nx++) < K;) { Win &w = W[k]; Ex &e = E[k]; int n = w.n;
    BB s(w); s.eps = eps; s.sbk = 4; s.tl = tl; s.run(); if (s.stop) { fails++; out[k] = "UNSOLVED"; printf("window %d unsolved\n", k); fflush(stdout); continue; }
    LL bf = (LL)std::floor((s.cut - 1e-4) * 1e6); I beta = (I)bf * 1000000000000LL * Y;       // beta on a 1e-6 grid
    BB q(w); q.pool = s.pool; q.inpool = s.inpool; q.sbk = 4; q.fixing = false; q.cut = (D)bf / 1e6 + 1e-5; q.enumerate = false; long lv = 0, bad = 0, redo = 0; I worst = 0; bool first = true; std::vector<I> d(n);
    q.onsol = [&](const std::vector<D> &, D) { bad++; };
    q.onleaf = [&](const Node &N, bool inf, bool fresh) { lv++; bool ok = false; for (int at = 0; at < (inf ? 5 : 1) && !ok; at++) { bool pure = at == 4; D lam = inf ? pure ? 1e4 : std::pow(100., at) : 0;   // pure: Farkas test, cost ignored
        I val = 0; for (int j = 0; j < n; j++) d[j] = pure ? 0 : e.c[j] * Y;
        auto use = [&](int i, D y) { LL m = std::llrint(y * 1e9); if (m <= 0) return; val += (I)m * e.b[i]; for (int z = w.rs[i]; z < w.rs[i + 1]; z++) d[w.ri[z]] -= (I)m * e.a[z]; };
        const D *t = inf ? &N.T[(size_t)q.infr * n] : nullptr; for (int j = 0; j < n; j++) if (N.nb[j] >= n) use(N.nb[j] - n, (pure ? 0 : N.d[j]) + (inf ? lam * (q.infbelow ? -t[j] : t[j]) : 0));
        if (inf && N.bas[q.infr] >= n && q.infbelow) use(N.bas[q.infr] - n, lam);
        for (int j = 0; j < n; j++) val += d[j] * (I)(LL)(d[j] > 0 ? N.l[j] : N.u[j]);
        if (pure ? val > 0 : val >= beta) ok = true; if (pure) break; if (ok && (first || val - beta < worst)) worst = val - beta, first = false; }
      if (!ok) { if (fresh) bad++; else redo++, lv--; } return ok; };
    q.run(); if (bad || q.stop) fails++; char h[200]; snprintf(h, 200, " leaves %ld bad %ld rebuilt %ld nodes %ld time %.0f", lv, bad, redo, q.nodes, std::chrono::duration<double>(std::chrono::steady_clock::now() - s.t0).count());
    out[k] = (bad ? "FAILED " : "OK ") + std::to_string(bf) + h; printf("window %d %s margin %.2e\n", k, out[k].c_str(), (double)worst / 1e27); fflush(stdout); } });
  for (auto &t : ts) t.join(); FILE *o = fopen(v[2], "w"); for (auto &s : out) fprintf(o, "%s\n", s.c_str()); fclose(o); printf("fails %d\n", (int)fails); return fails > 0; }
