// Exact window bounds. Input (integers): S-scaled model and cost split; proves  min c^K x >= beta_K  for every window.
// Every pruned node and every reduced-cost fixing is re-evaluated in 128-bit integers: weak duality over the (sub)box
// with nonnegative rounded multipliers. Windows that do not finish get the largest target, found by bisection between
// the root LP value and the best known value, whose search finishes within the time limit (root LP always does).
// Scales: rows a,b by 1e18, multipliers by 1e9, costs therefore by 1e27 (given as integer multiples of 1e-18).
// usage: vwin in out threads eps tl_search tl_attempt [domains]
#include "bb.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <mutex>
#include <string>
typedef __int128 I; typedef long long LL; static const I Y = 1000000000;
static I rd(FILE *f) { char s[64]; if (fscanf(f, "%63s", s) != 1) exit(2); bool g = s[0] == '-'; I v = 0; for (char *p = s + g; *p; p++) { if (*p < '0' || *p > '9') exit(2); v = v * 10 + (*p - '0'); } return g ? -v : v; }
struct Ex { std::vector<I> c, b; std::vector<I> a; };          // same layout as Win
int main(int argc, char **v) {
  FILE *f = fopen(v[1], "r"); if (!f) return 1; int th = atoi(v[3]); D eps = atof(v[4]), tl1 = atof(v[5]), tl2 = atof(v[6]); int n = (int)rd(f), R = (int)rd(f);
  std::vector<int> u(n), l(n, 0); for (auto &x : u) x = (int)rd(f); std::vector<std::vector<std::pair<int, I>>> row(R); std::vector<I> rb(R); std::vector<std::vector<int>> cr(n);
  for (int i = 0; i < R; i++) { int k = (int)rd(f); rb[i] = rd(f); while (k--) { int j = (int)rd(f); I a = rd(f); row[i].push_back({j, a}); cr[j].push_back(i); } }
  int K = (int)rd(f); std::vector<Win> W(K); std::vector<Ex> E(K); std::vector<std::vector<std::pair<int, I>>> CS(K);
  for (int k = 0; k < K; k++) { int nk = (int)rd(f); for (int j = 0; j < nk; j++) { int g = (int)rd(f); CS[k].push_back({g, rd(f)}); } }
  std::vector<int> inc(n, -1); { char t[64]; if (fscanf(f, "%63s", t) == 1 && std::string(t) == "inc") for (auto &x : inc) x = (int)rd(f); }   // optional incumbent
  if (argc > 7) { FILE *g = fopen(v[7], "r"); if (!g) return 1; for (int j = 0; j < n; j++) { l[j] = (int)rd(g); u[j] = (int)rd(g); } fclose(g); }   // proven domains (optional)
  for (int k = 0; k < K; k++) { Win &w = W[k]; Ex &e = E[k]; w.n = CS[k].size(); std::vector<int> pos(n, -1);
    for (int j = 0; j < w.n; j++) { int g = CS[k][j].first; I c = CS[k][j].second; pos[g] = j; w.col.push_back(g); e.c.push_back(c); w.c.push_back((D)c / 1e18); w.l.push_back(l[g]); w.u.push_back(u[g]); }
    w.rs.push_back(0); std::vector<char> seen(R, 0);
    for (int g : w.col) for (int i : cr[g]) if (!seen[i]) { seen[i] = 1; I fav = 0, lo = 0; for (auto &q : row[i]) { I a = q.second, x0 = a * l[q.first], x1 = a * u[q.first]; if (pos[q.first] < 0) fav += x0 > x1 ? x0 : x1; else lo += x0 < x1 ? x0 : x1; }
        I b = rb[i] - fav; if (lo >= b) continue; for (auto &q : row[i]) if (pos[q.first] >= 0) { w.ri.push_back(pos[q.first]); w.rv.push_back((D)q.second / 1e18); e.a.push_back(q.second); } w.rs.push_back(w.ri.size()); w.b.push_back((D)b / 1e18); w.rid.push_back(i); e.b.push_back(b); } }
  std::vector<std::string> out(K); std::atomic<int> nx(0), fails(0); std::vector<std::thread> ts; std::mutex pm;
  for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int k; (k = nx++) < K;) { Win &w = W[k]; Ex &e = E[k]; int n = w.n; auto T0 = std::chrono::steady_clock::now();
    // exact weak-duality value of node N (box optionally overridden for column fk) against beta
    auto exact = [&](const Node &N, bool inf, int infr, bool infbelow, int fk, D flo, D fhi, I beta, I &marg, std::string *cert) { std::vector<I> d(n); const D *t = inf ? &N.T[(size_t)infr * n] : nullptr;
      // modes 0-3: cost + lam*(infeasible row) ; 4: infeasible row alone (Farkas) ; 5: node multipliers rescaled, tested as a Farkas certificate
      int modes[6], nm = 0; if (inf) for (int a = 0; a < 5; a++) modes[nm++] = a; else modes[nm++] = 0; modes[nm++] = 5;
      for (int mi = 0; mi < nm; mi++) { int at = modes[mi]; bool pure = at >= 4; D lam = !inf || at == 5 ? 0 : at == 4 ? 1e4 : std::pow(100., at);
        std::vector<std::pair<int, D>> ys; D ymax = 0;
        for (int j = 0; j < n; j++) if (N.nb[j] >= n) { D y = (at == 4 ? 0 : N.d[j]) + (lam > 0 ? lam * (infbelow ? -t[j] : t[j]) : 0); if (y > 0) ys.push_back({N.nb[j] - n, y}), ymax = std::max(ymax, y); }
        if (lam > 0 && N.bas[infr] >= n && infbelow) ys.push_back({N.bas[infr] - n, lam}), ymax = std::max(ymax, lam);
        // keep every product inside 128 bits: multipliers and costs are scaled down together by 10^k (k <= 9 keeps them integral)
        int k10 = 0; I p10 = 1; D sc = 1e9; if (at == 5) { if (ymax <= 0) continue; sc = 1e12 / ymax; } else { while (ymax * sc > 1e16 && k10 < 9) k10++, p10 *= 10, sc /= 10; if (ymax * sc > 1e16) continue; }
        I val = 0; for (int j = 0; j < n; j++) d[j] = pure ? 0 : e.c[j] * (Y / p10);
        for (auto &q : ys) { LL m = std::llrint(q.second * sc); if (m <= 0) continue; int i = q.first; val += (I)m * e.b[i]; for (int z = w.rs[i]; z < w.rs[i + 1]; z++) d[w.ri[z]] -= (I)m * e.a[z]; }
        for (int j = 0; j < n; j++) { D lo = j == fk ? flo : N.l[j], hi = j == fk ? fhi : N.u[j]; val += d[j] * (I)(LL)(d[j] > 0 ? lo : hi); }
        if (pure ? val > 0 : val >= beta / p10) { if (!pure) marg = (val - beta / p10) * p10;
          if (cert) { char h[48]; int c = 0; for (auto &q : ys) c += std::llrint(q.second * sc) > 0; snprintf(h, 48, "%c %d %d", pure ? 'f' : 'c', k10, c); *cert = h;
            for (auto &q : ys) { LL m = std::llrint(q.second * sc); if (m > 0) { snprintf(h, 48, " %d %lld", w.rid[q.first], m); *cert += h; } } }
          return true; } }
      return false; };
    // one verified search with fixed target; returns true if the whole box is covered by exactly checked leaves
    long tl_nodes = 0; std::string info, dir = std::string(v[2]).substr(0, std::string(v[2]).rfind('/') + 1), tmp = dir + "tree_" + std::to_string(k) + ".tmp";
    auto attempt = [&](LL bf, double tl) { FILE *tf = fopen(tmp.c_str(), "w"); std::vector<char> tbuf(1 << 20); setvbuf(tf, tbuf.data(), _IOFBF, tbuf.size()); fprintf(tf, "T %d %lld\n", k, bf); std::string cert, lastc; auto put = [&](const std::string &c) { if (c == lastc) return std::string("="); lastc = c; return c; }; I beta = (I)bf * 1000000000000LL * Y; BB q(w); q.sbk = 4; q.fixing = true; q.cut = (D)bf / 1e6 + 1e-5; q.tl = tl; long lv = 0, bad = 0, redo = 0, fx = 0, fxr = 0, bs = 0; I worst = -1; D sv = 0;
      q.onsol = [&](const std::vector<D> &, D z) { bad++; bs++; sv = z; q.stop = true; };
      q.onfix = [&](const Node &N, int c, D a, D b) { I mg; bool ok = exact(N, false, 0, false, c, a, b, beta, mg, &cert); if (ok) fx++, fprintf(tf, "X %d %.0f %.0f %s\n", c, a, b, put(cert).c_str()); else fxr++; return ok; };
      q.onbranch = [&](int c, D fl, bool df) { fprintf(tf, "B %d %.0f %d\n", c, fl, (int)df); };
      q.onleaf = [&](const Node &N, bool inf, bool fresh) { lv++; I mg = 0; bool ok = exact(N, inf, q.infr, q.infbelow, -1, 0, 0, beta, mg, &cert); if (ok) fprintf(tf, "L %s\n", put(cert).c_str()); if (ok && !inf && (worst < 0 || mg < worst)) worst = mg;
        if (!ok) { if (fresh) bad++; else redo++, lv--; } return ok; };
      q.run(); tl_nodes += q.nodes; bool ok = !bad && !q.stop && !q.incomplete; fclose(tf); if (ok) rename(tmp.c_str(), (dir + "tree_" + std::to_string(k) + ".txt").c_str()); else remove(tmp.c_str()); char h[240];
      snprintf(h, 240, " [%s %.6f leaves %ld fix %ld/%ld rebuilt %ld nodes %ld%s", ok ? "ok" : "no", bf / 1e6, lv, fx, fxr, redo, q.nodes, bs ? " SOL" : bad ? " BADLEAF" : q.stop ? " time" : q.incomplete ? " NUM" : ""); info += h; if (bs) { snprintf(h, 240, " %.6f", sv); info += h; } info += "]"; return ok; };
    auto grid = [](D z) { return (LL)std::floor((z - 1e-4) * 1e6); };
    BB s(w); s.eps = eps; s.sbk = 4; s.tl = tl1; { std::vector<D> p; D z = 0; bool all = true; for (int j = 0; j < n; j++) { int x = inc[w.col[j]]; all &= x >= w.l[j] && x <= w.u[j]; p.push_back(x); z += w.c[j] * x; }
      if (all) { bool feas = true; for (int i = 0; i < w.R() && feas; i++) { D a = -w.b[i]; for (int z2 = w.rs[i]; z2 < w.rs[i + 1]; z2++) a += w.rv[z2] * p[w.ri[z2]]; feas = a >= -1e-9; } if (feas) s.best = p, s.cut = z - eps; } }
    D r = s.run(); bool solved = !s.stop && !s.incomplete; D best = s.cut; LL fin = 0; bool have = false;
    if (best >= INFD / 2) { out[k] = "INFEASIBLE?"; fails++; continue; }   // no window solution: report, do not use
    if (solved && attempt(grid(best), std::max(tl2, 3 * tl1))) fin = grid(best), have = true;
    if (!have) { BB t(w); Node N; t.root(N); t.lp(N, true); LL lo = grid(N.z - 1e-3), hi = grid(best);
      if (attempt(lo, tl2)) { have = true; fin = lo; LL c0 = grid(std::max(r, N.z)); if (c0 > lo && c0 < hi) { if (attempt(c0, tl2)) lo = c0; else hi = c0; }
        for (int it = 0; it < 7 && hi - lo > 1000; it++) { LL mid = lo + (hi - lo) / 2; if (attempt(mid, tl2)) lo = mid; else hi = mid; } fin = lo; } }
    char h[200]; snprintf(h, 200, " solved %d best %.6f time %.0f nodes %ld", (int)solved, best, std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(), s.nodes + tl_nodes);
    if (!have) { fails++; out[k] = "FAILED" + std::string(h) + info; } else out[k] = "OK " + std::to_string(fin) + h + info;
    { std::lock_guard<std::mutex> g(pm); printf("window %d %s\n", k, out[k].c_str()); fflush(stdout); } } });
  for (auto &t : ts) t.join(); FILE *o = fopen(v[2], "w"); for (auto &s : out) fprintf(o, "%s\n", s.c_str()); fclose(o); printf("fails %d\n", (int)fails); return fails > 0; }
