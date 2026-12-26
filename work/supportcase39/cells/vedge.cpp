// Exact proofs of block bounds: for each claim (block, box, cost change, beta) search a tree whose leaves are weak-duality certificates
// evaluated in 128-bit integers, and print the tree (grammar: see tedge.cpp).  usage: vedge model.in claims part parts seconds > trees
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <array>
typedef __int128 I; typedef long long LL; static const I Y = 1000000000;
static I rd(FILE *f) { char s[64]; if (fscanf(f, "%63s", s) != 1) exit(2); bool g = s[0] == '-'; I v = 0; for (char *p = s + g; *p; p++) { if (*p < '0' || *p > '9') exit(2); v = v * 10 + (*p - '0'); } return g ? -v : v; }
struct Ex { std::vector<I> c, b; std::vector<I> a; };          // same layout as Win
int main(int argc, char **v) { if (argc < 6) return 1; FILE *f = fopen(v[1], "r"); if (!f) return 1; int part = atoi(v[3]), parts = atoi(v[4]); double tl = atof(v[5]); int n0 = (int)rd(f), R = (int)rd(f);
  std::vector<int> u0(n0), l0(n0, 0); for (auto &x : u0) x = (int)rd(f); std::vector<std::vector<std::pair<int, I>>> row(R); std::vector<I> rb(R); std::vector<std::vector<int>> cr(n0);
  for (int i = 0; i < R; i++) { int k = (int)rd(f); rb[i] = rd(f); while (k--) { int j = (int)rd(f); I a = rd(f); row[i].push_back({j, a}); cr[j].push_back(i); } }
  int K = (int)rd(f); std::vector<Win> W(K); std::vector<Ex> EE(K); std::vector<std::vector<int>> pools(K);
  for (int k = 0; k < K; k++) { Win &w = W[k]; Ex &e = EE[k]; w.n = (int)rd(f); std::vector<int> pos(n0, -1); for (int j = 0; j < w.n; j++) { int g = (int)rd(f); I c = rd(f); pos[g] = j; w.col.push_back(g); e.c.push_back(c); w.c.push_back((D)c / 1e18); w.l.push_back(l0[g]); w.u.push_back(u0[g]); }
    w.rs.push_back(0); std::vector<char> seen(R, 0); for (int g : w.col) for (int i : cr[g]) if (!seen[i]) { seen[i] = 1; I fav = 0, lo = 0; for (auto &q : row[i]) { I a = q.second, x0 = a * l0[q.first], x1 = a * u0[q.first]; if (pos[q.first] < 0) fav += x0 > x1 ? x0 : x1; else lo += x0 < x1 ? x0 : x1; }
        I b = rb[i] - fav; if (lo >= b) continue; for (auto &q : row[i]) if (pos[q.first] >= 0) { w.ri.push_back(pos[q.first]); w.rv.push_back((D)q.second / 1e18); e.a.push_back(q.second); } w.rs.push_back(w.ri.size()); w.b.push_back((D)b / 1e18); w.rid.push_back(i); e.b.push_back(b); } }
  fclose(f); f = fopen(v[2], "r"); if (!f) return 1; std::vector<Win> W0 = W; std::vector<Ex> E0 = EE; int idx, k, nd; LL bf;
  while (fscanf(f, "%d %d %lld %d", &idx, &k, &bf, &nd) == 4) { std::vector<std::array<LL, 4>> dl(nd); for (auto &q : dl) if (fscanf(f, "%lld %lld %lld %lld", &q[0], &q[1], &q[2], &q[3]) != 4) return 1; if (idx % parts != part) continue;
    Win &w = W[k]; Ex &e = EE[k]; int n = w.n; w.c = W0[k].c; w.l = W0[k].l; w.u = W0[k].u; e.c = E0[k].c; for (auto &q : dl) { w.l[q[0]] = q[1]; w.u[q[0]] = q[2]; e.c[q[0]] += (I)q[3] * 1000000000000LL; w.c[q[0]] = (D)e.c[q[0]] / 1e18; }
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
    std::string T, cert, lastc; auto put = [&](const std::string &c) { if (c == lastc) return std::string("="); lastc = c; return c; }; char hh[80]; I beta = (I)bf * 1000000000000LL * Y; BB q(w); q.sbk = 4; q.fixing = true; q.cut = (D)bf / 1e6 + 1e-5; q.tl = tl; long bad = 0; for (int i : pools[k]) q.pool.push_back(i), q.inpool[i] = 1;
    q.onsol = [&](const std::vector<D> &, D) { bad++; q.stop = true; };
    q.onfix = [&](const Node &N, int c, D a, D b) { I mg; bool ok = exact(N, false, 0, false, c, a, b, beta, mg, &cert); if (ok) snprintf(hh, 80, "X %d %.0f %.0f ", c, a, b), T += hh, T += put(cert), T += '\n'; return ok; };
    q.onbranch = [&](int c, D fl, bool df) { snprintf(hh, 80, "B %d %.0f %d\n", c, fl, (int)df); T += hh; };
    q.onleaf = [&](const Node &N, bool inf, bool fresh) { I mg = 0; bool ok = exact(N, inf, q.infr, q.infbelow, -1, 0, 0, beta, mg, &cert); if (ok) T += "L ", T += put(cert), T += '\n'; if (!ok && fresh) bad++; return ok; };
    q.run(); if (q.pool.size() < 250) pools[k] = q.pool; if (!bad && !q.stop && !q.incomplete) printf("T %d\n%s", idx, T.c_str()); else printf("F %d %s\n", idx, bad ? "sol" : q.stop ? "time" : "num"); }
  return 0; }
