// Lagrangian decomposition over overlapping windows. usage: lag model.txt windows.txt out.txt minutes threads winTL eps
// model.txt : n R nnz ; c l u per column ; rows "k b  j a ..." ; incumbent (n ints)
// windows.txt: K ; per window: nv  (j c)...
#include "bb.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <mutex>
struct Mod { int n, R; std::vector<D> c, l, u, b; std::vector<std::vector<std::pair<int, D>>> row; std::vector<std::vector<int>> cr; std::vector<D> inc; };
static Mod readmod(const char *p) { FILE *f = fopen(p, "r"); Mod m; int nz; if (!f || fscanf(f, "%d %d %d", &m.n, &m.R, &nz) != 3) exit(1); m.c.resize(m.n); m.l = m.u = m.inc = m.c;
  for (int j = 0; j < m.n; j++) if (fscanf(f, "%lf %lf %lf", &m.c[j], &m.l[j], &m.u[j]) != 3) exit(1);
  m.row.resize(m.R); m.b.resize(m.R); m.cr.resize(m.n); for (int i = 0; i < m.R; i++) { int k; if (fscanf(f, "%d %lf", &k, &m.b[i]) != 2) exit(1); while (k--) { int j; D a; if (fscanf(f, "%d %lf", &j, &a) != 2) exit(1); m.row[i].push_back({j, a}); m.cr[j].push_back(i); } }
  for (auto &x : m.inc) if (fscanf(f, "%lf", &x) != 1) exit(1); fclose(f); return m; }
static Win mkwin(const Mod &m, const std::vector<int> &cols, const std::vector<D> &c) { Win w; w.n = cols.size(); w.col = cols; w.c = c; std::vector<int> pos(m.n, -1); for (int k = 0; k < w.n; k++) pos[cols[k]] = k, w.l.push_back(m.l[cols[k]]), w.u.push_back(m.u[cols[k]]);
  std::vector<char> seen(m.R, 0); w.rs.push_back(0);
  for (int j : cols) for (int i : m.cr[j]) if (!seen[i]) { seen[i] = 1; D fav = 0, lo = 0; for (auto &q : m.row[i]) { if (pos[q.first] < 0) fav += std::max(q.second * m.l[q.first], q.second * m.u[q.first]); else lo += std::min(q.second * m.l[q.first], q.second * m.u[q.first]); }
    D b = m.b[i] - fav; if (lo >= b - 1e-9) continue; for (auto &q : m.row[i]) if (pos[q.first] >= 0) w.ri.push_back(pos[q.first]), w.rv.push_back(q.second); w.rs.push_back(w.ri.size()); w.b.push_back(b); w.rid.push_back(i); }
  return w; }
int main(int argc, char **v) {
  Mod m = readmod(v[1]); D mins = atof(v[4]); int th = atoi(v[5]); D wtl = atof(v[6]), eps = atof(v[7]); FILE *f = fopen(v[2], "r"); int K; if (!f || fscanf(f, "%d", &K) != 1) return 1;
  std::vector<Win> W(K); std::vector<int> cnt(m.n, 0); std::vector<D> sum(m.n, 0.);
  for (auto &w : W) { int nv; if (fscanf(f, "%d", &nv) != 1) return 1; std::vector<int> cs(nv); std::vector<D> c(nv); for (int k = 0; k < nv; k++) { if (fscanf(f, "%d %lf", &cs[k], &c[k]) != 2) return 1; cnt[cs[k]]++; sum[cs[k]] += c[k]; } w = mkwin(m, cs, c); }
  for (auto &w : W) for (int k = 0; k < w.n; k++) w.c[k] += (m.c[w.col[k]] - sum[w.col[k]]) / cnt[w.col[k]]; // exact split
  D rest = 0; for (int j = 0; j < m.n; j++) if (!cnt[j]) rest += std::min(m.c[j] * m.l[j], m.c[j] * m.u[j]);
  D UB = 0; for (int j = 0; j < m.n; j++) UB += m.c[j] * m.inc[j];
  printf("windows %d rest %.3f UB %.6f\n", K, rest, UB); for (auto &w : W) printf("(%d,%d) ", w.n, w.R()); puts("");
  auto T0 = std::chrono::steady_clock::now(); auto now = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); };
  // disaggregate proximal bundle: each window keeps patterns; the QP is solved by pairwise exchange
  std::vector<std::vector<std::vector<D>>> P(K); std::vector<std::vector<D>> la(K), ch(K), cn(K), xb(K); std::vector<D> val(K), tm(K, 0.); std::vector<long> nd(K); std::vector<char> st(K); std::vector<std::vector<int>> pool(K);
  auto dot = [](const std::vector<D> &a, const std::vector<D> &b) { D z = 0; for (size_t i = 0; i < a.size(); i++) z += a[i] * b[i]; return z; };
  for (int k = 0; k < K; k++) { ch[k] = W[k].c; std::vector<D> p; for (int j : W[k].col) p.push_back(m.inc[j]); P[k].push_back(p); la[k] = {1.}; }
  auto oracle = [&](D tl) { std::vector<int> ord(K); for (int k = 0; k < K; k++) ord[k] = k; std::sort(ord.begin(), ord.end(), [&](int a, int b) { return tm[a] > tm[b]; }); std::atomic<int> nx(0); std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int q; (q = nx++) < K;) { int k = ord[q]; Win &w = W[k]; BB b(w); b.tl = tl; b.eps = eps; b.sbk = 4; for (int i : pool[k]) b.pool.push_back(i), b.inpool[i] = 1;
        D bv = 1e300; int bi = 0; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(w.c, P[k][i]); if (z < bv) bv = z, bi = i; }
        b.best = P[k][bi]; b.cut = bv - eps; std::vector<std::vector<D>> nw; b.onsol = [&](const std::vector<D> &x, D) { nw.push_back(x); }; D t0 = now(); D r = b.run(); tm[k] = now() - t0; nd[k] = b.nodes; st[k] = b.stop; val[k] = b.stop ? b.cut : r;
        for (size_t i = nw.size() > 6 ? nw.size() - 6 : 0; i < nw.size(); i++) P[k].push_back(nw[i]), la[k].push_back(0.); pool[k] = b.pool; if (pool[k].size() > 200) pool[k].resize(200); } });
    for (auto &t : ts) t.join(); D L = rest; for (int k = 0; k < K; k++) L += val[k]; return L; };
  auto ns = [&] { int s = 0; for (char q : st) s += q; return s; };
  auto save = [&](D L) { FILE *o = fopen(v[3], "w"); fprintf(o, "%d %.9f %d\n", K, L, ns()); for (int k = 0; k < K; k++) { fprintf(o, "%d", W[k].n); for (int j = 0; j < W[k].n; j++) fprintf(o, " %d %.17g", W[k].col[j], ch[k][j]); fprintf(o, "\n"); } fclose(o); };
  D cur = oracle(wtl), tp = argc > 8 ? atof(v[8]) : 1e-3; save(cur); printf("%.0fs start gap %.3f unsolved %d\n", now(), UB - cur, ns());
  for (int it = 1; now() < mins * 60; it++) {
    std::vector<D> av(m.n, 0.); for (int k = 0; k < K; k++) { xb[k].assign(W[k].n, 0.); for (size_t i = 0; i < P[k].size(); i++) if (la[k][i] > 0) for (int j = 0; j < W[k].n; j++) xb[k][j] += la[k][i] * P[k][i][j]; for (int j = 0; j < W[k].n; j++) av[W[k].col[j]] += xb[k][j] / cnt[W[k].col[j]]; }
    for (int sw = 0; sw < 20000; sw++) { D gapq = 0; for (int k = 0; k < K; k++) { Win &w = W[k]; int n = w.n; cn[k].resize(n); for (int j = 0; j < n; j++) cn[k][j] = ch[k][j] + tp * (xb[k][j] - av[w.col[j]]);
        int lo = 0, hi = -1; D zl = 1e300, zh = -1e300; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(cn[k], P[k][i]); if (z < zl) zl = z, lo = i; if (la[k][i] > 1e-12 && z > zh) zh = z, hi = i; }
        if (hi < 0 || lo == hi || zh - zl < 1e-6) continue; gapq += (zh - zl) * la[k][hi]; D q = 0; for (int j = 0; j < n; j++) { D e = P[k][lo][j] - P[k][hi][j]; q += e * e * (1 - 1. / cnt[w.col[j]]); }
        D s = std::min(la[k][hi], q > 0 ? (zh - zl) / (tp * q) : 1e9); la[k][lo] += s; la[k][hi] -= s; for (int j = 0; j < n; j++) { D e = s * (P[k][lo][j] - P[k][hi][j]); xb[k][j] += e; av[w.col[j]] += e / cnt[w.col[j]]; } }
      if (gapq < 0.02) break; }
    D md = rest, nn = 0; for (int k = 0; k < K; k++) { D z = 1e300; for (int j = 0; j < W[k].n; j++) { D e = xb[k][j] - av[W[k].col[j]]; nn += e * e; cn[k][j] = ch[k][j] + tp * e; } for (auto &p : P[k]) z = std::min(z, dot(cn[k], p)); md += z; W[k].c = cn[k]; }
    D L = oracle(wtl), pr = md - cur; bool ser = L - cur > 0.1 * pr; D ot = tp; if (ser) { cur = L; ch = cn; save(cur); if (L - ch.size() * 0 > md - 0.5 * pr) tp *= 1.6; } else if (L < cur - pr) tp *= 0.6;
    D mt = 0, tt = 0; size_t np = 0; for (int k = 0; k < K; k++) { mt = std::max(mt, tm[k]); tt += tm[k]; np += P[k].size(); if (P[k].size() > 150) { for (size_t i = 1; i < P[k].size() && P[k].size() > 110;) if (la[k][i] <= 1e-12) { P[k].erase(P[k].begin() + i); la[k].erase(la[k].begin() + i); } else i++; } }
    printf("%.0fs it %d %s gap %.3f (trial %.3f model %.3f) unsolved %d maxt %.1f tot %.1f pats %zu |e| %.1f t %.2g\n", now(), it, ser ? "S" : "-", UB - cur, UB - L, UB - md, ns(), mt, tt, np, std::sqrt(nn), ot);
    if (it % 20 == 0) { for (int k = 0; k < K; k++) printf("[%d t%.1f n%ld%s] ", k, tm[k], nd[k], st[k] ? "*" : ""); puts(""); } fflush(stdout);
    if (pr < 0.05 && !ser) { if (std::sqrt(nn) < 1) break; tp *= 4; }
  }
}
