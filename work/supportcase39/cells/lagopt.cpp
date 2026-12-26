// Nested bounds on a tree of row groups with memoised separator contexts.
// usage: btd model dom tree potfile tlpiece tlset threads [first k nodes]
// problem t: min C^t x over the rows, integer on cols(t); v_t = its value, so C^t x >= v_t holds for every feasible x.
// inside problem t a node q with fixed separator S_q is a subproblem V(q,s) (memoised); its search uses the bound
//   C^t on E(q) - sum_children C^c + sum v_c.
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <memory>
#include <condition_variable>
#include "mod.inc"
typedef std::map<int, D> Vec; typedef std::vector<char> Fl; typedef std::vector<int> VI; static Mod m;
static auto T0 = std::chrono::steady_clock::now(); static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); }
static D EV(const char *s, D d) { return getenv(s) ? atof(getenv(s)) : d; }
// rows that contain a column flagged g lose their columns flagged deep (taken at the most favourable value)
// rows outside the selected set only keep columns flagged keep
static Fl selrow;
static Win build(const Vec &c, const Fl *cont = nullptr, const Fl *g = nullptr, const Fl *deep = nullptr, const Fl *keep = nullptr) {
  Win W; VI pos(m.n, -1); for (auto &e : c) { int j = e.first; if (m.l[j] == m.u[j]) { W.c0 += e.second * m.l[j]; continue; } pos[j] = W.n++; W.col.push_back(j); W.c.push_back(e.second); W.l.push_back(m.l[j]); W.u.push_back(m.u[j]); if (cont) W.ci.push_back((*cont)[j]); }
  W.rs.push_back(0); Fl seen(m.R, 0); for (int j0 : W.col) for (int i : m.cr[j0]) if (!seen[i]) { seen[i] = 1; bool hg = false; if (g) for (auto &q : m.row[i]) if (pos[q.first] >= 0 && (*g)[q.first]) hg = true;
    D b = m.b[i], lo = 0; int in = 0; bool lim = keep && !selrow[i]; auto use = [&](int j) { return pos[j] >= 0 && !(hg && (*deep)[j]) && !(lim && !(*keep)[j]); }; for (auto &q : m.row[i]) { D x = q.second; int j = q.first; if (use(j)) lo += std::min(x * m.l[j], x * m.u[j]), in++; else b -= std::max(x * m.l[j], x * m.u[j]); }
    if (!in || lo >= b - 1e-9) continue; for (auto &q : m.row[i]) if (use(q.first)) W.ri.push_back(pos[q.first]), W.rv.push_back(q.second); W.rs.push_back(W.ri.size()); W.b.push_back(b); W.rid.push_back(i); }
  return W; }
static D dot(const std::vector<D> &a, const std::vector<D> &b) { D z = 0; for (size_t i = 0; i < a.size(); i++) z += a[i] * b[i]; return z; }
static int TH = 1; static int nb = 0; static D UBG = 0;
static D bundle(std::vector<Vec> &co, const std::vector<Fl> &cont, int maxit, D tl, D tlo, std::string &info) { // two windows, proximal bundle on common columns
  int K = co.size(); std::vector<Win> W; for (int k = 0; k < K; k++) W.push_back(build(co[k], &cont[k])); VI cnt(m.n, 0); for (auto &w : W) for (int j : w.col) cnt[j]++; D tp = 1e-3; double t0 = secs(); bool ok = true;
  std::vector<std::vector<std::vector<D>>> P(K); std::vector<std::vector<D>> la(K), ch(K), cn(K), xb(K); std::vector<VI> pool(K); std::atomic<long> nodes(0);
  for (int k = 0; k < K; k++) { ch[k] = W[k].c; bool ib = true; std::vector<D> p; for (int j = 0; j < W[k].n; j++) { D x = m.inc[W[k].col[j]]; p.push_back(x); ib &= x >= W[k].l[j] && x <= W[k].u[j]; } if (ib) P[k].push_back(p), la[k].push_back(1.); }
  std::vector<D> val(K); std::vector<char> bad(K); auto one = [&](int k) { Win &w = W[k]; BB b(w); b.tl = tlo; b.eps = 0.02; b.sbk = 4; for (int i : pool[k]) b.pool.push_back(i), b.inpool[i] = 1; D bv = INFD; int bi = -1; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(w.c, P[k][i]) + w.c0; if (z < bv) bv = z, bi = i; } if (bi >= 0) b.best = P[k][bi], b.cut = bv - b.eps; std::vector<std::vector<D>> nw; b.onsol = [&](const std::vector<D> &x, D) { nw.push_back(x); }; D r = b.run(); nodes += b.nodes; bad[k] = b.stop || b.incomplete; val[k] = r; for (size_t i = nw.size() > 6 ? nw.size() - 6 : 0; i < nw.size(); i++) P[k].push_back(nw[i]), la[k].push_back(0.); pool[k] = b.pool; if (pool[k].size() > 200) pool[k].resize(200); };
  auto oracle = [&] { D L = 0; std::atomic<int> nx(0); std::vector<std::thread> ts; for (int t = 0; t < TH; t++) ts.emplace_back([&] { for (int k; (k = nx++) < K;) one(k); }); for (auto &t : ts) t.join(); nb = 0; for (int k = 0; k < K; k++) L += val[k], nb += bad[k];
    for (int k = 0; k < K; k++) { D s = 0; for (D q : la[k]) s += q; if (s <= 0 && !P[k].empty()) la[k].back() = 1.; else if (s > 0) for (D &q : la[k]) q /= s; } return L; };
  D cur = oracle(), first = cur; int it = 1; for (; it <= maxit && secs() - t0 < tl; it++) { std::vector<D> av(m.n, 0.); for (int k = 0; k < K; k++) { xb[k].assign(W[k].n, 0.); for (size_t i = 0; i < P[k].size(); i++) if (la[k][i] > 0) for (int j = 0; j < W[k].n; j++) xb[k][j] += la[k][i] * P[k][i][j]; for (int j = 0; j < W[k].n; j++) av[W[k].col[j]] += xb[k][j] / cnt[W[k].col[j]]; }
    for (int sw = 0; sw < 20000; sw++) { D gq = 0; for (int k = 0; k < K; k++) { int n = W[k].n; cn[k].resize(n); for (int j = 0; j < n; j++) cn[k][j] = ch[k][j] + tp * (xb[k][j] - av[W[k].col[j]]); int lo = 0, hi = -1; D zl = 1e300, zh = -1e300; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(cn[k], P[k][i]); if (z < zl) zl = z, lo = i; if (la[k][i] > 1e-12 && z > zh) zh = z, hi = i; }
        if (hi < 0 || lo == hi || zh - zl < 1e-6) continue; gq += (zh - zl) * la[k][hi]; D q = 0; for (int j = 0; j < n; j++) { D e = P[k][lo][j] - P[k][hi][j]; q += e * e * (1 - 1. / cnt[W[k].col[j]]); } D s = std::min(la[k][hi], q > 0 ? (zh - zl) / (tp * q) : 1e9); la[k][lo] += s; la[k][hi] -= s; for (int j = 0; j < n; j++) { D e = s * (P[k][lo][j] - P[k][hi][j]); xb[k][j] += e; av[W[k].col[j]] += e / cnt[W[k].col[j]]; } } if (gq < 0.005) break; }
    D md = 0, nn = 0; auto old = ch; for (int k = 0; k < K; k++) { D z = 1e300; for (int j = 0; j < W[k].n; j++) { D e = xb[k][j] - av[W[k].col[j]]; nn += e * e; cn[k][j] = ch[k][j] + tp * e; } for (auto &p : P[k]) z = std::min(z, dot(cn[k], p)); md += z + W[k].c0; W[k].c = cn[k]; }
    D L = oracle(), pr = md - cur; bool ser = L - cur > 0.1 * pr; if (ser) { cur = L; ch = cn; if (L > md - 0.5 * pr) tp *= 1.6; } else if (L < cur - pr) tp *= 0.6; if (it % 5 == 0 || it < 4) { printf("it %d best gap %.3f trial %.3f model gain %.3f |e| %.1f tp %.2g unfinished %d nodes %ld time %.0f\n", it, UBG - cur, UBG - L, pr, std::sqrt(nn), tp, nb, nodes.load(), secs() - t0); fflush(stdout); }
    for (int k = 0; k < K; k++) if (P[k].size() > 100) for (size_t i = 1; i < P[k].size() && P[k].size() > 70;) if (la[k][i] <= 1e-12) P[k].erase(P[k].begin() + i), la[k].erase(la[k].begin() + i); else i++;
    if (pr < 0.02 * K) { if (nn < 1) break; tp *= 3; } }
  for (int k = 0; k < K; k++) for (int j = 0; j < W[k].n; j++) co[k][W[k].col[j]] = ch[k][j]; char h[160]; snprintf(h, 160, "%.3f->%.3f (+%.3f) it %d nodes %ld time %.1f%s", first, cur, cur - first, it, nodes.load(), secs() - t0, ok ? "" : " TIMEOUT"); info = h; return cur; }

int main(int argc, char **v) { // lagopt model dom w.txt out.txt seconds window_seconds threads
  m = readmod(v[1]); if (std::string(v[2]) != "-") { FILE *g = fopen(v[2], "r"); for (int j = 0; j < m.n; j++) if (fscanf(g, "%lf %lf", &m.l[j], &m.u[j]) != 2) return 1; fclose(g); }
  FILE *f = fopen(v[3], "r"); int K; if (!f || fscanf(f, "%d", &K) != 1) return 1; std::vector<Vec> co(K); std::vector<Fl> cont(K, Fl(m.n, 0)); VI par(K); for (int k = 0; k < K; k++) { int c; if (fscanf(f, "%d %d", &par[k], &c) != 2) return 1; while (c--) { int j, i; D x; if (fscanf(f, "%d %lf %d", &j, &x, &i) != 3) return 1; co[k][j] = x; cont[k][j] = !i; } }
  TH = atoi(v[7]); for (int j = 0; j < m.n; j++) UBG += m.c[j] * m.inc[j]; std::string inf; bundle(co, cont, 100000, atof(v[5]), atof(v[6]), inf); puts(inf.c_str());
  f = fopen(v[4], "w"); fprintf(f, "%d\n", K); for (int k = 0; k < K; k++) { fprintf(f, "%d %zu", par[k], co[k].size()); for (auto &e : co[k]) fprintf(f, " %d %.17g %d", e.first, e.second, !cont[k][e.first]); fprintf(f, "\n"); } fclose(f); }
