// Lagrangian decomposition over overlapping windows, with domain tightening against a target T.
// usage: lag model.txt windows.txt out.txt minutes threads winTL eps [tp delta period domout domin|- merges mergeTL]
// model.txt : n R nnz ; c l u per column ; rows "k b  j a ..." ; incumbent (n ints)
// windows.txt: K ; per window: nv  (j c)...
// Tightening (delta > 0, T = UB - delta): if c.x < T then every window value is below beta_K + G, G = T - Lvalid,
// so for each column and direction  sum_K max(0, |d_j^K| dev - (beta_K - z_K)) < G  over the windows K whose LP has j
// nonbasic on that side (z_K, d^K: window LP value and reduced costs); uncovered columns through their cost; then row propagation.
// Merging: two overlapping windows are replaced by their union (costs added) when its search finishes and the bound rises.
// Every feasible x with c.x < T lies in the domains written to domout, so min c.x >= min(T, bound computed on the domains).
#include "bb.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <mutex>
#include <string>
#include <map>
#include <tuple>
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
// activity-based bound propagation on all rows; false if some row cannot be satisfied
static bool prop(const Mod &m, std::vector<D> &l, std::vector<D> &u) {
  for (int pass = 0; pass < 100; pass++) { bool chg = false;
    for (int i = 0; i < m.R; i++) { D mx = 0; for (auto &q : m.row[i]) mx += std::max(q.second * l[q.first], q.second * u[q.first]); if (mx < m.b[i] - 1e-7) return false;
      for (auto &q : m.row[i]) { int j = q.first; D a = q.second, old = std::max(a * l[j], a * u[j]), need = m.b[i] - (mx - old);
        if (a > 0) { D t = std::ceil(need / a - 1e-7); if (t > l[j]) { l[j] = t; chg = true; } } else { D t = std::floor(need / a + 1e-7); if (t < u[j]) { u[j] = t; chg = true; } }
        if (l[j] > u[j]) return false; mx += std::max(a * l[j], a * u[j]) - old; } }
    if (!chg) break; }
  return true; }
int main(int argc, char **v) {
  Mod m = readmod(v[1]); D mins = atof(v[4]); int th = atoi(v[5]); D wtl = atof(v[6]), eps = atof(v[7]); FILE *f = fopen(v[2], "r"); int K; if (!f || fscanf(f, "%d", &K) != 1) return 1;
  D tp = argc > 8 ? atof(v[8]) : 1e-3, delta = argc > 9 ? atof(v[9]) : -1; int period = argc > 10 ? atoi(v[10]) : 0; const char *dout = argc > 11 ? v[11] : nullptr;
  int maxm = argc > 13 ? atoi(v[13]) : 0; D mtl = argc > 14 ? atof(v[14]) : 0;
  if (argc > 12 && std::string(v[12]) != "-") { FILE *g = fopen(v[12], "r"); if (g) { for (int j = 0; j < m.n; j++) if (fscanf(g, "%lf %lf", &m.l[j], &m.u[j]) != 2) return 1; fclose(g); puts("domains read"); } }
  std::vector<Win> W(K); std::vector<int> cnt(m.n, 0); std::vector<D> sum(m.n, 0.);
  for (auto &w : W) { int nv; if (fscanf(f, "%d", &nv) != 1) return 1; std::vector<int> cs(nv); std::vector<D> c(nv); for (int k = 0; k < nv; k++) { if (fscanf(f, "%d %lf", &cs[k], &c[k]) != 2) return 1; cnt[cs[k]]++; sum[cs[k]] += c[k]; } w = mkwin(m, cs, c); }
  for (auto &w : W) for (int k = 0; k < w.n; k++) w.c[k] += (m.c[w.col[k]] - sum[w.col[k]]) / cnt[w.col[k]]; // exact split
  D rest = 0; auto mkrest = [&] { rest = 0; for (int j = 0; j < m.n; j++) if (!cnt[j]) rest += std::min(m.c[j] * m.l[j], m.c[j] * m.u[j]); }; mkrest();
  D UB = 0; for (int j = 0; j < m.n; j++) UB += m.c[j] * m.inc[j]; D T = UB - delta;
  auto dsize = [&] { D s = 0; for (int j = 0; j < m.n; j++) s += m.u[j] - m.l[j]; return s; };
  printf("windows %d rest %.3f UB %.6f T %.6f domain %.0f\n", K, rest, UB, T, dsize()); for (auto &w : W) printf("(%d,%d) ", w.n, w.R()); puts("");
  auto T0 = std::chrono::steady_clock::now(); auto now = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); };
  // disaggregate proximal bundle: each window keeps patterns; the QP is solved by pairwise exchange
  std::vector<std::vector<std::vector<D>>> P(K); std::vector<std::vector<D>> la(K), ch(K), cn(K), xb(K); std::vector<D> val(K), vv(K), tm(K, 0.); std::vector<long> nd(K); std::vector<char> st(K); std::vector<std::vector<int>> pool(K);
  auto dot = [](const std::vector<D> &a, const std::vector<D> &b) { D z = 0; for (size_t i = 0; i < a.size(); i++) z += a[i] * b[i]; return z; };
  auto inbox = [&](int k, const std::vector<D> &p) { for (int j = 0; j < W[k].n; j++) if (p[j] < m.l[W[k].col[j]] || p[j] > m.u[W[k].col[j]]) return false; return true; };
  for (int k = 0; k < K; k++) { ch[k] = W[k].c; std::vector<D> p; for (int j : W[k].col) p.push_back(m.inc[j]); if (inbox(k, p)) P[k].push_back(p), la[k].push_back(1.); }
  D Lv = 0;
  auto oracle = [&](D tl) { std::vector<int> ord(K); for (int k = 0; k < K; k++) ord[k] = k; std::sort(ord.begin(), ord.end(), [&](int a, int b) { return tm[a] > tm[b]; }); std::atomic<int> nx(0); std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int q; (q = nx++) < K;) { int k = ord[q]; Win &w = W[k]; BB b(w); b.tl = tl; b.eps = eps; b.sbk = 4; for (int i : pool[k]) b.pool.push_back(i), b.inpool[i] = 1;
        D bv = INFD; int bi = -1; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(w.c, P[k][i]); if (z < bv) bv = z, bi = i; }
        if (bi >= 0) b.best = P[k][bi], b.cut = bv - eps; std::vector<std::vector<D>> nw; b.onsol = [&](const std::vector<D> &x, D) { nw.push_back(x); }; D t0 = now(); D r = b.run(); tm[k] = now() - t0; nd[k] = b.nodes; st[k] = b.stop || b.incomplete; vv[k] = r; val[k] = st[k] ? b.cut : r;
        for (size_t i = nw.size() > 6 ? nw.size() - 6 : 0; i < nw.size(); i++) P[k].push_back(nw[i]), la[k].push_back(0.); pool[k] = b.pool; if (pool[k].size() > 200) pool[k].resize(200); } });
    for (auto &t : ts) t.join(); D L = rest; Lv = rest; for (int k = 0; k < K; k++) L += val[k], Lv += vv[k];
    for (int k = 0; k < K; k++) { D s = 0; for (D q : la[k]) s += q; if (s <= 0 && !P[k].empty()) la[k].back() = 1.; else if (s > 0) for (D &q : la[k]) q /= s; }
    return L; };
  auto ns = [&] { int s = 0; for (char q : st) s += q; return s; };
  auto save = [&](D L) { FILE *o = fopen(v[3], "w"); fprintf(o, "%d %.9f %d %.9f\n", K, L, ns(), Lv); for (int k = 0; k < K; k++) { fprintf(o, "%d", W[k].n); for (int j = 0; j < W[k].n; j++) fprintf(o, " %d %.17g", W[k].col[j], ch[k][j]); fprintf(o, "\n"); } fclose(o); };
  auto savedom = [&] { if (!dout) return; FILE *o = fopen(dout, "w"); for (int j = 0; j < m.n; j++) fprintf(o, "%.0f %.0f\n", m.l[j], m.u[j]); fclose(o); };
  int rounds = 0; std::string od = dout ? std::string(dout).substr(0, std::string(dout).rfind('/') + 1) : std::string("./");
  auto savep = [&](const std::string &pth) { FILE *o = fopen(pth.c_str(), "w"); fprintf(o, "%d %.9f %d %.9f\n", K, Lv, ns(), Lv); for (int k = 0; k < K; k++) { fprintf(o, "%d", W[k].n); for (int j = 0; j < W[k].n; j++) fprintf(o, " %d %.17g", W[k].col[j], ch[k][j]); fprintf(o, "\n"); } fclose(o);
    FILE *g = fopen((pth.substr(0, pth.size() - 4) + ".dom").c_str(), "w"); for (int j = 0; j < m.n; j++) fprintf(g, "%.0f %.0f\n", m.l[j], m.u[j]); fclose(g); };
  // one tightening round at the current split ch; returns true if c.x < T is impossible
  auto tighten = [&]() -> bool { for (int k = 0; k < K; k++) W[k].c = ch[k];
    D Lo = oracle(3 * wtl); D G = T - Lv; rounds++;
    printf("%.0fs round %d gap %.3f valid-gap %.3f G %.3f unsolved %d domain %.0f\n", now(), rounds, UB - Lo, UB - Lv, G, ns(), dsize());
    for (int k = 0; k < K; k++) printf("[%d %s%.2f] ", k, st[k] ? "*" : "", val[k] - vv[k]); puts(""); fflush(stdout);
    savep(od + "r" + std::to_string(rounds) + ".lag");
    if (G <= 0) return true;
    struct E { int col; int side; D gap, d; };
    std::vector<D> nl = m.l, nu = m.u; std::vector<std::vector<E>> up(K); std::vector<char> inf(K, 0); std::atomic<int> nx(0); std::vector<std::thread> ts;
    for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int k; (k = nx++) < K;) { Win &w = W[k]; BB b(w); for (int i : pool[k]) b.pool.push_back(i), b.inpool[i] = 1; Node N; b.root(N); int s = b.lp(N, true);
        if (s == 2) { inf[k] = 1; continue; } D gap = std::max<D>(0, vv[k] - N.z); int n = w.n;
        for (int j = 0; j < n; j++) { int q = N.nb[j]; if (q >= n || N.l[q] == N.u[q]) continue; D dd = std::fabs(N.d[j]); if (dd < 1e-9) continue; up[k].push_back({w.col[q], N.up[j] ? 1 : 0, gap, dd}); } } });
    for (auto &t : ts) t.join(); for (int k = 0; k < K; k++) if (inf[k]) { printf("window %d infeasible on the domains\n", k); return true; }
    std::vector<std::vector<std::pair<D, D>>> agg(2 * m.n); for (auto &q : up) for (auto &e : q) agg[2 * e.col + e.side].push_back({e.gap, e.d});
    D tolG = G + 1e-6 + 1e-9 * std::fabs(G);
    for (int j = 0; j < m.n; j++) for (int sd = 0; sd < 2; sd++) { auto &a = agg[2 * j + sd]; if (a.empty()) continue; D rg = m.u[j] - m.l[j];
      auto fv = [&](D dev) { D z = 0; for (auto &q : a) z += std::max<D>(0, q.second * dev - q.first); return z; };
      if (fv(rg) < tolG) continue; D lo = 0, hi = rg; while (hi - lo > 1) { D mid = std::floor((lo + hi) / 2); if (fv(mid) < tolG) lo = mid; else hi = mid; }   // lo allowed, hi excluded
      if (sd) nl[j] = std::max(nl[j], m.u[j] - lo); else nu[j] = std::min(nu[j], m.l[j] + lo); }
    for (int j = 0; j < m.n; j++) if (!cnt[j] && m.c[j] != 0) { D mv = std::floor(G / std::fabs(m.c[j]) + 1e-7); if (m.c[j] < 0) nl[j] = std::max(nl[j], nu[j] - mv); else nu[j] = std::min(nu[j], nl[j] + mv); }
    for (int j = 0; j < m.n; j++) if (nl[j] > nu[j]) { printf("column %d empty\n", j); return true; }
    if (!prop(m, nl, nu)) { puts("propagation: infeasible"); return true; }
    int fx = 0, chg = 0; for (int j = 0; j < m.n; j++) { fx += nl[j] == nu[j]; chg += nl[j] != m.l[j] || nu[j] != m.u[j]; } m.l = nl; m.u = nu; mkrest(); savedom();
    for (int k = 0; k < K; k++) { std::vector<int> cs = W[k].col; W[k] = mkwin(m, cs, ch[k]); pool[k].clear(); std::vector<std::vector<D>> p2; std::vector<D> l2;
      for (size_t i = 0; i < P[k].size(); i++) if (inbox(k, P[k][i])) p2.push_back(P[k][i]), l2.push_back(la[k][i]); P[k] = p2; la[k] = l2; }
    printf("domains: changed %d fixed %d size %.0f rest %.3f\n", chg, fx, dsize(), rest); for (auto &w : W) printf("(%d,%d) ", w.n, w.R()); puts(""); fflush(stdout); return false; };
  // merge overlapping window pairs whose union finishes within mtl and raises the bound
  auto merge = [&]() { if (maxm <= 0) return 0; std::vector<std::tuple<int, int, int>> cand; std::vector<int> mk(m.n, -1);
    for (int a = 0; a < K; a++) { for (int j : W[a].col) mk[j] = a; for (int b = a + 1; b < K; b++) { int ov = 0; for (int j : W[b].col) ov += mk[j] == a; if (ov) cand.push_back({ov, a, b}); } }
    std::sort(cand.rbegin(), cand.rend()); std::vector<char> used(K, 0); std::vector<std::pair<int, int>> pr;
    for (auto &c : cand) { int a = std::get<1>(c), b = std::get<2>(c); if (used[a] || used[b] || st[a] || st[b]) continue; used[a] = used[b] = 1; pr.push_back({a, b}); if ((int)pr.size() >= maxm) break; }
    int P2 = pr.size(); std::vector<Win> MW(P2); std::vector<D> mr(P2); std::vector<char> mok(P2, 0); std::vector<std::vector<D>> mb(P2); std::atomic<int> nx(0); std::vector<std::thread> ts;
    for (int q = 0; q < P2; q++) { std::map<int, D> cc; int a = pr[q].first, b = pr[q].second; for (int j = 0; j < W[a].n; j++) cc[W[a].col[j]] += ch[a][j]; for (int j = 0; j < W[b].n; j++) cc[W[b].col[j]] += ch[b][j];
      std::vector<int> cs; std::vector<D> c; for (auto &e : cc) cs.push_back(e.first), c.push_back(e.second); MW[q] = mkwin(m, cs, c); }
    for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int q; (q = nx++) < P2;) { Win &w = MW[q]; BB b(w); b.tl = mtl; b.eps = eps; b.sbk = 4; std::vector<D> p; for (int j : w.col) p.push_back(m.inc[j]); bool ib = true;
        for (int j = 0; j < w.n; j++) ib &= p[j] >= w.l[j] && p[j] <= w.u[j]; if (ib) b.best = p, b.cut = dot(w.c, p) - eps; D r = b.run(); mr[q] = r; mok[q] = !b.stop && !b.incomplete; mb[q] = b.best; } });
    for (auto &t : ts) t.join(); std::vector<char> gone(K, 0); std::vector<Win> NW; std::vector<std::vector<D>> NC, NP; int acc = 0;
    for (int q = 0; q < P2; q++) { int a = pr[q].first, b = pr[q].second; D gain = mr[q] - vv[a] - vv[b]; printf("merge %d+%d (%d cols %d rows) %s gain %.3f\n", a, b, MW[q].n, MW[q].R(), mok[q] ? "solved" : "unsolved", mok[q] ? gain : 0.);
      if (mok[q] && gain > 0.05 && !mb[q].empty()) { gone[a] = gone[b] = 1; NW.push_back(MW[q]); NC.push_back(MW[q].c); NP.push_back(mb[q]); acc++; } }
    if (!acc) return 0;
    std::vector<Win> W2; std::vector<std::vector<std::vector<D>>> P3; std::vector<std::vector<D>> la2, ch2; std::vector<std::vector<int>> pool2; std::vector<D> tm2;
    for (int k = 0; k < K; k++) if (!gone[k]) W2.push_back(W[k]), P3.push_back(P[k]), la2.push_back(la[k]), ch2.push_back(ch[k]), pool2.push_back(pool[k]), tm2.push_back(tm[k]);
    for (size_t q = 0; q < NW.size(); q++) W2.push_back(NW[q]), P3.push_back({NP[q]}), la2.push_back({1.}), ch2.push_back(NC[q]), pool2.push_back({}), tm2.push_back(mtl);
    W = W2; P = P3; la = la2; ch = ch2; pool = pool2; tm = tm2; K = W.size(); cn.assign(K, {}); xb.assign(K, {}); val.assign(K, 0); vv.assign(K, 0); nd.assign(K, 0); st.assign(K, 0);
    std::fill(cnt.begin(), cnt.end(), 0); for (auto &w : W) for (int j : w.col) cnt[j]++; mkrest();
    printf("merged %d pairs: %d windows\n", acc, K); for (auto &w : W) printf("(%d,%d) ", w.n, w.R()); puts(""); fflush(stdout); return acc; };
  D cur = oracle(wtl); save(cur); printf("%.0fs start gap %.3f valid-gap %.3f unsolved %d\n", now(), UB - cur, UB - Lv, ns());
  auto dotight = [&] { if (tighten()) { printf("CLOSED_FLOAT round %d: no solution below T on the derived domains\n", rounds); save(cur); fflush(stdout); return true; } cur = oracle(wtl); if (merge()) cur = oracle(wtl); save(cur); printf("%.0fs after round %d gap %.3f valid-gap %.3f unsolved %d\n", now(), rounds, UB - cur, UB - Lv, ns()); fflush(stdout); return false; };
  if (delta > 0 && dotight()) return 0;
  for (int it = 1; now() < mins * 60; it++) {
    std::vector<D> av(m.n, 0.); for (int k = 0; k < K; k++) { xb[k].assign(W[k].n, 0.); for (size_t i = 0; i < P[k].size(); i++) if (la[k][i] > 0) for (int j = 0; j < W[k].n; j++) xb[k][j] += la[k][i] * P[k][i][j]; for (int j = 0; j < W[k].n; j++) av[W[k].col[j]] += xb[k][j] / cnt[W[k].col[j]]; }
    for (int sw = 0; sw < 20000; sw++) { D gapq = 0; for (int k = 0; k < K; k++) { Win &w = W[k]; int n = w.n; cn[k].resize(n); for (int j = 0; j < n; j++) cn[k][j] = ch[k][j] + tp * (xb[k][j] - av[w.col[j]]);
        int lo = 0, hi = -1; D zl = 1e300, zh = -1e300; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(cn[k], P[k][i]); if (z < zl) zl = z, lo = i; if (la[k][i] > 1e-12 && z > zh) zh = z, hi = i; }
        if (hi < 0 || lo == hi || zh - zl < 1e-6) continue; gapq += (zh - zl) * la[k][hi]; D q = 0; for (int j = 0; j < n; j++) { D e = P[k][lo][j] - P[k][hi][j]; q += e * e * (1 - 1. / cnt[w.col[j]]); }
        D s = std::min(la[k][hi], q > 0 ? (zh - zl) / (tp * q) : 1e9); la[k][lo] += s; la[k][hi] -= s; for (int j = 0; j < n; j++) { D e = s * (P[k][lo][j] - P[k][hi][j]); xb[k][j] += e; av[w.col[j]] += e / cnt[w.col[j]]; } }
      if (gapq < 0.02) break; }
    D md = rest, nn = 0; for (int k = 0; k < K; k++) { D z = 1e300; for (int j = 0; j < W[k].n; j++) { D e = xb[k][j] - av[W[k].col[j]]; nn += e * e; cn[k][j] = ch[k][j] + tp * e; } for (auto &p : P[k]) z = std::min(z, dot(cn[k], p)); md += z; W[k].c = cn[k]; }
    D L = oracle(wtl), pr = md - cur; bool ser = L - cur > 0.1 * pr; D ot = tp; if (ser) { cur = L; ch = cn; save(cur); if (L > md - 0.5 * pr) tp *= 1.6; } else if (L < cur - pr) tp *= 0.6;
    D mt = 0, tt = 0; size_t np = 0; for (int k = 0; k < K; k++) { mt = std::max(mt, tm[k]); tt += tm[k]; np += P[k].size(); if (P[k].size() > 150) { for (size_t i = 1; i < P[k].size() && P[k].size() > 110;) if (la[k][i] <= 1e-12) { P[k].erase(P[k].begin() + i); la[k].erase(la[k].begin() + i); } else i++; } }
    printf("%.0fs it %d %s gap %.3f (trial %.3f model %.3f) unsolved %d maxt %.1f tot %.1f pats %zu |e| %.1f t %.2g\n", now(), it, ser ? "S" : "-", UB - cur, UB - L, UB - md, ns(), mt, tt, np, std::sqrt(nn), ot);
    if (it % 20 == 0) { for (int k = 0; k < K; k++) printf("[%d t%.1f n%ld%s] ", k, tm[k], nd[k], st[k] ? "*" : ""); puts(""); } fflush(stdout);
    bool stall = pr < 0.05 && !ser;
    if (delta > 0 && ((period > 0 && it % period == 0) || stall)) { if (dotight()) return 0; continue; }
    if (stall) { if (std::sqrt(nn) < 1) break; tp *= 4; }
  }
}
