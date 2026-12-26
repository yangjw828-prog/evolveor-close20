// Small dense bounded dual simplex + depth-first branch and bound for windows of the grid model.
// min c.x + c0, x integer in [l,u], rows a.x >= b (generated lazily).
#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>
#include <functional>
#include <chrono>
typedef double D;
static const D INFD = std::numeric_limits<D>::infinity();
struct Win {                       // a window problem
  int n = 0; std::vector<int> col; // global column ids
  std::vector<D> c, l, u; D c0 = 0; std::vector<char> ci;   // ci: 1 = continuous (never branched)
  bool cont(int k) const { return !ci.empty() && ci[k]; }
  std::vector<int> rs, ri; std::vector<D> rv, b; std::vector<int> rid; // CSR rows
  int R() const { return (int)b.size(); }
};
struct Node {                      // tableau: n nonbasic columns, m basic rows
  int m = 0; std::vector<int> bas, nb, pos; // pos[var] = -1-r if basic in row r, slot j if nonbasic (structurals only)
  std::vector<char> up; std::vector<D> T, v, d, l, u, x; D z = 0;
};
struct BB {
  const Win &w; int n; D cutv = INFD; D &cut; D eps = 1e-9; long nodes = 0, piv = 0; long maxnodes = -1; double tl = 1e18; bool stop = false;
  std::vector<int> pool; std::vector<char> inpool; std::vector<D> best; std::vector<std::vector<D>> sols; bool enumerate = false; size_t maxsols = 0;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  int infr = -1; bool infbelow = false; bool fixing = true; // last infeasible tableau row; reduced-cost fixing switch
  D openb = INFD;                  // smallest bound of nodes left open when stopped
  D ptol = 1e-7; long numfail = 0; bool incomplete = false;    // pivot tolerance; nodes whose LP could not be trusted even after a rebuild
  std::function<void(const std::vector<D>&, D)> onsol;
  std::function<bool(const Node&, bool, bool)> onleaf;   // pruned node, infeasible?, fresh tableau? ; false = proof rejected
  BB(const Win &w_, D *shared = nullptr) : w(w_), n(w_.n), cut(shared ? *shared : cutv), inpool(w_.R(), 0) {}
  // leaf mode: columns flagged in mf must be fixed; then leaf(N) returns the exact value of the box
  std::vector<char> mf; std::function<D(Node &)> leaf; const std::chrono::steady_clock::time_point *dead = nullptr; struct Timeout {}; int sfirst = 1; bool newbest = false; bool mfixed(const Node &N) const { for (int k = 0; k < n; k++) if (mf[k] && N.l[k] < N.u[k]) return false; return true; }
  void root(Node &N) {
    N.nb.resize(n); N.pos.resize(n); N.up.assign(n, 0); N.d = w.c; N.l = w.l; N.u = w.u; N.x.resize(n); N.z = w.c0; N.m = 0;
    for (int j = 0; j < n; j++) { N.nb[j] = j; N.pos[j] = j; N.up[j] = w.c[j] < 0; N.z += w.c[j] * (N.up[j] ? w.u[j] : w.l[j]); }
  }
  D nbval(const Node &N, int j) const { int k = N.nb[j]; return k >= n ? 0 : N.up[j] ? N.u[k] : N.l[k]; }
  void getx(Node &N) const { for (int j = 0; j < n; j++) if (N.nb[j] < n) N.x[N.nb[j]] = nbval(N, j); for (int r = 0; r < N.m; r++) if (N.bas[r] < n) N.x[N.bas[r]] = N.v[r]; }
  D act(const Node &N, int i) const { D s = -w.b[i]; for (int k = w.rs[i]; k < w.rs[i + 1]; k++) s += w.rv[k] * N.x[w.ri[k]]; return s; }
  void addrow(Node &N, int i, D val) const {
    int m = N.m; N.T.resize((size_t)(m + 1) * n); D *t = &N.T[(size_t)m * n]; std::fill(t, t + n, 0.);
    for (int k = w.rs[i]; k < w.rs[i + 1]; k++) { int p = N.pos[w.ri[k]]; D a = w.rv[k]; if (p >= 0) t[p] += a; else { const D *s = &N.T[(size_t)(-1 - p) * n]; for (int j = 0; j < n; j++) t[j] += a * s[j]; } }
    N.bas.push_back(n + i); N.v.push_back(val); N.m++;
  }
  void droprow(Node &N, int r) const { // remove a basic slack row
    int m = N.m - 1; if (r != m) { std::copy(&N.T[(size_t)m * n], &N.T[(size_t)m * n] + n, &N.T[(size_t)r * n]); N.bas[r] = N.bas[m]; N.v[r] = N.v[m]; if (N.bas[r] < n) N.pos[N.bas[r]] = -1 - r; }
    N.bas.pop_back(); N.v.pop_back(); N.m--; N.T.resize((size_t)N.m * n);
  }
  D lo(const Node &N, int k) const { return k < n ? N.l[k] : 0; }
  D hi(const Node &N, int k) const { return k < n ? N.u[k] : INFD; }
  void move(Node &N, int j, D dl) const { for (int i = 0; i < N.m; i++) N.v[i] += N.T[(size_t)i * n + j] * dl; N.z += N.d[j] * dl; }
  // weak-duality bound recomputed from the original data with the node's row multipliers (independent of tableau drift)
  D wdual(const Node &N) const { std::vector<D> d(w.c); D z = w.c0; for (int j = 0; j < n; j++) { int k = N.nb[j]; if (k < n) continue; D y = N.d[j]; if (y <= 0) continue; int i = k - n; z += y * w.b[i]; for (int q = w.rs[i]; q < w.rs[i + 1]; q++) d[w.ri[q]] -= y * w.rv[q]; }
    for (int j = 0; j < n; j++) z += d[j] > 0 ? d[j] * N.l[j] : d[j] * N.u[j]; return z; }
  // returns 0 optimal, 1 cut off, 2 infeasible, 3 numerically unreliable tableau
  int dual(Node &N) {
    std::vector<std::pair<D, int>> cd; D tol = 1e-7 * (1 + std::fabs(N.z));
    for (int it = 0; it < 5000; it++) {
      if (N.z >= cut) { D zs = wdual(N); if (zs >= cut) return 1; if (std::fabs(zs - N.z) > tol) return 3; }
      int r = -1; D worst = 1e-7; bool below = false;
      for (int i = 0; i < N.m; i++) { int k = N.bas[i]; D a = lo(N, k) - N.v[i], b2 = N.v[i] - hi(N, k); if (a > worst) worst = a, r = i, below = true; if (b2 > worst) worst = b2, r = i, below = false; }
      if (r < 0) { D zs = wdual(N); if (std::fabs(zs - N.z) > tol) return 3; N.z = zs; return zs >= cut ? 1 : 0; }
      const D *t = &N.T[(size_t)r * n]; cd.clear(); D sg = below ? 1 : -1;
      for (int j = 0; j < n; j++) { int k = N.nb[j]; if (k < n && N.l[k] == N.u[k]) continue; D a = sg * t[j] * (N.up[j] ? -1 : 1); if (a > ptol) cd.push_back({std::fabs(N.d[j]) / a, j}); }
      D need = worst; int e = -1; std::make_heap(cd.begin(), cd.end(), std::greater<>());
      while (!cd.empty()) {
        std::pop_heap(cd.begin(), cd.end(), std::greater<>()); int j = cd.back().second; D rt = cd.back().first; cd.pop_back();
        // among near ties prefer the larger pivot
        while (!cd.empty() && cd.front().first <= rt + 1e-12) { int j2 = cd.front().second; if (std::fabs(t[j2]) > std::fabs(t[j])) { std::pop_heap(cd.begin(), cd.end(), std::greater<>()); cd.back() = {rt, j}; std::push_heap(cd.begin(), cd.end(), std::greater<>()); j = j2; } else break; }
        int k = N.nb[j]; D rg = hi(N, k) - lo(N, k);
        if (rg * std::fabs(t[j]) < need) { need -= rg * std::fabs(t[j]); move(N, j, N.up[j] ? -rg : rg); N.up[j] ^= 1; } else { e = j; break; }
      }
      if (e < 0) { infr = r; infbelow = below; return 2; }
      piv++; int lv = N.bas[r], en = N.nb[e]; D target = below ? lo(N, lv) : hi(N, lv), p = t[e], dl = (target - N.v[r]) / p, xe = nbval(N, e) + dl; move(N, e, dl);
      D *tr = &N.T[(size_t)r * n]; D ip = 1 / p; for (int j = 0; j < n; j++) tr[j] *= -ip; tr[e] = ip;
      for (int i = 0; i < N.m; i++) if (i != r) { D *q = &N.T[(size_t)i * n]; D f = q[e]; if (std::fabs(f) < 1e-14) { q[e] = 0; continue; } q[e] = 0; for (int j = 0; j < n; j++) q[j] += f * tr[j]; }
      { D f = N.d[e]; N.d[e] = 0; for (int j = 0; j < n; j++) N.d[j] += f * tr[j]; }
      N.bas[r] = en; N.v[r] = xe; if (en < n) N.pos[en] = -1 - r; N.nb[e] = lv; N.up[e] = !below; if (lv < n) N.pos[lv] = e;
      for (int j = 0; j < n; j++) { if (N.up[j] ? N.d[j] > 0 : N.d[j] < 0) N.d[j] = 0; }   // clean tiny dual noise
    }
    return 0;
  }
  int lp(Node &N, bool full = false) { // solve with row generation from the pool
    D zp = -INFD; for (int round = 0;; round++) {
      if (round > 400) return 3; int s = dual(N); if (s) return s;
      if (N.z > zp + 1e-9 * (1 + std::fabs(N.z))) { for (int r = N.m - 1; r >= 0; r--) if (N.bas[r] >= n && N.v[r] > 1e-6) droprow(N, r); } zp = std::max(zp, N.z);
      getx(N); int add = 0; std::vector<char> have; std::vector<std::pair<D, int>> vi;
      for (int i : pool) { D a = act(N, i); if (a < -1e-7) vi.push_back({a, i}); }
      if (vi.empty() && full) for (int i = 0; i < w.R(); i++) if (!inpool[i]) { D a = act(N, i); if (a < -1e-7) vi.push_back({a, i}); }
      if (vi.empty()) return 0;
      std::sort(vi.begin(), vi.end()); for (auto &q : vi) { bool dup = false; for (int r = 0; r < N.m; r++) if (N.bas[r] == n + q.second) dup = true; for (int j = 0; j < n && !dup; j++) if (N.nb[j] == n + q.second) dup = true;
        if (dup) continue; if (!inpool[q.second]) inpool[q.second] = 1, pool.push_back(q.second); addrow(N, q.second, q.first); if (++add >= 5) break; }
      if (!add) return 0;
    }
  }
  long hd[400] = {0}, hv[2000] = {0}; int dep = 0; int sbk = 8;                      // strong branching candidates (0: penalties only)
  int pick(const Node &N, D &fl, bool &downfirst) {
    struct C { D s; int r; bool df; }; std::vector<C> cs; D g = cut < INFD ? cut - N.z : 1e6;
    for (int r = 0; r < N.m; r++) { int k = N.bas[r]; if (k >= n || w.cont(k)) continue; D f = N.v[r] - std::floor(N.v[r]); if (f < 1e-6 || f > 1 - 1e-6) continue;
      const D *t = &N.T[(size_t)r * n]; D dn = 1e9, uq = 1e9, ds = 1e9, us = 1e9, md = 1e9, mu = 1e9;
      for (int j = 0; j < n; j++) { int q = N.nb[j]; if (q < n && N.l[q] == N.u[q]) continue; D a = t[j] * (N.up[j] ? -1 : 1); if (std::fabs(a) < 1e-9) continue; D dd = std::fabs(N.d[j]);
        if (a < 0) { D pn = f * dd / -a; dn = std::min(dn, pn); if (q < n) md = std::min(md, dd); else ds = std::min(ds, pn); } else { D pn = (1 - f) * dd / a; uq = std::min(uq, pn); if (q < n) mu = std::min(mu, dd); else us = std::min(us, pn); } }
      dn = std::min(ds, std::max(dn, md)); uq = std::min(us, std::max(uq, mu)); bool df = dn <= uq; dn = std::min(dn, g); uq = std::min(uq, g);
      cs.push_back({std::max(dn, 1e-4) * std::max(uq, 1e-4) + 1e-6 * std::min(f, 1 - f), r, df}); }
    if (cs.empty()) return -1;
    if (leaf && sfirst) { size_t o = 0; for (auto &q : cs) if (mf[N.bas[q.r]]) std::swap(cs[o++], cs[&q - &cs[0]]); if (o) cs.resize(o); else if (!mfixed(N)) return -1; }
    std::sort(cs.begin(), cs.end(), [](const C &x, const C &y) { return x.s > y.s; }); int b = 0;
    if (sbk > 1 && cs.size() > 1) { D bs = -1; int lim = std::min<int>(sbk, cs.size());
      for (int q = 0; q < lim; q++) { D ch[2]; int k = N.bas[cs[q].r]; D f = std::floor(N.v[cs[q].r]);
        for (int e = 0; e < 2; e++) { Node M = N; if (e) M.l[k] = f + 1; else M.u[k] = f; int st = dual(M); ch[e] = st ? g : std::min(g, M.z - N.z); }
        D sc = std::max(ch[0], 1e-6) * std::max(ch[1], 1e-6); if (ch[0] >= g || ch[1] >= g) sc = 1e12 + std::min(ch[0], ch[1]); if (sc > bs) bs = sc, b = q, cs[q].df = ch[0] <= ch[1]; else cs[q].df = ch[0] <= ch[1];
        if (sc >= 1e12 + g) break; } }
    downfirst = cs[b].df; fl = std::floor(N.v[cs[b].r]); return cs[b].r;
  }
  std::function<void(int, D, bool)> onbranch;              // column, floor value, down child first
  std::function<bool(const Node&, int, D, D)> onfix;     // reduced-cost fixing: column, excluded range ; false = keep the box
  void tighten(Node &N) const { if (cut == INFD || !fixing) return; D g = cut - N.z; for (int j = 0; j < n; j++) { int k = N.nb[j]; if (k >= n) continue; D dd = std::fabs(N.d[j]); if (dd < 1e-9) continue; D mv = std::floor(g / dd + 1e-9); if (mv < N.u[k] - N.l[k]) {
        if (onfix && !(N.up[j] ? onfix(N, k, N.l[k], N.u[k] - mv - 1) : onfix(N, k, N.l[k] + mv + 1, N.u[k]))) continue;
        if (N.up[j]) N.l[k] = N.u[k] - mv; else N.u[k] = N.l[k] + mv; } } }
  void rec(Node &N, bool fresh = false) { // fresh: tableau rebuilt from the original data
    nodes++; if (dead && (nodes & 63) == 0 && std::chrono::steady_clock::now() > *dead) throw Timeout(); if (stop) { openb = std::min(openb, N.z); return; }
    if ((maxnodes > 0 && nodes > maxnodes) || ((nodes & 255) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > tl)) { stop = true; openb = std::min(openb, N.z); return; }
    int s = lp(N); D fl = 0; bool df = true; int r = -1; if (!s && leaf) tighten(N);
    if (!s) { r = pick(N, fl, df); if (r < 0) { s = lp(N, true); if (!s) r = pick(N, fl, df); } }
    if (!s && leaf && r >= 0 && mfixed(N)) { s = lp(N, true); if (!s) { D v = leaf(N); if (v >= cut) return; r = pick(N, fl, df); } }
    if (s == 3) { if (!fresh) { Node M; root(M); for (int k = 0; k < n; k++) if (N.l[k] != M.l[k] || N.u[k] != M.u[k]) setb(M, k, N.l[k], N.u[k]); rec(M, true); return; }
      numfail++; D zb = wdual(N); if (zb >= cut) { if (onleaf) onleaf(N, false, true); return; }   // unreliable LP even from scratch: keep its (valid) dual bound and split anyway
      getx(N); int p = -1; D bf = 1e-3; for (int k = 0; k < n; k++) if (!w.cont(k) && N.l[k] < N.u[k]) { D f = N.x[k] - std::floor(N.x[k]); f = std::min(f, 1 - f); if (f > bf) bf = f, p = k; }
      if (p < 0) for (int k = 0; k < n; k++) if (!w.cont(k) && N.u[k] - N.l[k] > 0 && (p < 0 || N.u[k] - N.l[k] > N.u[p] - N.l[p])) p = k;
      if (p < 0) { incomplete = true; openb = std::min(openb, zb); return; }
      D x = bf > 1e-3 ? std::floor(N.x[p]) : std::floor((N.l[p] + N.u[p]) / 2); x = std::min(std::max(x, N.l[p]), N.u[p] - 1); if (onbranch) onbranch(p, x, true);
      for (int e = 0; e < 2; e++) { Node M; root(M); for (int k = 0; k < n; k++) { D a = N.l[k], c = N.u[k]; if (k == p) { if (e) a = x + 1; else c = x; } if (a != M.l[k] || c != M.u[k]) setb(M, k, a, c); } rec(M, false); }
      return; }
    if (s) { if (onleaf && !onleaf(N, s == 2, fresh)) { if (fresh) return; Node M; root(M); for (int k = 0; k < n; k++) if (N.l[k] != M.l[k] || N.u[k] != M.u[k]) setb(M, k, N.l[k], N.u[k]); rec(M, true); } return; }
    if (r < 0) { // integral
      for (int k = 0; k < n; k++) if (!w.cont(k)) N.x[k] = std::rint(N.x[k]);
      if (leaf) { int p = -1, pb = -1; for (int k = 0; k < n; k++) if (mf[k] && N.l[k] < N.u[k]) { if (N.pos[k] < 0) pb = k; else p = k; } if (pb >= 0) p = pb;
        if (p < 0) { D v = leaf(N); if (v < cut) { cut = v; best = N.x; newbest = true; } return; }
        D val = N.x[p], L = N.l[p], U = N.u[p]; { Node M = N; setb(M, p, val, val); rec(M); } if (val > L) { Node M = N; setb(M, p, L, val - 1); rec(M); } if (val < U) { setb(N, p, val + 1, U); rec(N); } return; }
      if (onsol) onsol(N.x, N.z);
      if (!enumerate) { best = N.x; cut = N.z - eps; return; }
      int p = -1; for (int k = 0; k < n; k++) if (N.l[k] < N.u[k]) { int q = N.pos[k]; if (q < 0) { p = k; break; } }  // enumeration: split off this value
      if (p < 0) for (int k = 0; k < n; k++) if (N.l[k] < N.u[k]) { p = k; break; }
      if (p < 0) { sols.push_back(N.x); if (maxsols && sols.size() >= maxsols) stop = true; return; }
      D val = N.x[p]; D L = N.l[p], U = N.u[p];
      { Node M = N; setb(M, p, val, val); rec(M); }
      if (val > L) { Node M = N; setb(M, p, L, val - 1); rec(M); }
      if (val < U) { setb(N, p, val + 1, U); rec(N); }
      return;
    }
    int k = N.bas[r]; hv[k]++; tighten(N); if (onbranch) onbranch(k, fl, df); Node M = N; dep++;
    if (df) { M.u[k] = std::min(M.u[k], fl); rec(M); N.l[k] = std::max(N.l[k], fl + 1); rec(N); } else { M.l[k] = std::max(M.l[k], fl + 1); rec(M); N.u[k] = std::min(N.u[k], fl); rec(N); } dep--;
  }
  void setb(Node &N, int k, D a, D b2) const { int p = N.pos[k]; if (p >= 0) { D o = nbval(N, p); N.l[k] = a; N.u[k] = b2; D nw = N.up[p] ? b2 : a; if (nw != o) move(N, p, nw - o); } else N.l[k] = a, N.u[k] = b2; }
  // minimise; returns proven lower bound
  D run() { Node N; root(N); rec(N); return stop || incomplete ? std::min(openb, cut) : cut; }
};
