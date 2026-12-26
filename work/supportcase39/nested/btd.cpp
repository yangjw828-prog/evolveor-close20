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
static D bundle(std::vector<Vec> &co, const std::vector<Fl> &cont, int maxit, D tl, D tlo, std::string &info) { // two windows, proximal bundle on common columns
  int K = co.size(); std::vector<Win> W; for (int k = 0; k < K; k++) W.push_back(build(co[k], &cont[k])); VI cnt(m.n, 0); for (auto &w : W) for (int j : w.col) cnt[j]++; D tp = 1e-3; double t0 = secs(); bool ok = true;
  std::vector<std::vector<std::vector<D>>> P(K); std::vector<std::vector<D>> la(K), ch(K), cn(K), xb(K); std::vector<VI> pool(K); long nodes = 0;
  for (int k = 0; k < K; k++) { ch[k] = W[k].c; bool ib = true; std::vector<D> p; for (int j = 0; j < W[k].n; j++) { D x = m.inc[W[k].col[j]]; p.push_back(x); ib &= x >= W[k].l[j] && x <= W[k].u[j]; } if (ib) P[k].push_back(p), la[k].push_back(1.); }
  auto oracle = [&] { D L = 0; for (int k = 0; k < K; k++) { Win &w = W[k]; BB b(w); b.tl = tlo; b.eps = 0.02; b.sbk = 4; for (int i : pool[k]) b.pool.push_back(i), b.inpool[i] = 1; D bv = INFD; int bi = -1; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(w.c, P[k][i]) + w.c0; if (z < bv) bv = z, bi = i; } if (bi >= 0) b.best = P[k][bi], b.cut = bv - b.eps; std::vector<std::vector<D>> nw; b.onsol = [&](const std::vector<D> &x, D) { nw.push_back(x); }; D r = b.run(); nodes += b.nodes; if (b.stop || b.incomplete) ok = false; L += r; for (size_t i = nw.size() > 6 ? nw.size() - 6 : 0; i < nw.size(); i++) P[k].push_back(nw[i]), la[k].push_back(0.); pool[k] = b.pool; if (pool[k].size() > 200) pool[k].resize(200); }
    for (int k = 0; k < K; k++) { D s = 0; for (D q : la[k]) s += q; if (s <= 0 && !P[k].empty()) la[k].back() = 1.; else if (s > 0) for (D &q : la[k]) q /= s; } return L; };
  D cur = oracle(), first = cur; int it = 1; for (; it <= maxit && secs() - t0 < tl && ok; it++) { std::vector<D> av(m.n, 0.); for (int k = 0; k < K; k++) { xb[k].assign(W[k].n, 0.); for (size_t i = 0; i < P[k].size(); i++) if (la[k][i] > 0) for (int j = 0; j < W[k].n; j++) xb[k][j] += la[k][i] * P[k][i][j]; for (int j = 0; j < W[k].n; j++) av[W[k].col[j]] += xb[k][j] / cnt[W[k].col[j]]; }
    for (int sw = 0; sw < 20000; sw++) { D gq = 0; for (int k = 0; k < K; k++) { int n = W[k].n; cn[k].resize(n); for (int j = 0; j < n; j++) cn[k][j] = ch[k][j] + tp * (xb[k][j] - av[W[k].col[j]]); int lo = 0, hi = -1; D zl = 1e300, zh = -1e300; for (size_t i = 0; i < P[k].size(); i++) { D z = dot(cn[k], P[k][i]); if (z < zl) zl = z, lo = i; if (la[k][i] > 1e-12 && z > zh) zh = z, hi = i; }
        if (hi < 0 || lo == hi || zh - zl < 1e-6) continue; gq += (zh - zl) * la[k][hi]; D q = 0; for (int j = 0; j < n; j++) { D e = P[k][lo][j] - P[k][hi][j]; q += e * e * (1 - 1. / cnt[W[k].col[j]]); } D s = std::min(la[k][hi], q > 0 ? (zh - zl) / (tp * q) : 1e9); la[k][lo] += s; la[k][hi] -= s; for (int j = 0; j < n; j++) { D e = s * (P[k][lo][j] - P[k][hi][j]); xb[k][j] += e; av[W[k].col[j]] += e / cnt[W[k].col[j]]; } } if (gq < 0.005) break; }
    D md = 0, nn = 0; auto old = ch; for (int k = 0; k < K; k++) { D z = 1e300; for (int j = 0; j < W[k].n; j++) { D e = xb[k][j] - av[W[k].col[j]]; nn += e * e; cn[k][j] = ch[k][j] + tp * e; } for (auto &p : P[k]) z = std::min(z, dot(cn[k], p)); md += z + W[k].c0; W[k].c = cn[k]; }
    D L = oracle(), pr = md - cur; if (!ok) break; bool ser = L - cur > 0.1 * pr; if (ser) { cur = L; ch = cn; if (L > md - 0.5 * pr) tp *= 1.6; } else if (L < cur - pr) tp *= 0.6;
    for (int k = 0; k < K; k++) if (P[k].size() > 100) for (size_t i = 1; i < P[k].size() && P[k].size() > 70;) if (la[k][i] <= 1e-12) P[k].erase(P[k].begin() + i), la[k].erase(la[k].begin() + i); else i++;
    if (pr < 0.05) { if (nn < 1) break; tp *= 3; } }
  for (int k = 0; k < K; k++) for (int j = 0; j < W[k].n; j++) co[k][W[k].col[j]] = ch[k][j]; char h[160]; snprintf(h, 160, "%.3f->%.3f (+%.3f) it %d nodes %ld time %.1f%s", first, cur, cur - first, it, nodes, secs() - t0, ok ? "" : " TIMEOUT"); info = h; return cur; }
struct Memo { D lb = -INFD; bool ex = false; };
typedef std::unordered_map<std::string, Memo> MM;
struct Tn { int par = -1; VI mem, Q, S, E, own, ch, sub, Hs, Hp, l, r; Fl inE, inC; Vec c; D v = 0; bool ok = false; };
static std::vector<Tn> S; static int G;
struct Stage { Win W; VI ctx; std::vector<D> ct; D ct0 = 0; Fl mf; std::vector<std::vector<std::pair<int, int>>> sc; VI pool; std::vector<std::pair<int, D>> up; std::shared_ptr<MM> memo; long calls = 0, nodes = 0, leaves = 0; std::vector<int> fp; };
struct Prob { int t; std::map<int, Stage> st; std::chrono::steady_clock::time_point dead; bool track = false; std::map<int, D> sol; std::vector<D> xp; };
static void mkstage(Prob &P, int q) { Stage &s = P.st[q]; const Vec &C = S[P.t].c; bool top = q == P.t; Vec w; Fl cont(m.n, 1), g(m.n, 0), deep(m.n, 0);
  if (top) w = C; else for (int j : S[q].E) { auto it = C.find(j); if (it != C.end()) w[j] = it->second; }
  auto gcol = [&](int j) { for (int c : S[q].ch) if (S[c].inE[j]) return false; return true; }; std::vector<char> inSc(m.n, 0); for (int c : S[q].ch) for (int j : S[c].S) inSc[j] = 1;
  std::vector<D> ct(m.n, 0.); for (auto &e : w) if (gcol(e.first)) { ct[e.first] = e.second; if (m.l[e.first] == m.u[e.first]) s.ct0 += e.second * m.l[e.first]; }
  D c0 = 0; Vec up; for (int c : S[q].ch) { c0 += S[c].v; for (auto &e : S[c].c) if (top || S[q].inC[e.first]) w[e.first] -= e.second; else up[e.first] -= e.second; } for (auto &e : up) if (m.l[e.first] == m.u[e.first]) c0 += e.second * m.l[e.first]; else if (e.second != 0) s.up.push_back(e);
  for (int j : S[q].own) w[j] += 0; for (int j : S[q].S) w[j] += 0; for (int j : S[q].own) cont[j] = 0; for (int j : S[q].S) cont[j] = 0;
  for (auto it = w.begin(); it != w.end();) if (std::fabs(it->second) < 1e-10 && cont[it->first] && !(top && !S[q].inC[it->first])) it = w.erase(it); else ++it;
  for (auto &e : w) { if (gcol(e.first)) { if (!inSc[e.first]) g[e.first] = 1; } else deep[e.first] = 1; }
  s.W = build(w, &cont, &g, &deep, top && S[q].par >= 0 ? &S[S[q].par].inC : nullptr); s.W.c0 += c0; VI pos(m.n, -1); for (int j = 0; j < s.W.n; j++) pos[s.W.col[j]] = j; if (!top) for (int j : S[q].S) if (pos[j] >= 0) s.ctx.push_back(pos[j]);
  for (int j = 0; j < s.W.n; j++) s.ct.push_back(ct[s.W.col[j]]), s.mf.push_back(inSc[s.W.col[j]]);
  for (int c : S[q].ch) { std::vector<std::pair<int, int>> v; for (int j : S[c].S) if (pos[j] >= 0) v.push_back({pos[j], 0}); s.sc.push_back(v); } }
static int SB = (int)EV("SBK", 4), SF = (int)EV("SF", 1);
static std::string mkkey(const std::vector<D> &x) { std::string k(x.size(), 0); for (size_t i = 0; i < x.size(); i++) k[i] = (char)(int)x[i]; return k; }
static D solve(Prob &P, int q, const std::vector<D> &fix, D theta, Prob *ext = nullptr) { // fix: values of the context columns (template order). returns min(theta, value) or better bound
  Stage &s = P.st[q]; bool top = q == P.t; std::string key; Memo *me = nullptr; if (!top) { key = mkkey(fix); me = &(*s.memo)[key]; if (!P.track && (me->ex || me->lb >= theta)) return me->lb; } s.calls++;
  const Win *W = &s.W; Win R; VI mp; if (!top) { const Win &w = s.W; std::vector<D> fv(w.n, 0.); Fl fx(w.n, 0); for (size_t i = 0; i < s.ctx.size(); i++) fv[s.ctx[i]] = fix[i], fx[s.ctx[i]] = 1; mp.assign(w.n, -1); R.c0 = w.c0; for (auto &e : s.up) R.c0 += e.second * P.xp[e.first]; for (int j = 0; j < w.n; j++) if (fx[j]) R.c0 += w.c[j] * fv[j]; else { mp[j] = R.n++; R.col.push_back(w.col[j]); R.c.push_back(w.c[j]); R.l.push_back(w.l[j]); R.u.push_back(w.u[j]); R.ci.push_back(w.ci[j]); }
    R.rs.push_back(0); for (int i = 0; i < w.R(); i++) { D b = w.b[i]; int cn = 0; for (int k = w.rs[i]; k < w.rs[i + 1]; k++) if (fx[w.ri[k]]) b -= w.rv[k] * fv[w.ri[k]]; else R.ri.push_back(mp[w.ri[k]]), R.rv.push_back(w.rv[k]), cn++; if (!cn && b > 1e-7) { me->lb = INFD; me->ex = true; return INFD; } R.rs.push_back(R.ri.size()); R.b.push_back(b); } W = &R; }
  auto val = [&](const Node &N, int j) { if (top) return N.x[j]; if (mp[j] >= 0) return N.x[mp[j]]; for (size_t i = 0; i < s.ctx.size(); i++) if (s.ctx[i] == j) return fix[i]; return 0.; };
  BB b(*W); b.cut = theta; b.sbk = SB; b.sfirst = SF; b.dead = &P.dead; for (int i : s.pool) b.pool.push_back(i), b.inpool[i] = 1; b.mf.assign(W->n, 0); for (int j = 0; j < s.W.n; j++) if (s.mf[j]) { if (top) b.mf[j] = 1; else if (mp[j] >= 0) b.mf[mp[j]] = 1; } bool ex = false; const auto &ch = S[q].ch;
  std::vector<std::vector<D>> bestf; auto integral = [&](const Node &N) { for (int r = 0; r < N.m; r++) { int k = N.bas[r]; if (k < W->n && !W->cont(k) && std::fabs(N.v[r] - std::rint(N.v[r])) > 1e-6) return false; } return true; };
  b.leaf = [&](Node &N) { s.leaves++; for (int j = 0; j < s.W.n; j++) { int jc = s.W.col[j]; if (S[q].inE[jc] || top) { bool dp = false; for (int c : ch) if (S[c].inE[jc]) dp = true; if (!dp) P.xp[jc] = val(N, j); } } D g = s.ct0; for (int j = 0; j < s.W.n; j++) if (s.ct[j] != 0 && (top || mp[j] >= 0)) g += s.ct[j] * val(N, j); int K = ch.size(); std::vector<D> lb(K); std::vector<std::vector<D>> f(K); D sum = g;
    for (int k = 0; k < K; k++) { Stage &z = P.st[ch[k]]; f[k].resize(z.ctx.size()); std::unordered_map<int, D> cv; for (auto &e : s.sc[k]) cv[s.W.col[e.first]] = std::rint(val(N, e.first)); for (size_t i = 0; i < z.ctx.size(); i++) f[k][i] = cv.at(z.W.col[z.ctx[i]]); Memo &mm = (*z.memo)[mkkey(f[k])]; if (mm.lb == -INFD) { D th = -1e17; (void)th; lb[k] = -INFD; } else lb[k] = mm.lb; }
    D mz = 0; int un = 0; for (int k = 0; k < K; k++) if (lb[k] == -INFD) un++; else sum += lb[k]; if (sum >= b.cut && !un) return sum; (void)mz;
    if (un) for (int k = 0; k < K; k++) if (lb[k] == -INFD) { Stage &z = P.st[ch[k]]; D h = 0; { const Win &w = z.W; h = w.c0; for (auto &e : z.up) h += e.second * P.xp[e.first]; std::vector<D> d = w.c; Fl fx(w.n, 0); for (size_t i = 0; i < z.ctx.size(); i++) h += w.c[z.ctx[i]] * f[k][i], fx[z.ctx[i]] = 1; for (int j = 0; j < w.n; j++) if (!fx[j]) h += std::min(d[j] * w.l[j], d[j] * w.u[j]); } lb[k] = h; sum += h; }
    for (int k = 0; k < K; k++) { if (sum >= b.cut) return sum; D r = solve(P, ch[k], f[k], b.cut - (sum - lb[k])); sum += r - lb[k]; lb[k] = r; }
    if (sum < b.cut && integral(N)) ex = true, bestf = f; return sum; };
  D r = b.run(); s.nodes += b.nodes; if (b.pool.size() < 150) s.pool = b.pool; if (b.incomplete) r = std::min(r, b.openb), ex = false; if (!top) { me = &(*s.memo)[key]; me->lb = std::max(me->lb, r); me->ex = ex; }
  if (P.track && !b.best.empty()) { for (int j = 0; j < s.W.n; j++) { D x = top ? b.best[j] : mp[j] >= 0 ? b.best[mp[j]] : -1; if (x >= 0 && (top || S[q].inE[s.W.col[j]]) && std::find(S[q].own.begin(), S[q].own.end(), s.W.col[j]) != S[q].own.end()) P.sol[s.W.col[j]] = x; } for (size_t k = 0; k < bestf.size(); k++) solve(P, ch[k], bestf[k], (*P.st[ch[k]].memo)[mkkey(bestf[k])].lb + 1e-6); }
  return r; }
int main(int argc, char **v) { m = readmod(v[1]); if (std::string(v[2]) != "-") { FILE *g = fopen(v[2], "r"); for (int j = 0; j < m.n; j++) if (fscanf(g, "%lf %lf", &m.l[j], &m.u[j]) != 2) return 1; fclose(g); }
  D tlp = atof(v[5]), tls = atof(v[6]); int th = atoi(v[7]); FILE *f = fopen(v[3], "r"); int ms; if (!f || fscanf(f, "%d %d", &ms, &G) != 2) return 1; S.resize(G); int lim = argc > 8 ? std::min(G, atoi(v[8])) : G;
  auto ri = [&](VI &x) { int k, j; if (fscanf(f, "%d", &k) != 1) exit(1); x.clear(); while (k--) { if (fscanf(f, "%d", &j) != 1) exit(1); x.push_back(j); } }; VI F(ms), sig(m.R), rn(m.R, -1); for (int &x : F) if (fscanf(f, "%d", &x) != 1) return 1; for (int &x : sig) if (fscanf(f, "%d", &x) != 1) return 1; { int k, a, b; if (fscanf(f, "%d", &k) != 1) return 1; while (k--) { if (fscanf(f, "%d %d", &a, &b) != 2) return 1; rn[a] = b; } } selrow.assign(m.R, 0); for (int i = 0; i < m.R; i++) selrow[i] = rn[i] >= 0;
  for (int k = 0; k < G; k++) { char t; int id; if (fscanf(f, " %c %d %d", &t, &id, &S[k].par) != 3) return 1; Tn &s = S[k]; ri(s.mem); ri(s.Q); ri(s.S); ri(s.E); s.inE.assign(m.n, 0); s.inC.assign(m.n, 0); for (int j : s.E) s.inE[j] = s.inC[j] = 1; for (int j : s.S) s.inC[j] = 1; if (s.par >= 0) { ri(s.Hs); ri(s.Hp); ri(s.l); ri(s.r); S[s.par].ch.push_back(k); } }
  fclose(f); { Fl cov(m.n, 0); for (auto &s : S) for (int j : s.E) cov[j] = 1; for (int j = 0; j < m.n; j++) if (!cov[j]) S[G - 1].E.push_back(j), S[G - 1].inE[j] = S[G - 1].inC[j] = 1; }
  for (auto &s : S) { for (int j : s.E) { bool o = true; for (int c : s.ch) if (S[c].inE[j]) o = false; if (o) s.own.push_back(j); } }
  for (int k = 0; k < G; k++) { S[k].sub.push_back(k); for (size_t i = 0; i < S[k].sub.size(); i++) for (int c : S[S[k].sub[i]].ch) S[k].sub.push_back(c); }
  std::vector<VI> sr(ms); for (int i = 0; i < m.R; i++) if (rn[i] >= 0) sr[sig[i]].push_back(i); D UB = 0; for (int j = 0; j < m.n; j++) UB += m.c[j] * m.inc[j];
  auto flag = [&](const VI &a) { Fl r(ms, 0); for (int x : a) r[x] = 1; return r; }; auto csup = [&](const Fl &a) { Fl r(m.n, 0); for (int k = 0; k < ms; k++) if (a[k]) for (int i : sr[k]) for (auto &q : m.row[i]) r[q.first] = 1; return r; };
  bool have = false; { FILE *g = fopen(v[4], "r"); if (g) { have = true; int k, j; D x; while (fscanf(g, "%d %d %lf", &k, &j, &x) == 3) S[k].c[j] = x; fclose(g); puts("costs read"); } }
  if (!have) { for (int j = 0; j < m.n; j++) S[G - 1].c[j] = m.c[j]; VI layer = {G - 1}; std::mutex mu;
    while (!layer.empty()) { std::atomic<int> nx(0); std::vector<std::thread> ts; VI nl; for (int p : layer) for (int q : S[p].ch) nl.push_back(q);
      for (int t = 0; t < th; t++) ts.emplace_back([&] { for (int q0; (q0 = nx++) < (int)layer.size();) { int p = layer[q0]; Vec cur = S[p].c; VI cs = S[p].ch; std::sort(cs.begin(), cs.end(), [&](int a, int b) { return S[a].Q.size() > S[b].Q.size(); });
          for (int c : cs) { Win W = build(cur); BB b(W); Node N; b.root(N); int st0 = b.lp(N, true); if (st0) printf("cost LP of %d: status %d\n", p, st0); std::vector<std::pair<int, D>> y; std::vector<D> rc(m.n, 0.); for (int j = 0; j < W.n; j++) { int k = N.nb[j]; if (k >= W.n) { if (N.d[j] > 1e-9) y.push_back({W.rid[k - W.n], N.d[j]}); } else rc[W.col[k]] = N.d[j]; }
            Tn &s = S[c]; auto fQ = flag(s.Q), fHs = flag(s.Hs), fHp = flag(s.Hp); Fl fS(ms), fP(ms); for (int k = 0; k < ms; k++) fS[k] = fQ[k] || fHs[k], fP[k] = !fQ[k] || fHp[k]; auto cS = csup(fS), cP = csup(fP); for (int j = 0; j < m.n; j++) cS[j] &= S[p].inC[j];
            auto costof = [&](const Fl &A, const Fl &B, const Fl &cA, const Fl &cB, bool sd) { Vec r; for (int j = 0; j < m.n; j++) if (cA[j] && cur.count(j)) r[j] = rc[j] * (cB[j] ? ((s.inE[j] != 0) == sd ? 1. : 0.) : 1.); for (auto &e : y) { int k = sig[e.first]; if (!A[k]) continue; D om = B[k] ? ((fQ[k] != 0) == sd ? 1. : 0.) : 1.; for (auto &q : m.row[e.first]) { auto it = r.find(q.first); if (it != r.end()) it->second += om * e.second * q.second; } } return r; };
            s.c = costof(fS, fP, cS, cP, true); for (auto &e : s.c) if (!cP[e.first]) e.second = cur[e.first];
            Fl cS1(m.n, 1), cP1(m.n, 1); for (int j = 0; j < m.n; j++) { if (s.inC[j]) cS1[j] = 0; if (S[p].inC[j] && !s.inE[j]) cP1[j] = 0; }
            auto fL = flag(s.l), fR = flag(s.r); auto cL = csup(fL), cR = csup(fR); for (int j = 0; j < m.n; j++) cL[j] &= cS[j], cR[j] &= cP[j]; Vec a = costof(fL, fR, cL, cR, true), bb = costof(fR, fL, cR, cL, false); auto a0 = a; std::vector<Vec> co = {a, bb}; std::string inf = "no pieces"; if (tlp > 0) bundle(co, {cS1, cP1}, (int)EV("BIT", 40), tlp, tlp / 3, inf);
            for (auto &e : co[0]) if (s.c.count(e.first) && a0.count(e.first) && bb.count(e.first)) s.c[e.first] += e.second - a0[e.first]; { std::lock_guard<std::mutex> gd(mu); printf("cut %d in %d cols %zu %zu %s\n", c, p, a.size(), bb.size(), inf.c_str()); fflush(stdout); }
            for (auto &e : s.c) cur[e.first] -= e.second; } } });
      for (auto &t : ts) t.join(); layer = nl; }
    FILE *g = fopen(v[4], "w"); for (int k = 0; k < G; k++) for (auto &e : S[k].c) fprintf(g, "%d %d %.17g\n", k, e.first, e.second); fclose(g); printf("costs done %.0fs\n", secs()); }
  std::vector<std::vector<std::pair<int, std::shared_ptr<MM>>>> cls(G); std::vector<int> left(G); VI ready; std::mutex mu; std::condition_variable cv; int done = 0; Fl on(G, 1); if (getenv("SUB")) { on.assign(G, 0); for (int q : S[atoi(getenv("SUB"))].sub) on[q] = 1; lim = 0; for (char x : on) lim += x; } for (int k = 0; k < G; k++) { left[k] = S[k].ch.size(); if (on[k] && !left[k]) ready.push_back(k); }
  auto prob = [&](int t) { double t0 = secs(); Prob P; P.t = t; P.xp.assign(m.n, 0.); int shared = 0; for (int q : S[t].sub) { mkstage(P, q); if (q != t) { auto &z = P.st[q]; for (auto &e : cls[q]) { bool eq = true; auto &A = S[e.first].c, &B = S[t].c; for (int j : S[q].E) { auto a = A.find(j), b = B.find(j); D x = a == A.end() ? 0 : a->second, y = b == B.end() ? 0 : b->second; if (x != y) { eq = false; break; } } if (eq) { z.memo = e.second; shared++; break; } } if (!z.memo) { z.memo = std::make_shared<MM>(); cls[q].push_back({t, z.memo}); if (cls[q].size() > 3) cls[q].erase(cls[q].begin()); } } }
    P.dead = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(tls * 1000)); Stage &s = P.st[t]; D root; { BB b(s.W); Node N; b.root(N); int st = b.lp(N, true); root = b.wdual(N); s.pool = b.pool; if (s.pool.size() > 150) s.pool.clear(); if (st) root = -INFD; }
    D incv = 0; { for (auto &e : S[t].c) incv += e.second * m.inc[e.first]; } D lb = root, step = EV("STEP", 1.5); bool fin = false; std::string tr; try { while (!fin) { D tg = std::min(root + step, incv + 1e-6); D r = solve(P, t, {}, tg); char h[60]; snprintf(h, 60, " %.1f@%.1f", tg - root, secs() - t0); tr += h; lb = std::max(lb, r); if (r < tg - 1e-9 || tg >= incv) fin = true; step *= 1.4; } } catch (BB::Timeout &) { tr += " TIME"; }
    S[t].v = lb - 1e-7; S[t].ok = fin; if (fin && getenv("SOL") && S[t].par < 0) { P.track = true; P.dead += std::chrono::hours(1); solve(P, t, {}, lb + 1e-6); FILE *g = fopen(getenv("SOL"), "w"); for (auto &e : P.sol) fprintf(g, "%d %g\n", e.first, e.second); fclose(g); }
    long nn = 0, cc = 0, ll = 0; std::string sz; for (int q : S[t].sub) { auto &z = P.st[q]; nn += z.nodes; cc += z.calls; ll += z.leaves; if (q != t) sz += " " + std::to_string(z.calls); } D sv = 0; for (int c : S[t].ch) sv += S[c].v; std::lock_guard<std::mutex> gd(mu); printf("%.0fs t %d par %d (nodes %zu, shared %d) root-gain %.3f inc-excess %.3f %s nodes %ld ctx %ld leaves %ld time %.1f |%s | ctx per node%s\n", secs(), t, S[t].par, S[t].sub.size(), shared, lb - root, incv - lb, fin ? "EXACT" : "BOUND", nn, cc, ll, secs() - t0, tr.c_str(), sz.substr(0, 300).c_str()); if (S[t].par < 0) printf("ROOT bound %.6f UB %.6f gap %.6f\n", lb, UB, UB - lb); fflush(stdout); };
  std::vector<std::thread> ts; for (int t = 0; t < th; t++) ts.emplace_back([&] { for (;;) { int k; { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return !ready.empty() || done >= lim; }); if (ready.empty()) return; k = ready.back(); ready.pop_back(); } prob(k); { std::lock_guard<std::mutex> lk(mu); done++; int p = S[k].par; if (p >= 0 && on[p] && --left[p] == 0) ready.push_back(p); } cv.notify_all(); } }); for (auto &t : ts) t.join(); }
