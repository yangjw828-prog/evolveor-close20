// Tree of windows: node k has its own cost r_k, sum_k r_k = c.  P(q,B) = min { sum_{k in sub(q)} r_k x : rows, x in B }.
// Bound at a search node of q with box b:  min_LP r_q x over b  +  sum_children P(c,b).  Branch on fractional columns of q, then on
// columns where q and its children disagree.  Results P(q,B) are memoised by the decision box restricted to the columns q shares with the outside.
// usage: lagbb model dom windows seconds_per_node threads(1) ; env EPS GROW STEP SBK STOPAT
#include "bb4.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <string>
#include <memory>
#include <list>
#include "mod.inc"
typedef std::vector<int> VI; typedef std::vector<char> Fl; typedef std::vector<D> VD; static Mod m;
static auto T0 = std::chrono::steady_clock::now(); static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); }
static D EV(const char *s, D d) { return getenv(s) ? atof(getenv(s)) : d; }
struct Box { std::vector<unsigned char> l, u; };                              // decision box on all columns
struct Res { D lb = -INFD; bool ex = false; std::shared_ptr<VD> x; std::string key; };   // x: values on D(k) when ex
struct Nd { int par = -1; VI ch, sub, sh, Dc; Win W; VI pos, wpos; VD Cq; std::unordered_map<std::string, std::shared_ptr<Res>> memo; std::list<std::shared_ptr<Res>> rec; std::shared_ptr<Res> full; VI pool; long calls = 0, nodes = 0, hits = 0, dom = 0, evals = 0; D eps = 0; VI rowsD; };
static std::vector<Nd> S; static int G; static VD infl; static std::chrono::steady_clock::time_point dead; static int SB; static size_t RING;
static std::string keyof(const Nd &s, const Box &b) { std::string k; k.reserve(2 * s.sh.size()); for (int j : s.sh) k.push_back((char)b.l[j]), k.push_back((char)b.u[j]); return k; }
static bool contains(const std::string &a, const std::string &b) { for (size_t i = 0; i < a.size(); i += 2) if ((unsigned char)a[i] > (unsigned char)b[i] || (unsigned char)a[i + 1] < (unsigned char)b[i + 1]) return false; return true; } // box a contains box b
static bool inside(const Nd &s, const Res &r, const Box &b) { for (int j : s.sh) { D x = (*r.x)[s.pos[j]]; if (x < b.l[j] - 1e-6 || x > b.u[j] + 1e-6) return false; } return true; }
static std::shared_ptr<Res> solve(int k, Box &b, D theta);
struct Run { int q; Nd &s; Box &box; BB b; D cut, bestUB = INFD, floorlb = INFD; std::shared_ptr<VD> bx; typedef std::vector<std::shared_ptr<Res>> CR; std::vector<Fl> dummy;
  Run(int q_, Box &bo, D th) : q(q_), s(S[q_]), box(bo), b(S[q_].W), cut(th) { b.sbk = SB; for (int i : s.pool) b.pool.push_back(i), b.inpool[i] = 1; }
  void rebuild(const Node &N, Node &M) { b.root(M); for (int k = 0; k < b.n; k++) if (N.l[k] != M.l[k] || N.u[k] != M.u[k]) b.setb(M, k, N.l[k], N.u[k]); }
  void branch(Node &N, const CR &cr, int k, int j, D m0, bool downfirst) { // k: local column (or -1), j: global column ; x_j <= m0 | x_j >= m0+1
    unsigned char ol = box.l[j], ou = box.u[j]; for (int e = 0; e < 2; e++) { bool dn = (e == 0) == downfirst; if (dn ? m0 < ol : m0 + 1 > ou) continue; if (dn) box.u[j] = std::min<int>(ou, (int)m0); else box.l[j] = std::max<int>(ol, (int)m0 + 1); bool emp = box.l[j] > box.u[j];
      if (k >= 0) { D a = dn ? N.l[k] : std::max(N.l[k], m0 + 1), c = dn ? std::min(N.u[k], m0) : N.u[k]; if (a > c) emp = true; if (!emp) { if (e == 0) { Node M = N; b.setb(M, k, a, c); rec(M, cr); } else { b.setb(N, k, a, c); rec(N, cr); } } }
      else if (!emp) { if (e == 0) { Node M = N; rec(M, cr); } else rec(N, cr); }
      box.l[j] = ol; box.u[j] = ou; } }
  void rec(Node &N, CR cr, bool fresh = false) { s.nodes++; b.nodes++; if ((b.nodes & 31) == 0 && std::chrono::steady_clock::now() > dead) throw BB::Timeout(); int K = s.ch.size(); D pc = 0; for (auto &r : cr) pc += r->lb; b.cut = cut - pc;
    int t = b.lp(N); if (t == 1 || t == 2) return; if (t == 3) { if (!fresh) { Node M; rebuild(N, M); rec(M, cr, true); return; } D z = b.wdual(N); if (z >= b.cut) return; b.numfail++; N.z = z; }
    if (t == 0) b.tighten(N); D fl = 0; bool df = true; int r = b.pick(N, fl, df); if (r < 0 && t == 0) { t = b.lp(N, true); if (t == 1 || t == 2) return; if (t == 3) { Node M; rebuild(N, M); rec(M, cr, true); return; } r = b.pick(N, fl, df); }
    if (r >= 0) { int k = N.bas[r]; branch(N, cr, k, s.W.col[k], fl, df); return; }
    D z = N.z; s.evals++; for (int c = 0; c < K; c++) if (!(cr[c]->ex && inside(S[s.ch[c]], *cr[c], box))) { D th = cut - z - (pc - cr[c]->lb); auto nr = solve(s.ch[c], box, th); if (nr->lb < cr[c]->lb) { auto q2 = std::make_shared<Res>(*nr); q2->lb = cr[c]->lb; nr = q2; } pc += nr->lb - cr[c]->lb; cr[c] = nr; if (z + pc >= cut) return; }
    for (int c = 0; c < K; c++) if (!cr[c]->ex) { floorlb = std::min(floorlb, z + pc); return; }
    b.getx(N); auto x = std::make_shared<VD>(s.Dc.size(), -1.); int bj = -1; D bs = 1e-9, bu = 0, bw = 0; // combine and compare
    auto cmp = [&](int j, D u, D w) { D d = std::fabs(u - w); if (d < 1e-6) return; D sc = d * infl[j]; if (box.l[j] < box.u[j] && sc > bs) bs = sc, bj = j, bu = std::min(u, w), bw = std::max(u, w); };
    for (int c = 0; c < K; c++) { Nd &z2 = S[s.ch[c]]; for (size_t i = 0; i < z2.Dc.size(); i++) { int j = z2.Dc[i]; D v = (*cr[c]->x)[i]; D &o = (*x)[s.pos[j]]; if (o >= 0) { cmp(j, o, v); if (std::fabs(o - std::rint(o)) > 1e-6) o = v; } else o = v; } }
    for (int k = 0; k < s.W.n; k++) { int j = s.W.col[k]; D &o = (*x)[s.pos[j]]; D v = N.x[k]; if (o >= 0) cmp(j, o, v); if (o < 0 || !s.W.cont(k)) o = s.W.cont(k) ? v : std::rint(v); }
    D ub = 0; for (size_t i = 0; i < s.Dc.size(); i++) { if ((*x)[i] < 0) (*x)[i] = s.Cq[i] >= 0 ? m.l[s.Dc[i]] : m.u[s.Dc[i]]; ub += s.Cq[i] * (*x)[i]; }
    if (ub - s.eps < cut) { bool ok = true; for (int i : s.rowsD) { D a = -m.b[i]; for (auto &e : m.row[i]) { int p = s.pos[e.first]; a += p >= 0 ? e.second * (*x)[p] : std::max(e.second * m.l[e.first], e.second * m.u[e.first]); } if (a < -1e-6) { ok = false; break; } } if (ok) { bestUB = ub; cut = ub - s.eps; bx = x; } }
    if (z + pc >= cut) return; if (bj < 0) { floorlb = std::min(floorlb, z + pc); return; }
    D m0 = std::floor((bu + bw) / 2 + 1e-9); if (m0 >= bw - 1e-9) m0 -= 1; m0 = std::min<D>(std::max<D>(m0, box.l[bj]), box.u[bj] - 1); int k = s.wpos[bj]; D qv = k >= 0 ? N.x[k] : bu; branch(N, cr, k, bj, m0, qv <= m0 + 0.5); }
};
static std::shared_ptr<Res> solve(int k, Box &b, D theta) { Nd &s = S[k]; std::string key = keyof(s, b); auto it = s.memo.find(key); std::shared_ptr<Res> best; if (it != s.memo.end()) { best = it->second; if (best->ex || best->lb >= theta) { s.hits++; return best; } }
  if (!best) best = std::make_shared<Res>(); auto use = [&](const std::shared_ptr<Res> &r) { if (r->ex && inside(s, *r, b)) { best = r; return true; } if (r->lb > best->lb) { auto q = std::make_shared<Res>(); q->lb = r->lb; best = q; } return best->lb >= theta; };
  if (s.full && use(s.full)) { s.dom++; return best; } for (auto &r : s.rec) if (contains(r->key, key) && use(r)) { s.dom++; return best; }
  s.calls++; Run R(k, b, theta); Node N; R.b.root(N); bool emp = false; for (int j = 0; j < s.W.n; j++) { int g = s.W.col[j]; D a = std::max<D>(N.l[j], b.l[g]), c = std::min<D>(N.u[j], b.u[g]); if (a > c) emp = true; else if (a != N.l[j] || c != N.u[j]) R.b.setb(N, j, a, c); }
  auto res = std::make_shared<Res>(); res->key = key; if (emp) { res->lb = INFD; } else { Run::CR cr; for (int c : s.ch) { auto r = std::make_shared<Res>(); Nd &z = S[c]; r->lb = -INFD; if (z.full) { r = z.full; } std::string kk = keyof(z, b); auto i2 = z.memo.find(kk); if (i2 != z.memo.end() && i2->second->lb >= r->lb) r = i2->second; else for (auto &q : z.rec) if (contains(q->key, kk) && q->lb > r->lb) { r = q; } cr.push_back(r); }
    R.rec(N, cr); res->lb = std::min(R.cut, R.floorlb); res->ex = R.bx && R.floorlb == INFD; if (res->ex) res->x = R.bx; if (res->lb < best->lb) res->lb = best->lb; if (R.b.pool.size() < 200) s.pool = R.b.pool; }
  s.memo[key] = res; if (res->lb > -INFD) { s.rec.push_front(res); if (s.rec.size() > RING) s.rec.pop_back(); } return res; }
int main(int, char **v) { m = readmod(v[1]); if (std::string(v[2]) != "-") { FILE *g = fopen(v[2], "r"); for (int j = 0; j < m.n; j++) if (fscanf(g, "%lf %lf", &m.l[j], &m.u[j]) != 2) return 1; fclose(g); }
  D tl = atof(v[4]); SB = (int)EV("SBK", 4); RING = (size_t)EV("RING", 100); D eps0 = EV("EPS", 0.002); infl.assign(m.n, 0.); FILE *f = fopen(v[3], "r"); if (!f || fscanf(f, "%d", &G) != 1) return 1; S.resize(G); std::vector<VD> rc(G, VD(m.n, 0.)); std::vector<Fl> reg(G, Fl(m.n, 0)), it(G, Fl(m.n, 0));
  for (int k = 0; k < G; k++) { int c; if (fscanf(f, "%d %d", &S[k].par, &c) != 2) return 1; while (c--) { int j, i; D x; if (fscanf(f, "%d %lf %d", &j, &x, &i) != 3) return 1; if (m.l[j] == m.u[j]) continue; rc[k][j] = x; reg[k][j] = 1; it[k][j] = i; infl[j] += std::fabs(x); } if (S[k].par >= 0) S[S[k].par].ch.push_back(k); }
  D fixc = 0, UB = 0; for (int j = 0; j < m.n; j++) { UB += m.c[j] * m.inc[j]; if (m.l[j] == m.u[j]) fixc += m.c[j] * m.l[j]; }
  for (int k = 0; k < G; k++) { Nd &s = S[k]; s.sub.push_back(k); for (size_t i = 0; i < s.sub.size(); i++) for (int c : S[s.sub[i]].ch) s.sub.push_back(c); Fl in(G, 0); for (int q : s.sub) in[q] = 1; Fl a(m.n, 0), b(m.n, 0); s.pos.assign(m.n, -1); s.wpos.assign(m.n, -1);
    for (int q = 0; q < G; q++) for (int j = 0; j < m.n; j++) if (reg[q][j]) (in[q] ? a : b)[j] = 1; for (int j = 0; j < m.n; j++) if (a[j]) { s.pos[j] = s.Dc.size(); s.Dc.push_back(j); D z = 0; for (int q : s.sub) z += rc[q][j]; s.Cq.push_back(z); if (b[j]) s.sh.push_back(j); }
    s.eps = eps0 * s.sub.size(); Win &W = s.W; for (int j = 0; j < m.n; j++) if (reg[k][j]) { s.wpos[j] = W.n++; W.col.push_back(j); W.c.push_back(rc[k][j]); W.l.push_back(m.l[j]); W.u.push_back(m.u[j]); W.ci.push_back(!it[k][j]); }
    auto touch = [&](const VI &cols, const VI &ps, VI &out, Win *w) { Fl seen(m.R, 0); for (int j0 : cols) for (int i : m.cr[j0]) if (!seen[i]) { seen[i] = 1; D bb = m.b[i], lo = 0; for (auto &e : m.row[i]) if (ps[e.first] >= 0) lo += std::min(e.second * m.l[e.first], e.second * m.u[e.first]); else bb -= std::max(e.second * m.l[e.first], e.second * m.u[e.first]); if (lo >= bb - 1e-9) continue; if (w) { for (auto &e : m.row[i]) if (ps[e.first] >= 0) w->ri.push_back(ps[e.first]), w->rv.push_back(e.second); w->rs.push_back(w->ri.size()); w->b.push_back(bb); w->rid.push_back(i); } else out.push_back(i); } };
    VI dm; W.rs.push_back(0); touch(W.col, s.wpos, dm, &W); touch(s.Dc, s.pos, s.rowsD, nullptr); }
  Box full; for (int j = 0; j < m.n; j++) full.l.push_back((unsigned char)m.l[j]), full.u.push_back((unsigned char)m.u[j]); D sumlp = 0; int stopat = (int)EV("STOPAT", G); std::vector<Fl> dn; D base = 0;
  if (getenv("SUB")) { Fl on(G, 0); for (int q : S[atoi(getenv("SUB"))].sub) on[q] = 1; dn.push_back(on); }
  for (int k = 0; k < stopat; k++) { if (!dn.empty() && !dn[0][k]) continue; Nd &s = S[k]; double t0 = secs(); dead = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(tl * 1000)); D lp; { BB b(s.W); Node N; b.root(N); int st = b.lp(N, true); lp = st ? -INFD : b.wdual(N); } sumlp += lp; D sc = 0; for (int c : s.ch) sc += S[c].full->lb; D lb0 = lp + sc, lb = lb0, step = EV("STEP", 1), grow = EV("GROW", 1.3); std::shared_ptr<Res> r; std::string tr; D inc = 0; for (size_t i = 0; i < s.Dc.size(); i++) inc += s.Cq[i] * m.inc[s.Dc[i]];
    try { for (;;) { D th = std::min(lb0 + step, inc + 1); Box b = full; r = solve(k, b, th); char h[50]; snprintf(h, 50, " %.1f@%.1f", th - lb0, secs() - t0); tr += h; lb = std::max(lb, r->lb); if (r->ex || th > inc) break; step *= grow; } } catch (BB::Timeout &) { tr += " TIME"; }
    bool ex = r && r->ex; if (!ex) { auto q = std::make_shared<Res>(); q->lb = lb; q->key = keyof(s, full); r = q; } s.full = r; long nn = 0, cc = 0, hh = 0, dd = 0, ee = 0; for (int q : s.sub) nn += S[q].nodes, cc += S[q].calls, hh += S[q].hits, dd += S[q].dom, ee += S[q].evals; if (s.sub.size() == 1) base += lb;
    printf("%.0fs k %d par %d size %zu region %d int %ld shared %zu | gain %.3f inc-excess %.3f %s | nodes %ld calls %ld hits %ld dom %ld evals %ld time %.1f |%s\n", secs(), k, s.par, s.sub.size(), s.W.n, (long)std::count(s.W.ci.begin(), s.W.ci.end(), 0), s.sh.size(), lb - lb0, inc - lb, ex ? "EXACT" : "BOUND", nn, cc, hh, dd, ee, secs() - t0, tr.size() > 90 ? tr.substr(tr.size() - 90).c_str() : tr.c_str()); fflush(stdout);
    if (k == G - 1) printf("ROOT bound %.6f UB %.6f gap %.6f (LP sum %.4f)\n", lb + fixc, UB, UB - lb - fixc, sumlp + fixc); } }
