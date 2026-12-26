// Independent checker for the trees printed by vedge (shares no code with the search).
// usage: tedge model.in claims part parts < trees      prints "V idx" for every verified claim, "R idx" otherwise
// model.in: integers (rows and costs scaled by 1e18), column ranges [0,u], block columns and costs.
// claims: "idx block beta nd (pos lo hi dc)^nd": the block problem with box [lo,hi] and cost change dc*1e-6 on the listed columns has no
//   integer point (rows relaxed by taking columns outside the block at their most favourable value) with cost below beta*1e-6.
// Tree grammar, preorder:  node := ("X k a b CERT")* ( "B k f d" node node | "L CERT" ),  CERT := mode k10 cnt (row m)^cnt
//   B: children x_k <= f and x_k >= f+1 (they cover the box).  X: the part x_k in [a,b] (a prefix or suffix of the range) is
//   proven to contain no point with cost below beta, then removed.  L: the whole node box is proven.
//   CERT may be "=": the multipliers of the previous certificate of this tree.
// A certificate with mode c and multipliers m_i >= 0 on relaxed rows  sum_{j in K} a_ij x_j >= b_i - sum_{j not in K} max(a_ij l_j, a_ij u_j)
// proves  c.x >= beta  on a box when  sum m_i b'_i + sum_j min_box (c_j 10^(9-k10) - sum_i m_i a_ij) x_j >= beta_scaled;
// mode f (Farkas) proves the box infeasible when the same expression without the cost is > 0.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <unordered_map>
typedef __int128 I; typedef long long LL;
static bool bad = false;
static I add(I a, I b) { I r; if (__builtin_add_overflow(a, b, &r)) bad = true; return r; }
static I mul(I a, I b) { I r; if (__builtin_mul_overflow(a, b, &r)) bad = true; return r; }
struct Rd { FILE *f; int c; Rd(FILE *g) : f(g) { c = getc_unlocked(f); } void ws() { while (c == ' ' || c == '\n' || c == '\r' || c == '\t') c = getc_unlocked(f); }
  bool eof() { ws(); return c == EOF; } std::string tok() { ws(); std::string s; while (c != EOF && c != ' ' && c != '\n' && c != '\r' && c != '\t') s += (char)c, c = getc_unlocked(f); return s; }
  I num() { std::string s = tok(); if (s.empty()) { bad = true; return 0; } size_t p = s[0] == '-'; if (p == s.size()) { bad = true; return 0; } I v = 0; for (; p < s.size(); p++) { if (s[p] < '0' || s[p] > '9') { bad = true; return 0; } v = add(mul(v, 10), s[p] - '0'); } return s[0] == '-' ? -v : v; } };
int n, R; std::vector<LL> L0, U0; std::vector<std::vector<std::pair<int, I>>> row; std::vector<I> rb;
struct Win { std::vector<int> col; std::vector<I> c; std::unordered_map<int, int> pos; std::unordered_map<int, std::pair<I, std::vector<std::pair<int, I>>>> rel; I beta; long leaves = 0, fixes = 0; };
static const std::pair<I, std::vector<std::pair<int, I>>> &relax(Win &w, int i) { auto it = w.rel.find(i); if (it != w.rel.end()) return it->second;
  I b = rb[i]; std::vector<std::pair<int, I>> t; for (auto &q : row[i]) { auto p = w.pos.find(q.first); if (p != w.pos.end()) t.push_back({p->second, q.second}); else { I x0 = mul(q.second, L0[q.first]), x1 = mul(q.second, U0[q.first]); b = add(b, -(x0 > x1 ? x0 : x1)); } }
  return w.rel[i] = {b, t}; }
struct Cert { bool far = false; int k10 = 0; std::vector<I> d; I v0 = 0; bool ok = false; } last;   // "=" repeats the previous certificate
static bool cert(Rd &r, Win &w, std::vector<LL> &l, std::vector<LL> &u, int fk, LL fa, LL fb) {
  std::string md = r.tok(); int nk = w.col.size();
  if (md != "=") { last = Cert(); int k10 = (int)r.num(), cnt = (int)r.num(); if ((md != "c" && md != "f") || k10 < 0 || k10 > 9 || cnt < 0 || cnt > R) return bad = true, false;
    last.far = md == "f"; last.k10 = k10; last.d.assign(nk, 0); I s10 = 1; for (int q = 0; q < 9 - k10; q++) s10 *= 10; if (!last.far) for (int j = 0; j < nk; j++) last.d[j] = mul(w.c[j], s10);
    for (int q = 0; q < cnt; q++) { int i = (int)r.num(); I m = r.num(); if (i < 0 || i >= R || m <= 0) return bad = true, false; auto &rr = relax(w, i); last.v0 = add(last.v0, mul(m, rr.first)); for (auto &e : rr.second) last.d[e.first] = add(last.d[e.first], -mul(m, e.second)); }
    if (bad) return false; last.ok = true; }
  if (!last.ok) return bad = true, false;
  I val = last.v0; for (int j = 0; j < nk; j++) { LL lo = j == fk ? fa : l[j], hi = j == fk ? fb : u[j]; if (lo > hi) return true; val = add(val, mul(last.d[j], last.d[j] > 0 ? lo : hi)); }
  if (bad) return false; if (last.far) return val > 0; I t = w.beta; for (int q = 0; q < last.k10; q++) t /= 10; return val >= t; }   // beta is a multiple of 10^21
static bool node(Rd &r, Win &w, std::vector<LL> &l, std::vector<LL> &u, int depth) {
  if (depth > 100000) return false; std::vector<std::pair<int, std::pair<LL, LL>>> undo; bool ok = true; int nk = w.col.size();
  for (;;) { std::string t = r.tok();
    if (t == "X") { int k = (int)r.num(); LL a = (LL)r.num(), b = (LL)r.num(); if (k < 0 || k >= nk || a > b || !(a == l[k] || b == u[k])) { ok = false; break; } if (!cert(r, w, l, u, k, a, b)) { ok = false; break; }
      w.fixes++; undo.push_back({k, {l[k], u[k]}}); if (a == l[k]) l[k] = b + 1; else u[k] = a - 1; continue; }
    if (t == "L") { ok = cert(r, w, l, u, -1, 0, 0); w.leaves++; break; }
    if (t == "B") { int k = (int)r.num(); LL f = (LL)r.num(); int df = (int)r.num(); if (k < 0 || k >= nk || (df != 0 && df != 1)) { ok = false; break; } LL ol = l[k], ou = u[k];
      for (int e = 0; e < 2 && ok; e++) { bool down = (e == 0) == (df == 1); if (down) u[k] = std::min(ou, f); else l[k] = std::max(ol, f + 1); ok = node(r, w, l, u, depth + 1); l[k] = ol; u[k] = ou; } break; }
    ok = false; break; }
  for (auto it = undo.rbegin(); it != undo.rend(); ++it) l[it->first] = it->second.first, u[it->first] = it->second.second;
  return ok && !bad; }
int main(int argc, char **v) { if (argc < 5) return 1;
  FILE *f = fopen(v[1], "r"); if (!f) return 1; int part = atoi(v[3]), parts = atoi(v[4]); Rd r(f); n = (int)r.num(); R = (int)r.num(); L0.assign(n, 0); U0.resize(n); for (auto &x : U0) x = (LL)r.num();
  row.resize(R); rb.resize(R); for (int i = 0; i < R; i++) { int k = (int)r.num(); rb[i] = r.num(); while (k--) { int j = (int)r.num(); I a = r.num(); if (j < 0 || j >= n) return 1; row[i].push_back({j, a}); } }
  int K = (int)r.num(); std::vector<Win> W(K); for (auto &w : W) { int nk = (int)r.num(); for (int j = 0; j < nk; j++) { int g = (int)r.num(); if (g < 0 || g >= n || w.pos.count(g)) return 1; w.pos[g] = j; w.col.push_back(g); w.c.push_back(r.num()); } }
  fclose(f); if (bad) return 1; std::vector<std::vector<I>> base; for (auto &w : W) base.push_back(w.c);
  f = fopen(v[2], "r"); if (!f) return 1; Rd q(f), tr(stdin); long good = 0, tot = 0, lv = 0, fx = 0;
  while (!q.eof()) { bad = false; LL idx = (LL)q.num(); int k = (int)q.num(); LL bf = (LL)q.num(); int nd = (int)q.num(); if (bad || k < 0 || k >= K || nd < 0) return 1; Win &w = W[k]; w.c = base[k]; std::vector<LL> l, u; for (int g : w.col) l.push_back(L0[g]), u.push_back(U0[g]); bool emp = false;
    while (nd--) { int p = (int)q.num(); LL a = (LL)q.num(), b = (LL)q.num(); I dc = q.num(); if (p < 0 || p >= (int)w.col.size() || a < l[p] || b > u[p]) return 1; l[p] = a; u[p] = b; emp |= a > b; w.c[p] = add(w.c[p], mul(dc, 1000000000000LL)); }
    if (idx % parts != part) continue; tot++; w.beta = mul(mul((I)bf, 1000000000000LL), 1000000000LL); std::string t = tr.tok(); LL id = (LL)tr.num(); if (id != idx) { printf("stream out of step\n"); return 1; } if (t == "F") { tr.tok(); printf("R %lld\n", idx); continue; } if (t != "T") return 1; last = Cert(); w.leaves = w.fixes = 0;
    if (bad || emp || !node(tr, w, l, u, 0) || bad) { printf("R %lld\nstream unusable after a rejected tree\n", idx); return 1; } good++; lv += w.leaves; fx += w.fixes; printf("V %lld\n", idx); }
  fprintf(stderr, "part %d: verified %ld of %ld, leaves %ld, fixes %ld\n", part, good, tot, lv, fx); return good == tot ? 0 : 2; }
