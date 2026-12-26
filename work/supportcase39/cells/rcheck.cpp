// Replays a refinement log over a tree of blocks with exact integer arithmetic (unit 1e-6) and lists the block bounds it relies on.
// usage: rcheck structure T claims_out [bad_claims|-] < log         prints "L <units>"
// Statement: for every x in the integer box with sum_k r_k x < T: the bound printed is <= sum_k r_k x, provided the listed claims hold.
// Between a block and its parent the shared columns' integer box is partitioned into cells (boxes); cell a carries a potential lam_a.
// For x in cells (a_l) the total cost is  sum_k [ r_k x - lam_own(k) x + sum_children lam_c x ],  so any table of lower bounds of the bracket
// (per block and tuple of incident cells) gives a lower bound by dynamic programming over the tree.
// Log: "E k c0 c1 c2 v"  block bound claimed (becomes a claim)     "T line cell n (i lam)^n"  potential replaced
//      "S line cell i m id0 id1 n (i lam)^n n (i lam)^n"  cell split at column i: <= m | >= m+1, with new potentials
//      "K" remove tuples that no x with cost < T can use          "B v" ignored.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>
#include <map>
#include <set>
#include <array>
typedef long long LL; typedef __int128 I; static const LL BIG = 1000000000000000LL; // "infinite" bound value 1e9
struct Cell { std::vector<LL> l, u; std::vector<std::vector<LL>> lam; bool live = true; }; // lam: versions
struct Line { int ch, pa, cs, ps; std::vector<int> pc, pp; std::vector<Cell> c; std::vector<LL> up, dn; };
struct Tup { std::array<int, 3> c; LL lb; long cl; }; struct Claim { int k; std::array<int, 3> c, ver; LL v; };
struct Block { int par; std::vector<int> col, lines; std::vector<Tup> t; };
static std::vector<Block> B; static std::vector<Line> L; static int K; static LL T; static std::vector<Claim> C; static std::vector<char> used;
static LL sum(LL a, LL b) { return a >= BIG || b >= BIG ? BIG : a + b; }
static LL up() { LL lb = BIG; for (int k = 0; k < K; k++) { Block &b = B[k]; bool root = b.par < 0; if (!root) L[k].up.assign(L[k].c.size(), BIG); for (auto &t : b.t) { LL z = t.lb; for (size_t s = !root; s < b.lines.size(); s++) z = sum(z, L[b.lines[s]].up[t.c[s]]); if (root) lb = std::min(lb, z); else { LL &w = L[k].up[t.c[0]]; w = std::min(w, z); } } } return lb; }
static void kill(bool mark) { for (;;) { bool chg = false; up(); if (mark) for (auto &b : B) for (auto &t : b.t) if (t.cl >= 0) used[t.cl] = 1;
    for (int k = K - 1; k >= 0; k--) { Block &b = B[k]; bool root = b.par < 0; for (size_t s = !root; s < b.lines.size(); s++) L[b.lines[s]].dn.assign(L[b.lines[s]].c.size(), BIG); std::vector<Tup> nw; for (auto &t : b.t) { LL z = sum(t.lb, root ? 0 : L[k].dn[t.c[0]]); for (size_t s = !root; s < b.lines.size(); s++) z = sum(z, L[b.lines[s]].up[t.c[s]]);
        if (z < BIG) for (size_t s = !root; s < b.lines.size(); s++) { LL o = root ? t.lb : t.lb + L[k].dn[t.c[0]]; for (size_t q = !root; q < b.lines.size(); q++) if (q != s) o = sum(o, L[b.lines[q]].up[t.c[q]]); LL &w = L[b.lines[s]].dn[t.c[s]]; w = std::min(w, o); } if (z < T) nw.push_back(t); else chg = true; } b.t.swap(nw); }
    if (!chg) return; } }
static LL dmin(const std::vector<LL> &o, const std::vector<LL> &q, const Cell &c, bool ch) { LL z = 0; for (size_t i = 0; i < o.size(); i++) { LL d = ch ? o[i] - q[i] : q[i] - o[i]; z += std::min(d * c.l[i], d * c.u[i]); } return z; }
static bool empty(int k, const std::array<int, 3> &c) { Block &b = B[k]; static std::vector<LL> l, u; l.assign(b.col.size(), -BIG); u.assign(b.col.size(), BIG); for (size_t s = 0; s < b.lines.size(); s++) { Line &q = L[b.lines[s]]; auto &P = q.ch == k ? q.pc : q.pp; Cell &a = q.c[c[s]]; for (size_t i = 0; i < P.size(); i++) { LL &x = l[P[i]], &y = u[P[i]]; x = std::max(x, a.l[i]); y = std::min(y, a.u[i]); if (x > y) return true; } } return false; }
static void die(const char *s) { printf("REJECT %s\n", s); exit(1); }
int main(int argc, char **v) { FILE *f = fopen(v[1], "r"); int n; if (!f || fscanf(f, "%d %d", &K, &n) != 2) return 1; std::vector<LL> ub(n); for (auto &x : ub) if (fscanf(f, "%lld", &x) != 1) return 1; T = atoll(v[2]); B.resize(K); L.resize(K);
  for (int k = 0; k < K; k++) { int c; if (fscanf(f, "%d %d", &B[k].par, &c) != 2) return 1; B[k].col.resize(c); for (int &j : B[k].col) if (fscanf(f, "%d", &j) != 1) return 1; if (!std::is_sorted(B[k].col.begin(), B[k].col.end()) || (k == K - 1) != (B[k].par < 0) || (k < K - 1 && B[k].par <= k)) die("tree"); } fclose(f);
  for (int k = 0; k < K - 1; k++) B[k].lines.push_back(k); for (int k = 0; k < K - 1; k++) { int p = B[k].par; Line &q = L[k]; q.ch = k; q.pa = p; q.cs = 0; q.ps = B[p].lines.size(); B[p].lines.push_back(k); if (B[p].lines.size() > 3) die("degree"); Cell c; for (size_t i = 0; i < B[k].col.size(); i++) { auto it = std::lower_bound(B[p].col.begin(), B[p].col.end(), B[k].col[i]); if (it != B[p].col.end() && *it == B[k].col[i]) q.pc.push_back(i), q.pp.push_back(it - B[p].col.begin()), c.l.push_back(0), c.u.push_back(ub[B[k].col[i]]); } c.lam.push_back(std::vector<LL>(q.pc.size(), 0)); q.c.push_back(c); }
  for (int k = 0; k < K; k++) { Tup t; t.c = {-1, -1, -1}; for (size_t s = 0; s < B[k].lines.size(); s++) t.c[s] = 0; t.lb = -BIG / 1000; t.cl = -1; B[k].t.push_back(t); }
  std::set<long> badc; if (argc > 4 && std::string(v[4]) != "-") { f = fopen(v[4], "r"); long x; while (f && fscanf(f, "%ld", &x) == 1) badc.insert(x); if (f) fclose(f); }
  // the log is kept in memory and replayed twice: the second pass marks the claims used up to the best bound
  std::string s; { char buf[1 << 16]; size_t r; while ((r = fread(buf, 1, sizeof buf, stdin)) > 0) s.append(buf, r); } auto B0 = B; auto L0 = L; LL best = -BIG; long bestop = -1;
  for (int pass = 0; pass < 2; pass++) { B = B0; L = L0; C.clear(); const char *p = s.c_str(), *e = p + s.size(); long op = 0; bool cut = false; auto num = [&](LL &x) { char *q; x = strtoll(p, &q, 10); if (q == p) return false; p = q; return true; };
    auto rl = [&](std::vector<LL> &a) { LL c, i, q; if (!num(c)) return false; while (c--) { if (!num(i) || !num(q)) return false; if (i < 0 || i >= (LL)a.size()) die("index"); a[i] = q; } return true; };
    while (!cut) { while (p < e && (*p == ' ' || *p == '\n')) p++; if (p >= e) break; char o = *p++; op++;
      if (o == 'B') { LL x; if (!num(x)) break; if (pass == 0) { LL z = up(); if (z > best) best = z, bestop = op; } else if (op == bestop) { LL z = up(); if (z != best) die("passes differ"); for (auto &b : B) for (auto &t : b.t) if (t.cl >= 0) used[t.cl] = 1; break; } }
      else if (o == 'K') { if (pass) used.resize(C.size(), 0); kill(pass == 1); bool none = B[K - 1].t.empty(); if (none) { best = BIG; if (pass == 0) bestop = op; break; } }
      else if (o == 'E') { LL k, c[3], x; if (!num(k) || !num(c[0]) || !num(c[1]) || !num(c[2])) break; while (*p == ' ') p++; if (*p == 'i') { while (p < e && *p != '\n') p++; x = BIG; } else if (!num(x)) break; if (p >= e) break; if (k < 0 || k >= K) die("block"); std::array<int, 3> a = {(int)c[0], (int)c[1], (int)c[2]}; long id = C.size(); Claim q; q.k = k; q.c = a; q.v = x; q.ver = {0, 0, 0}; for (auto &t : B[k].t) if (t.c == a && x > t.lb && !badc.count(id)) t.lb = x, t.cl = id; for (size_t w = 0; w < B[k].lines.size(); w++) { Line &z = L[B[k].lines[w]]; if (a[w] < 0 || a[w] >= (int)z.c.size()) die("cell"); q.ver[w] = z.c[a[w]].lam.size() - 1; } C.push_back(q); used.resize(std::max(used.size(), C.size()), 0); }
      else if (o == 'T') { LL l, c; if (!num(l) || !num(c)) break; if (l < 0 || l >= K - 1 || c < 0 || c >= (LL)L[l].c.size()) die("line"); Line &q = L[l]; Cell &a = q.c[c]; auto nl = a.lam.back(); if (!rl(nl) || p >= e) break; for (int w = 0; w < 2; w++) { bool ch = w == 0; LL d = dmin(a.lam.back(), nl, a, ch); for (auto &t : B[ch ? q.ch : q.pa].t) if (t.c[ch ? q.cs : q.ps] == c) t.lb += d; } a.lam.push_back(nl); }
      else if (o == 'S') { LL l, c, i, m, id[2]; if (!num(l) || !num(c) || !num(i) || !num(m) || !num(id[0]) || !num(id[1])) break; if (l < 0 || l >= K - 1 || c < 0 || c >= (LL)L[l].c.size() || !L[l].c[c].live || id[0] != (LL)L[l].c.size() || id[1] != id[0] + 1) die("split"); Line &q = L[l]; Cell o0 = q.c[c]; if (i < 0 || i >= (LL)o0.l.size() || m < o0.l[i] || m >= o0.u[i]) die("split point"); Cell nc[2]; bool okk = true; for (int w = 0; w < 2; w++) { nc[w].l = o0.l; nc[w].u = o0.u; (w ? nc[w].l[i] : nc[w].u[i]) = m + w; auto nl = o0.lam.back(); okk = okk && rl(nl); nc[w].lam.push_back(nl); } if (!okk || p >= e) break; q.c[c].live = false; q.c.push_back(nc[0]); q.c.push_back(nc[1]);
        for (int w = 0; w < 2; w++) { bool ch = w == 0; int k = ch ? q.ch : q.pa, sl = ch ? q.cs : q.ps; LL d[2]; for (int z = 0; z < 2; z++) d[z] = dmin(o0.lam.back(), nc[z].lam[0], nc[z], ch); std::vector<Tup> nw; for (auto &t : B[k].t) if (t.c[sl] != c) nw.push_back(t); else for (int z = 0; z < 2; z++) { Tup y = t; y.c[sl] = id[z]; y.lb += d[z]; if (!empty(k, y.c)) nw.push_back(y); } B[k].t.swap(nw); } }
      else die("operation"); } }
  long nu = 0; f = fopen(v[3], "w"); for (size_t i = 0; i < C.size(); i++) if (used[i]) { nu++; Claim &q = C[i]; Block &b = B[q.k]; std::map<int, std::array<LL, 3>> d; for (size_t s2 = 0; s2 < b.lines.size(); s2++) { Line &z = L[b.lines[s2]]; bool ch = z.ch == q.k; auto &P = ch ? z.pc : z.pp; Cell &a = z.c[q.c[s2]]; auto &lm = a.lam[q.ver[s2]]; for (size_t i2 = 0; i2 < P.size(); i2++) { auto it = d.find(P[i2]); if (it == d.end()) it = d.insert({P[i2], {0, ub[b.col[P[i2]]], 0}}).first; auto &w = it->second; w[0] = std::max(w[0], a.l[i2]); w[1] = std::min(w[1], a.u[i2]); w[2] += ch ? -lm[i2] : lm[i2]; } }
      int c = 0; for (auto &w : d) c += w.second[0] > 0 || w.second[1] < ub[b.col[w.first]] || w.second[2]; fprintf(f, "%zu %d %lld %d", i, q.k, q.v, c); for (auto &w : d) if (w.second[0] > 0 || w.second[1] < ub[b.col[w.first]] || w.second[2]) fprintf(f, " %d %lld %lld %lld", w.first, w.second[0], w.second[1], w.second[2]); fprintf(f, "\n"); } fclose(f);
  printf("claims %zu used %ld\nL %lld\n", C.size(), nu, std::min(T, best)); return 0; }
