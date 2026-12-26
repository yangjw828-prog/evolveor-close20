// Exact minimum schedules of student components (students linked by common groups).
// A unit is a group (1-3 members of one course) or a single student-course item; a unit option is a joint choice of its members
// (a period each, or unassigned) including the group cost.  Depth first search over units with conflict bitsets per student.
#include <array>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <omp.h>
using namespace std; typedef uint64_t u64; const int W = 5;
struct Item { int st, a; vector<int> col, loc; };                 // student, column of a, x columns, index of the column inside the student
struct Unit { vector<int> it; int g; };                            // items, group column or -1
struct Comp { vector<Unit> u; int ns; vector<vector<array<u64, W>>> adj; };
static vector<Item> IT; static vector<Comp> CO; static vector<int> perOf;  // perOf: period id of a column (same id = same period of the course)
struct Opt { double c; int k[3]; };
extern "C" {
// items: istart/ccol over columns; units: ustart/uitem, ugroup; comps: cstart/cunit. adjacency as column pairs
void init(int nit, const int* ist, const int* icol, const int* istu, const int* iloc, const int* ia, int nu, const int* ustart, const int* uitem, const int* ugrp, int nc, const int* cstart, const int* cunit, int ncol, const int* per, int nadj, const int* pc, const int* ps, const int* pi, const int* pj) {
  IT.assign(nit, Item()); for (int i = 0; i < nit; i++) { IT[i].st = istu[i]; IT[i].a = ia[i]; IT[i].col.assign(icol + ist[i], icol + ist[i + 1]); IT[i].loc.assign(iloc + ist[i], iloc + ist[i + 1]); }
  CO.assign(nc, Comp()); for (int c = 0; c < nc; c++) { int m = 0; for (int q = cstart[c]; q < cstart[c + 1]; q++) { int u = cunit[q]; Unit U; U.it.assign(uitem + ustart[u], uitem + ustart[u + 1]); U.g = ugrp[u]; for (int i : U.it) m = max(m, IT[i].st + 1); CO[c].u.push_back(U); } CO[c].ns = m; CO[c].adj.assign(m, {}); }
  for (int q = 0; q < nadj; q++) { auto& A = CO[pc[q]].adj[ps[q]]; int m = max(pi[q], pj[q]); while ((int)A.size() <= m) A.push_back({}); A[pi[q]][pj[q] >> 6] |= 1ull << (pj[q] & 63); A[pj[q]][pi[q] >> 6] |= 1ull << (pi[q] & 63); }
  perOf.assign(per, per + ncol);
}
}
struct Solver {
  const double* c; const double* ub; vector<vector<Opt>> op; vector<double> mn, suf; vector<int> ord, best, cur; double inc; long cnt, lim; Comp* C; vector<array<u64, W>> ban; vector<vector<int>> loc;
  double q(int j) { return ub[j] > 0 ? c[j] : 1e6; }
  double lst(Item& I, double D, vector<pair<double,int>>& L) { L.clear(); double m = q(I.a); for (int j : I.col) m = min(m, q(j)); if (q(I.a) <= m + D) L.push_back({q(I.a), -1}); for (int k = 0; k < (int)I.col.size(); k++) if (q(I.col[k]) <= m + D) L.push_back({q(I.col[k]), k}); sort(L.begin(), L.end()); return m; }
  static int dist(const int* p, int n) { int d = 0; bool un = false; for (int i = 0; i < n; i++) { if (p[i] < 0) { un = true; continue; } bool s = false; for (int k = 0; k < i; k++) s |= p[k] == p[i]; d += !s; } return max(d - 1, un ? 1 : 0); }
  void build(int t, Unit& U, double D) {
    auto& O = op[t]; O.clear(); int n = U.it.size(); double g = U.g >= 0 ? c[U.g] : 0; vector<pair<double,int>> L[3];
    if (U.g < 0) { double m = lst(IT[U.it[0]], D, L[0]); mn[t] = m; for (auto& z : L[0]) O.push_back({z.first, {z.second, -1, -1}}); return; }
    // the joint minimum is at most (all members at their own best) + 2 g, at least the sum of minima; negative g is allowed
    double lo = 0, G = max(0., 2 * g) , neg = min(0., 2 * g); for (int i = 0; i < n; i++) lo += lst(IT[U.it[i]], D + G - neg, L[i]);
    double m = 1e18; int p[3]; vector<Opt> R; auto per = [&](int i, int k) { return k < 0 ? -1 : perOf[IT[U.it[i]].col[k]]; };
    for (auto& x : L[0]) { p[0] = per(0, x.second); if (n == 1) { double v = x.first + g * dist(p, 1); m = min(m, v); R.push_back({v, {x.second, -1, -1}}); continue; }
      for (auto& y : L[1]) { if (x.first + y.first + (n == 3 ? L[2][0].first : 0) + neg > min(m, lo + G) + D) break; p[1] = per(1, y.second); if (n == 2) { double v = x.first + y.first + g * dist(p, 2); if (v <= m + D) { m = min(m, v); R.push_back({v, {x.second, y.second, -1}}); } continue; }
        for (auto& z : L[2]) { double b = x.first + y.first + z.first; if (b + neg > min(m, lo + G) + D) break; p[2] = per(2, z.second); double v = b + g * dist(p, 3); if (v <= m + D) { m = min(m, v); R.push_back({v, {x.second, y.second, z.second}}); } } } }
    mn[t] = m; for (auto& r : R) if (r.c <= m + D) O.push_back(r); sort(O.begin(), O.end(), [](const Opt& a, const Opt& b) { return a.c < b.c; });
  }
  void rec(int d, double v) {
    if (++cnt > lim) return; int n = ord.size(); if (v + suf[d] >= inc - 1e-9) return; if (d == n) { inc = v; best = cur; return; }
    int t = ord[d]; Unit& U = C->u[t]; int k = U.it.size();
    for (int e = 0; e < (int)op[t].size(); e++) { auto& o = op[t][e]; if (v + o.c + suf[d + 1] >= inc - 1e-9) break; bool ok = true;
      for (int i = 0; i < k && ok; i++) if (o.k[i] >= 0) { Item& I = IT[U.it[i]]; int l = I.loc[o.k[i]]; ok = !(ban[I.st][l >> 6] >> (l & 63) & 1); }
      if (!ok) continue; array<u64, W> sv[3]; for (int i = 0; i < k; i++) { Item& I = IT[U.it[i]]; sv[i] = ban[I.st]; if (o.k[i] >= 0) { int l = I.loc[o.k[i]]; auto& A = C->adj[I.st]; if (l < (int)A.size()) for (int w = 0; w < W; w++) ban[I.st][w] |= A[l][w]; } }
      cur[t] = e; rec(d + 1, v + o.c); for (int i = k - 1; i >= 0; i--) ban[IT[U.it[i]].st] = sv[i]; if (cnt > lim) return; }
  }
  // smallest extra cost over the component minimum v for every column (x or a) that can be used within room
  bool excess(Comp& K, double v, double room, double* out, long limit) {
    C = &K; int n = K.u.size(); op.resize(n); mn.assign(n, 0); cur.assign(n, 0); lim = limit; double S = 0; for (int t = 0; t < n; t++) { build(t, K.u[t], 1e-9); S += mn[t]; } double D = v + room - S + 1e-6; for (int t = 0; t < n; t++) build(t, K.u[t], D);
    vector<double> key(n); for (int t = 0; t < n; t++) key[t] = op[t].size(); bool all = true;
    for (int f = 0; f < n; f++) {
      vector<char> us(n, 0), hit(K.ns, 0); ord.clear(); for (int q = 0; q < n; q++) { int b = -1; double bs = 1e18; if (!q) b = f; else for (int t = 0; t < n; t++) if (!us[t]) { int h = 0; for (int i : K.u[t].it) h += hit[IT[i].st]; double s = key[t] - 1000. * h; if (s < bs) bs = s, b = t; } us[b] = 1; ord.push_back(b); for (int i : K.u[b].it) hit[IT[i].st] = 1; }
      suf.assign(n + 1, 0); for (int q = n - 1; q >= 0; q--) suf[q] = suf[q + 1] + mn[ord[q]]; ban.assign(K.ns, {}); Unit& U = K.u[f]; int k = U.it.size();
      for (int e = 0; e < (int)op[f].size(); e++) { auto& o = op[f][e]; double lo = o.c + suf[1] - v; if (lo > room) break; bool need = false; for (int i = 0; i < k; i++) { Item& I = IT[U.it[i]]; int j = o.k[i] < 0 ? I.a : I.col[o.k[i]]; need |= out[j] > lo + 1e-9; } if (!need) continue;
        array<u64, W> sv[3]; for (int i = 0; i < k; i++) { Item& I = IT[U.it[i]]; sv[i] = ban[I.st]; if (o.k[i] >= 0) { int l = I.loc[o.k[i]]; auto& A = C->adj[I.st]; if (l < (int)A.size()) for (int w = 0; w < W; w++) ban[I.st][w] |= A[l][w]; } }
        inc = v + room + 1e-7; cnt = 0; cur[f] = e; double i0 = inc; rec(1, o.c); double val = cnt > lim ? max(0., lo) : inc < i0 ? max(0., inc - v) : 1e18; all &= cnt <= lim; for (int i = k - 1; i >= 0; i--) ban[IT[U.it[i]].st] = sv[i];
        for (int i = 0; i < k; i++) { Item& I = IT[U.it[i]]; int j = o.k[i] < 0 ? I.a : I.col[o.k[i]]; out[j] = min(out[j], val); } }
    }
    return all;
  }
  // returns a lower bound; exact when *ex is set
  double solve(Comp& K, double* pick, int* ex, long limit) {
    C = &K; int n = K.u.size(); op.resize(n); mn.assign(n, 0); cur.assign(n, 0); ord.resize(n); for (int i = 0; i < n; i++) ord[i] = i; double D = 1.5, low = -1e18; lim = limit; *ex = 0;
    for (int round = 0; round < 12; round++, D *= 2.2) {
      double S = 0; for (int t = 0; t < n; t++) { build(t, K.u[t], D); S += mn[t]; } vector<double> key(n); for (int t = 0; t < n; t++) key[t] = op[t].size(); 
      // order: follow shared students from the unit with fewest options
      vector<char> us(n, 0); vector<char> hit(K.ns, 0); ord.clear(); for (int q = 0; q < n; q++) { int b = -1; double bs = 1e18; for (int t = 0; t < n; t++) if (!us[t]) { int h = 0; for (int i : K.u[t].it) h += hit[IT[i].st]; double s = key[t] - 1000. * h; if (s < bs) bs = s, b = t; } us[b] = 1; ord.push_back(b); for (int i : K.u[b].it) hit[IT[i].st] = 1; }
      suf.assign(n + 1, 0); for (int q = n - 1; q >= 0; q--) suf[q] = suf[q + 1] + mn[ord[q]]; ban.assign(K.ns, {}); inc = S + D + 2e-9; cnt = 0; best.clear(); rec(0, 0); low = max(low, S);
      if (cnt > lim) { return low; } if (!best.empty()) { *ex = 1; for (int t = 0; t < n; t++) for (int i = 0; i < (int)K.u[t].it.size(); i++) { int k = op[t][best[t]].k[i]; pick[K.u[t].it[i]] = k < 0 ? -1 : IT[K.u[t].it[i]].col[k]; } return inc; } low = max(low, S + D);
    }
    return low;
  }
};
extern "C" void eval(const double* c, const double* ub, int nc, const int* which, double* val, double* pick, int* ex, long lim, int th) {
#pragma omp parallel num_threads(th)
  { Solver S; S.c = c; S.ub = ub;
#pragma omp for schedule(dynamic, 16)
    for (int q = 0; q < nc; q++) val[q] = S.solve(CO[which[q]], pick, ex + q, lim); }
}
extern "C" void excess(const double* c, const double* ub, int nc, const int* which, const double* val, double room, double* out, int* ok, long lim, int th) {
#pragma omp parallel num_threads(th)
  { Solver S; S.c = c; S.ub = ub;
#pragma omp for schedule(dynamic, 8)
    for (int q = 0; q < nc; q++) ok[q] = S.excess(CO[which[q]], val[q], room, out, lim); }
}
