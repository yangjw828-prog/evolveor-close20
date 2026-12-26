// max over y in a box of  h.y + sum_b min_{a in b} (c_a - G_a y) - 1/2 |y - y0|^2 / T   by accelerated projected gradient on the simplex weights.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <omp.h>
using namespace std;
extern "C" int qp(int n, int m, int nb, const int* gp, const int* gi, const double* gv, const int* tp, const int* ti, const double* tv, const int* bs /* atoms sorted by block */, const double* c, const double* h, const double* T, const double* y0, const double* lo, const double* hi, double* lam, double* y, double* mn, double* out, int itmax, double ta, double tb, double base, int th) {
  omp_set_num_threads(th); vector<double> mu(lam, lam + n), nw(n), q(n), w(m), st(n), v(n), z(n), yl(m); vector<double> d(nb);
  auto yof = [&](const double* l, double* r) {
#pragma omp parallel for schedule(static, 256)
    for (int i = 0; i < m; i++) { double g = h[i]; for (int k = tp[i]; k < tp[i + 1]; k++) g -= tv[k] * l[ti[k]]; r[i] = min(hi[i], max(lo[i], y0[i] + T[i] * g)); } };
  auto Gy = [&](const double* r, double* o) {
#pragma omp parallel for schedule(static, 256)
    for (int a = 0; a < n; a++) { double g = 0; for (int k = gp[a]; k < gp[a + 1]; k++) g += gv[k] * r[gi[k]]; o[a] = g; } };
  for (int b = 0; b < nb; b++) { double x = 1e-6; for (int a = bs[b]; a < bs[b + 1]; a++) { double g = 0; for (int k = gp[a]; k < gp[a + 1]; k++) g += gv[k] * gv[k] * T[gi[k]]; x = max(x, g); } d[b] = x; for (int a = bs[b]; a < bs[b + 1]; a++) st[a] = 1 / sqrt(x); }
  for (int a = 0; a < n; a++) v[a] = 1 + .37 * ((a * 7919) % 101) / 101.; double L = 1;
  for (int k = 0; k < 40; k++) { for (int a = 0; a < n; a++) z[a] = v[a] * st[a];
#pragma omp parallel for schedule(static, 256)
    for (int i = 0; i < m; i++) { double g = 0; for (int e = tp[i]; e < tp[i + 1]; e++) g += tv[e] * z[ti[e]]; w[i] = g * T[i]; }
    Gy(w.data(), z.data()); double s = 0; for (int a = 0; a < n; a++) { z[a] *= st[a]; s += z[a] * z[a]; } s = sqrt(s); if (s < 1e-12) break; L = s; for (int a = 0; a < n; a++) v[a] = z[a] / s; }
  L *= 1.1; double t = 1, D = 0, pv = 0, bestpv = -1e300; int it; vector<double> yy(m);
  for (it = 0; it < itmax; it++) {
    if (it % 20 == 0 || it == itmax - 1) { yof(lam, yl.data()); Gy(yl.data(), q.data()); pv = 0; D = 0; for (int i = 0; i < m; i++) pv += h[i] * yl[i]; D = pv; for (int b = 0; b < nb; b++) { double x = 1e300; for (int a = bs[b]; a < bs[b + 1]; a++) { double r = c[a] - q[a]; x = min(x, r); D += lam[a] * r; } mn[b] = x; pv += x; }
      memcpy(y, yl.data(), m * sizeof(double)); if (D - pv < max(ta, tb * (pv - base))) break; }
    yof(mu.data(), yy.data()); Gy(yy.data(), q.data()); double dot = 0;
#pragma omp parallel reduction(+ : dot)
    { vector<double> p, s;
#pragma omp for schedule(static, 64)
      for (int b = 0; b < nb; b++) { int a0 = bs[b], k = bs[b + 1] - a0; if (k == 1) { nw[a0] = 1; continue; } double sg = 1 / (L * d[b]); p.resize(k); for (int e = 0; e < k; e++) p[e] = mu[a0 + e] - sg * (c[a0 + e] - q[a0 + e]);
        s = p; sort(s.begin(), s.end(), greater<double>()); double cs = 0, tht = 0; for (int e = 0; e < k; e++) { cs += s[e]; double r = (cs - 1) / (e + 1); if (s[e] - r > 0) tht = r; else break; } for (int e = 0; e < k; e++) { double x = max(p[e] - tht, 0.); dot += d[b] * (mu[a0 + e] - x) * (x - lam[a0 + e]); nw[a0 + e] = x; } } }
    double t2 = (1 + sqrt(1 + 4 * t * t)) / 2; if (dot > 0) { t2 = 1; memcpy(mu.data(), nw.data(), n * sizeof(double)); } else { double f = (t - 1) / t2; for (int a = 0; a < n; a++) mu[a] = nw[a] + f * (nw[a] - lam[a]); } memcpy(lam, nw.data(), n * sizeof(double)); t = t2; }
  out[0] = pv; out[1] = D - pv; out[2] = L; return it; }
