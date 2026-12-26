// Whole-horizon exact programme of one plant (products 0, 1, 4). Costs int32 in 1/1000 units, rounded down, all nonnegative.
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
typedef int32_t I; typedef int64_t L;
static const I BIG = 1000000000;
static inline void mp1(I* __restrict b, const I* __restrict a, I c, int n) { for (int k = 0; k < n; k++) { I v = a[k] + c; b[k] = v < b[k] ? v : b[k]; } }
extern "C" {
// min-plus convolution of dense grids, entries >= cap are dropped
void conv2(const I* A, int a0, int a1, const I* B, int b0, int b1, I* C, I cap) {
  int c0 = a0 + b0 - 1, c1 = a1 + b1 - 1; for (L i = 0; i < (L)c0*c1; i++) C[i] = BIG;
  #pragma omp parallel for schedule(dynamic,2)
  for (int k = 0; k < c0; k++) for (int i = std::max(0, k - b0 + 1); i <= std::min(k, a0 - 1); i++) for (int j = 0; j < a1; j++) { I v = A[(L)i*a1 + j]; if (v < cap) mp1(C + (L)k*c1 + j, B + (L)(k - i)*b1, v, b1); }
  for (L i = 0; i < (L)c0*c1; i++) if (C[i] >= cap) C[i] = BIG;
}
// forward / backward values on windows, no remainders. state (t: end of week t-1, t = 0..T); lo0[t], n0[t], lo1[t], n1[t]; P[t] weekly grid p0[t] x p1[t]
// G0, G1: state costs at the end of week t-1 packed by offsets g0[t], g1[t]; F, B packed by offset o[t]. F includes the state cost, B does not.
void wide2(int T, const L* lo0, const int* n0, const L* lo1, const int* n1, const I* P, const L* po, const int* p0, const int* p1, const I* G0, const L* g0, const I* G1, const L* g1, const L* o, I* F, I* B) {
  for (L i = 0; i < o[T+1]; i++) F[i] = B[i] = BIG;
  F[o[0]] = 0;
  for (int t = 0; t < T; t++) {
    #pragma omp parallel for schedule(dynamic,1)
    for (int i2 = 0; i2 < n0[t+1]; i2++) for (int i = 0; i < n0[t]; i++) { L x = lo0[t+1] + i2 - lo0[t] - i; if (x < 0 || x >= p0[t]) continue; const I* q = P + po[t] + x*p1[t]; I* f = F + o[t+1] + (L)i2*n1[t+1]; const I* a = F + o[t] + (L)i*n1[t];
      for (int j = 0; j < n1[t]; j++) { I v = a[j]; if (v >= BIG) continue; L s = lo1[t] + j - lo1[t+1]; int k0 = std::max<L>(0, -s), k1 = std::min<L>(p1[t], n1[t+1] - s); if (k1 > k0) mp1(f + s + k0, q + k0, v, k1 - k0); } }
    #pragma omp parallel for
    for (int i = 0; i < n0[t+1]; i++) for (int j = 0; j < n1[t+1]; j++) { I& f = F[o[t+1] + (L)i*n1[t+1] + j]; L w = (L)f + G0[g0[t+1] + i] + G1[g1[t+1] + j]; f = w > BIG ? BIG : w; }
  }
  for (L i = o[T]; i < o[T+1]; i++) B[i] = 0;
  for (int t = T-1; t >= 0; t--) {
    std::vector<I> V((size_t)n0[t+1]*n1[t+1]); for (int i = 0; i < n0[t+1]; i++) for (int j = 0; j < n1[t+1]; j++) { size_t z = (size_t)i*n1[t+1] + j; V[z] = std::min<L>(BIG, (L)B[o[t+1] + z] + G0[g0[t+1] + i] + G1[g1[t+1] + j]); }
    #pragma omp parallel for schedule(dynamic,1)
    for (int i = 0; i < n0[t]; i++) for (int i2 = 0; i2 < n0[t+1]; i2++) { L x = lo0[t+1] + i2 - lo0[t] - i; if (x < 0 || x >= p0[t]) continue; const I* q = P + po[t] + x*p1[t]; const I* v = V.data() + (size_t)i2*n1[t+1];
      for (int j = 0; j < n1[t]; j++) { L s = lo1[t] + j - lo1[t+1]; int k0 = std::max<L>(0, -s), k1 = std::min<L>(p1[t], n1[t+1] - s); I m = BIG; for (int k = k0; k < k1; k++) { I w = q[k] + v[s + k]; m = w < m ? w : m; } I& b = B[o[t] + (L)i*n1[t] + j]; if (m < b) b = m; } }
  }
}
// backward values only, weeks 0..T-1, free end
void back2(int T, const L* lo0, const int* n0, const L* lo1, const int* n1, const I* P, const L* po, const int* p0, const int* p1, const I* G0, const L* g0, const I* G1, const L* g1, const L* o, I* B) {
  for (L i = 0; i < o[T+1]; i++) B[i] = i < o[T] ? BIG : 0;
  for (int t = T-1; t >= 0; t--) {
    std::vector<I> V((size_t)n0[t+1]*n1[t+1]); for (int i = 0; i < n0[t+1]; i++) for (int j = 0; j < n1[t+1]; j++) { size_t z = (size_t)i*n1[t+1] + j; V[z] = std::min<L>(BIG, (L)B[o[t+1] + z] + G0[g0[t+1] + i] + G1[g1[t+1] + j]); }
    #pragma omp parallel for schedule(dynamic,1)
    for (int i = 0; i < n0[t]; i++) for (int i2 = 0; i2 < n0[t+1]; i2++) { L x = lo0[t+1] + i2 - lo0[t] - i; if (x < 0 || x >= p0[t]) continue; const I* q = P + po[t] + x*p1[t]; const I* v = V.data() + (size_t)i2*n1[t+1];
      for (int j = 0; j < n1[t]; j++) { L s = lo1[t] + j - lo1[t+1]; int k0 = std::max<L>(0, -s), k1 = std::min<L>(p1[t], n1[t+1] - s); I m = BIG; for (int k = k0; k < k1; k++) { I w = q[k] + v[s + k]; m = w < m ? w : m; } I& b = B[o[t] + (L)i*n1[t] + j]; if (m < b) b = m; } }
  }
}
// exact programme. region states of week-end t: r0[t]..r0[t+1] entries (c0, c1), potential b (wide cost-to-go), f (wide cost so far, includes state cost)
// V_t[s][c] = cost-to-go - b[s] (excess), c = cumulative product 4 mod NC. Transition cost: P + G(s') + b[s'] - b[s] >= 0.
// lots: remainder of raw r at (c0,c1,c4) = (-(c0*u0+c1*u1+c4*u4)) mod lot, price table tab[(t)*TL + base[r] + rem]
// need: values with f[s] + b[s] + V >= T0 are set to BIG. out[0] = excess at the start, keep: optional storage of V_t (all t)
void full(int T, int NC, const L* r0, const L* rc0, const L* rc1, const I* rb, const I* rf, const I* rg, const I* P, const L* po, const int* p0, const int* p1, const I* Q4, const L* qo, const int* use, const int* lot, const I* tab, int TL, const int* tb, I T0, I* out, I* keep, const L* ko) {
  std::vector<I> V, A; { size_t n = r0[T+1] - r0[T]; V.assign(n*NC, 0); }
  for (int t = T; t >= 1; t--) {
    L n = r0[t+1] - r0[t];                                       // V: value after week t's state costs still missing: add remainder costs
    #pragma omp parallel for schedule(static)
    for (L s = 0; s < n; s++) { L z = r0[t] + s; I* v = &V[(size_t)s*NC]; L c0 = rc0[z], c1 = rc1[z]; int r[3], st[3]; for (int q = 0; q < 3; q++) { L u = c0*use[q] + c1*use[3+q]; r[q] = (int)(((-u) % lot[q] + lot[q]) % lot[q]); st[q] = use[6+q] % lot[q]; }
      const I *t0 = tab + (size_t)(t-1)*TL + tb[0], *t1 = tab + (size_t)(t-1)*TL + tb[1], *t2 = tab + (size_t)(t-1)*TL + tb[2]; int a0 = r[0], a1 = r[1]; I k = t2[r[2]]; I room = T0 - rf[z] - rb[z];
      for (int c = 0; c < NC; c++) { I w = v[c] >= BIG ? BIG : v[c] + k + t0[a0] + t1[a1]; v[c] = w >= room ? BIG : w; a0 -= st[0]; if (a0 < 0) a0 += lot[0]; a1 -= st[1]; if (a1 < 0) a1 += lot[1]; } }
    if (keep) memcpy(keep + ko[t], V.data(), sizeof(I)*(size_t)n*NC);
    A.assign((size_t)n*NC, BIG);
    #pragma omp parallel for schedule(dynamic,4)
    for (L s = 0; s < n; s++) { const I* v = &V[(size_t)s*NC]; I* a = &A[(size_t)s*NC]; I room = T0 - rf[r0[t]+s] - rb[r0[t]+s]; for (L x = qo[t-1]; x < qo[t]; x++) { I c = Q4[x]; if (c >= room) continue; int h = (int)((x - qo[t-1]) % NC); mp1(a, v + h, c, NC - h); if (h) mp1(a + NC - h, v, c, h); } }
    L m = r0[t] - r0[t-1]; std::vector<I> W((size_t)m*NC, BIG);
    #pragma omp parallel for schedule(dynamic,2)
    for (L s = 0; s < m; s++) { L z = r0[t-1] + s; I* w = &W[(size_t)s*NC]; for (L q = 0; q < n; q++) { L y = r0[t] + q; L x0 = rc0[y] - rc0[z], x1 = rc1[y] - rc1[z]; if (x0 < 0 || x1 < 0 || x0 >= p0[t-1] || x1 >= p1[t-1]) continue; I c = P[po[t-1] + x0*p1[t-1] + x1]; if (c >= BIG) continue; c += rg[y] + rb[y] - rb[z]; if ((L)rf[z] + rb[z] + c >= T0) continue; mp1(w, &A[(size_t)q*NC], c, NC); }
      for (int c = 0; c < NC; c++) if (w[c] >= BIG) w[c] = BIG; }
    V.swap(W);
  }
  out[0] = V[0]; if (keep) memcpy(keep + ko[0], V.data(), sizeof(I)*(size_t)NC);
}
}
