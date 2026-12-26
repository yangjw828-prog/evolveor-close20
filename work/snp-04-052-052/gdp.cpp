// Exact programme over residues. State (i, j, c) = (C0 mod 5, C1 mod 2, C4 mod NC): five batches of product 0 change the lot remainders like f0 batches of
// product 4, two batches of product 1 like f1. Costs int32 (1/1000, rounded down), nonnegative.
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
typedef int32_t I; typedef int64_t L; static const I BIG = 1000000000;
static inline void mp1(I* __restrict b, const I* __restrict a, I c, int n) { for (int k = 0; k < n; k++) { I v = a[k] + c; b[k] = v < b[k] ? v : b[k]; } }
static inline void shifted(I* b, const I* a, I c, int h, int n) { mp1(b, a + h, c, n - h); if (h) mp1(b + n - h, a, c, h); }
extern "C" {
// weeks 0..T-1. points of week t sorted by cost: off[t]..off[t+1] (x0,x1,pc); every missing point costs at least clip[t]. x4 lists likewise.
// tab[t*TL + base[r] + remainder]: price of the remainder of component r at the end of week t. fixed != 0: start at (0,0,0), else free start.
// keep: optional storage of the end-of-week values (T+1) * 10 * NC
I gdp(int T, int NC, int f0, int f1, const L* off, const int* x0, const int* x1, const I* pc, const I* clip, const L* off4, const int* x4, const I* pc4, const I* clip4, const int* use, const int* lot, const I* tab, int TL, const int* tb, int fixed, I* keep, L* work) {
  size_t S = (size_t)10*NC; std::vector<I> V(S, 0), A(S), B(S); L w = 0; I res = 0;
  for (int t = T-1; t >= 0; t--) {
    #pragma omp parallel for
    for (int s = 0; s < 10; s++) { int i = s/2, j = s%2; I* v = &V[(size_t)s*NC]; int r[3], st[3]; for (int q = 0; q < 3; q++) { L u = (L)i*use[q] + (L)j*use[3+q]; r[q] = (int)(((-u) % lot[q] + lot[q]) % lot[q]); st[q] = use[6+q] % lot[q]; }
      const I* q[3]; for (int k = 0; k < 3; k++) q[k] = tab + (size_t)t*TL + tb[k];
      for (int c = 0; c < NC; c++) { v[c] += q[0][r[0]] + q[1][r[1]] + q[2][r[2]]; for (int k = 0; k < 3; k++) { r[k] -= st[k]; if (r[k] < 0) r[k] += lot[k]; } } }
    if (keep) memcpy(keep + (size_t)(t+1)*S, V.data(), S*sizeof(I));
    // product 4
    #pragma omp parallel for reduction(+:w)
    for (int s = 0; s < 10; s++) { I* a = &A[(size_t)s*NC]; const I* v = &V[(size_t)s*NC]; I mn = *std::min_element(v, v + NC); for (int c = 0; c < NC; c++) a[c] = BIG; L p = off4[t]; I mx = BIG;
      for (; p < off4[t+1]; p++) { if (pc4[p] + mn >= mx) break; shifted(a, v, pc4[p], x4[p] % NC, NC); w++; if ((p - off4[t]) % 4 == 3) mx = *std::max_element(a, a + NC); }
      if (p == off4[t+1]) for (int c = 0; c < NC; c++) a[c] = std::min(a[c], clip4[t] + mn); }
    I mn = *std::min_element(A.begin(), A.end());
    #pragma omp parallel for schedule(dynamic,1) reduction(+:w)
    for (int s = 0; s < 10; s++) { int i = s/2, j = s%2; I* b = &B[(size_t)s*NC]; for (int c = 0; c < NC; c++) b[c] = BIG; I mx = BIG; L p = off[t];
      for (; p < off[t+1]; p++) { if (pc[p] + mn >= mx) break; int a0 = i + x0[p], a1 = j + x1[p]; L h = ((L)(a0/5)*f0 + (L)(a1/2)*f1) % NC; shifted(b, &A[(size_t)((a0%5)*2 + a1%2)*NC], pc[p], (int)h, NC); w++; if ((p - off[t]) % 32 == 31) mx = *std::max_element(b, b + NC); }
      if (p == off[t+1]) for (int c = 0; c < NC; c++) b[c] = std::min(b[c], clip[t] + mn); }
    V.swap(B);
  }
  if (keep) memcpy(keep, V.data(), S*sizeof(I)); if (work) *work = w;
  res = fixed ? V[0] : *std::min_element(V.begin(), V.end()); return res;
}
}
