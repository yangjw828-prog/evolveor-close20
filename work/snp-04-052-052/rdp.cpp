// Backward dynamic programme for one plant over late weeks. Costs int32 (1/1000 cost units, rounded down).
// state at the end of a week: i0 = cumulative batches of product 0 - lo0, i1 = cumulative batches of product 1 - lo1 (tight) or parity (filler),
//                             c  = cumulative batches of product 4 (plus the part of product 1 in the filler case) in Z_NC
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <climits>
#include <omp.h>
typedef int32_t I; typedef int64_t L;
static const I BIG = 1000000000;
static inline void minplus(I* __restrict b, const I* __restrict a, I c, int n) { for (int k = 0; k < n; k++) { I v = a[k] + c; b[k] = v < b[k] ? v : b[k]; } }
extern "C" {
// T weeks. off[t]..off[t+1]: points (x0,x1,cost) of week t; off4 likewise (x4,cost). lo0,lo1[t+1 entries: index t = base at END of week t-1 for t=0: start]
// G0[t*n0+i], G1[t*n1+i] state costs; H: wide grid, HE[t][(C0-h0[t+1])*m1 + (C1-h1[t+1])] cost-to-go at the END of week t including the state cost (int32)
// res: use0[3],use1[3],use4[3], lot[3], per week price tables: rc[t][r] arrays packed: cost of remainder q of raw r in week t: tab[t*TL + base[r] + q]
// clip[t], clip4[t]: every omitted point of the week costs at least this much
void solve(int T, int n0, int n1, int filler, int NC, const int* off, const int* px0, const int* px1, const I* pc, const int* off4, const int* px4, const I* pc4,
           const L* lo0, const L* lo1, const I* G0, const I* G1, const I* HE, const L* h0, const L* h1, int m0, int m1,
           const I* SM, const I* top0, const I* top1, const I* bot0, const I* bot1,
           const int* use, const int* lot, const I* tab, int TL, const int* tb, const I* clip, const I* clip4, const int* shift1, int fold0, I* out, I* vmin, I* keep, I* first, int s0, int s1) {
  I m = BIG;
  size_t S = (size_t)n0*n1*NC; std::vector<I> V(S), A(S), B(S, 0);
  auto smin = [&](int t, L c0, L c1) -> I { L a = c0 - h0[t+1], q = filler ? 0 : c1 - h1[t+1]; I w = a >= m0 ? top0[t] : q >= m1 ? top1[t] : SM[((size_t)t*m0 + std::max<L>(a,0))*m1 + std::max<L>(q,0)]; if (a < 0) w = std::min(w, bot0[t]); if (q < 0) w = std::min(w, bot1[t]); return w; };
  auto wide = [&](const I* H, int t, L c0, L c1) -> I { L a = c0 - h0[t+1], b = filler ? 0 : c1 - h1[t+1]; if (a >= m0) return top0[t]; if (b >= m1) return top1[t]; if (a < 0) return bot0[t]; if (b < 0) return bot1[t]; return H[((size_t)t*m0 + a)*m1 + b]; };
  for (int t = T-1; t >= 0; t--) {
    // end-of-week state cost + continuation (B holds the value before the next week's production)
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n0; i++) for (int j = 0; j < n1; j++) {
      L c0 = lo0[t+1] + i, c1 = filler ? j : lo1[t+1] + j; I g = std::min<L>(BIG/2, (L)G0[t*n0+i] + (filler ? 0 : G1[t*n1+j])); size_t o = ((size_t)i*n1+j)*NC; I* v = &V[o]; const I* b = &B[o];
      int r[3], st[3]; for (int q = 0; q < 3; q++) { L u = c0*use[q] + c1*use[3+q]; r[q] = (int)(((-u) % lot[q] + lot[q]) % lot[q]); st[q] = use[6+q] % lot[q]; }
      const I *t0 = tab + (size_t)t*TL + tb[0], *t1 = tab + (size_t)t*TL + tb[1], *t2 = tab + (size_t)t*TL + tb[2]; int a0 = r[0], a1 = r[1]; I k = g + t2[r[2]];   // product 4 does not use the third component
      for (int c = 0; c < NC; c++) { I w = b[c] + k + t0[a0] + t1[a1]; v[c] = w > BIG ? BIG : w; a0 -= st[0]; if (a0 < 0) a0 += lot[0]; a1 -= st[1]; if (a1 < 0) a1 += lot[1]; }
    }
    I mn = BIG; for (size_t q = 0; q < S; q++) mn = std::min(mn, V[q]);
    // smallest value over states outside the window (wide grid, no remainders)
    I oh = std::min(bot0[t], filler ? BIG : bot1[t]);
    for (int a = 0; a < m0; a++) { L c0 = h0[t+1] + a; bool in0 = c0 >= lo0[t+1]; const I* r = HE + ((size_t)t*m0 + a)*m1; if (filler) { if (!in0) oh = std::min(oh, r[0]); continue; }
      for (int q = 0; q < m1; q++) { L c1 = h1[t+1] + q; if (!(in0 && c1 >= lo1[t+1])) oh = std::min(oh, r[q]); } }
    I all = std::min(mn, oh);
    vmin[t] = mn; vmin[T+t] = all; if (keep) memcpy(keep + (size_t)t*S, V.data(), sizeof(I)*S);
    // product 4
    #pragma omp parallel for
    for (int i = 0; i < n0*n1; i++) { I* a = &A[(size_t)i*NC]; I rm = BIG; { const I* q = &V[(size_t)i*NC]; for (int c = 0; c < NC; c++) rm = std::min(rm, q[c]); } I k0 = std::min<L>(BIG, (L)clip4[t] + rm); for (int c = 0; c < NC; c++) a[c] = k0; const I* v = &V[(size_t)i*NC]; for (int p = off4[t]; p < off4[t+1]; p++) { int x = px4[p] % NC; minplus(a, v + x, pc4[p], NC - x); minplus(a + NC - x, v, pc4[p], x); } }
    // products 0 and 1. Surplus beyond the window is folded back by whole periods (5 batches of product 0, 2 of product 1): same remainders, smaller stock cost
    // free start: the first week is evaluated for a larger range of start values and only the minimum is kept
    bool fs = t == 0 && !first; int r0 = fs ? s0 : n0, r1 = fs && !filler ? s1 : n1;
    #pragma omp parallel for collapse(2) schedule(dynamic,8) reduction(min:m)
    for (int i = 0; i < r0; i++) for (int j = 0; j < r1; j++) {
      std::vector<I> tmp; if (fs) tmp.resize(NC);
      I* b = fs ? tmp.data() : &B[((size_t)i*n1+j)*NC]; I lowc = std::min<L>(BIG, (L)clip[t] + all); for (int c = 0; c < NC; c++) b[c] = BIG;
      for (int p = off[t]; p < off[t+1]; p++) {
        L c0 = lo0[t] + i + px0[p], c1 = filler ? 0 : lo1[t] + j + px1[p]; L i2 = c0 - lo0[t+1], j2 = filler ? ((j + px1[p]) & 1) : c1 - lo1[t+1];
        if (i2 < 0 || j2 < 0) { lowc = std::min(lowc, pc[p] + wide(HE, t, c0, c1)); continue; }
        L x = filler ? shift1[(j + px1[p]) >> 1] : 0;            // parity j plus x1 batches = parity j2 plus ((j+x1)/2) pairs; a pair is a shift on Z_NC
        if (i2 >= n0) { L k = (i2 - n0 + 5) / 5; i2 -= 5*k; x += k*fold0; }
        if (j2 >= n1) { L k = (j2 - n1 + 2) / 2; j2 -= 2*k; x += k*(L)shift1[1]; }
        x %= NC; const I* a = &A[((size_t)i2*n1+j2)*NC]; minplus(b, a + x, pc[p], NC - x); if (x) minplus(b + NC - x, a, pc[p], x);
      }
      if (lowc < BIG) for (int c = 0; c < NC; c++) b[c] = std::min(b[c], lowc);
      if (t == 0) for (int c = 0; c < NC; c++) m = std::min(m, b[c]);
    }
  }
  *out = m; if (first) memcpy(first, B.data(), sizeof(I)*S);
  // best start value per (i0,i1), for diagnostics
}
// wide grid without remainders. Outside the grid the cost-to-go is at least top (surplus) or bot (this week's shortage cost)
// SM[t][i][j] = min of the end-of-week values over all states with C0 >= , C1 >= (bound for omitted points: production never lowers C)
void wide(int T, int m0, int m1, int filler, const int* off, const int* px0, const int* px1, const I* pc, const L* h0, const L* h1, const I* G0, const I* G1, const I* top0, const I* top1, const I* bot0, const I* bot1, const I* clip, I* HE, I* SM, I* HS) {
  std::vector<I> B((size_t)m0*m1, 0);
  for (int t = T-1; t >= 0; t--) {
    I* v = HE + (size_t)t*m0*m1; I* sm = SM + (size_t)t*m0*m1;
    for (int i = 0; i < m0; i++) for (int j = 0; j < m1; j++) { L w = (L)G0[(size_t)t*m0+i] + (filler ? 0 : G1[(size_t)t*m1+j]) + B[(size_t)i*m1+j]; v[(size_t)i*m1+j] = (I)std::min<L>(BIG/2, w); }
    for (int i = m0-1; i >= 0; i--) for (int j = m1-1; j >= 0; j--) { I w = v[(size_t)i*m1+j]; w = std::min(w, i+1 < m0 ? sm[(size_t)(i+1)*m1+j] : top0[t]); if (!filler) w = std::min(w, j+1 < m1 ? sm[(size_t)i*m1+j+1] : top1[t]); sm[(size_t)i*m1+j] = w; }
    for (int i = 0; i < m0; i++) for (int j = 0; j < m1; j++) {
      L a = h0[t] + i - h0[t+1], q = filler ? 0 : h1[t] + j - h1[t+1]; I s0 = a >= m0 ? top0[t] : q >= m1 ? top1[t] : sm[(size_t)std::max<L>(a,0)*m1 + std::max<L>(q,0)]; if (a < 0) s0 = std::min(s0, bot0[t]); if (q < 0) s0 = std::min(s0, bot1[t]);
      I b = t ? (I)std::min<L>(BIG, (L)s0 + clip[t]) : BIG;
      for (int p = off[t]; p < off[t+1]; p++) { L i2 = a + px0[p], j2 = filler ? 0 : q + px1[p]; I w;
        if (i2 >= m0) w = top0[t]; else if (j2 >= m1) w = top1[t]; else if (i2 < 0) w = bot0[t]; else if (j2 < 0) w = bot1[t]; else w = v[(size_t)i2*m1+j2];
        b = std::min(b, pc[p] + w); }
      B[(size_t)i*m1+j] = b; }
  }
  memcpy(HS, B.data(), sizeof(I)*(size_t)m0*m1);
}
}
