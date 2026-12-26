// Improve one plant near the best solution: state = deviations of the cumulative batches of products 0, 1, 4. Plain float arithmetic (every result is re-evaluated exactly).
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
#include <omp.h>
typedef float R; static const R INFTY = 1e18f;
static inline int md(long a, int m) { long r = a % m; return (int)(r < 0 ? r + m : r); }
extern "C" {
// T weeks, a0,a1,a4 half widths; C[t][3] cumulative batches of the base plan, X[t][3] weekly; grid P[t] (p0 x p1) floats at offset po[t]; Q4[t] costs of x4 = 0..q4-1 (inf = not allowed)
// load: w0,w1,w4, need[t], price yl[t], pen; G0[t][2a0+1], G1[t][2a1+1], G4[t][2a4+1]
// raws: nr, lot2, use2[3] (doubled), rest2[t] usage of all fixed production, price s[t][r]
// path out: x0,x1,x4 per week. returns best value
double pdp(int T, int a0, int a1, int a4, const long* C, const int* X, const R* P, const long* po, const int* p0, const int* p1, const R* Q4, int q4, const double* w, const double* need, const double* yl, double pen, const R* G0, const R* G1, const R* G4, int nr, const int* lot2, const long* use2, const long* rest2, const R* s, int endfix, int* path) {
  int n0 = 2*a0+1, n1 = 2*a1+1, n4 = 2*a4+1; size_t S = (size_t)n0*n1*n4; std::vector<std::vector<R>> V(T+1, std::vector<R>(S, INFTY)); V[0][((size_t)a0*n1 + a1)*n4 + a4] = 0;
  auto lc = [&](int t, int x0, int x1, int x4) { double g = w[0]*x0 + w[1]*x1 + w[2]*x4 - need[t]; return (R)(g >= -1e-9 ? yl[t]*g : (yl[t] - pen)*g); };
  for (int t = 0; t < T; t++) { const std::vector<R>& A = V[t]; std::vector<R>& B = V[t+1];
    std::vector<char> live(n0*n1, 0); for (int i = 0; i < n0*n1; i++) for (int c = 0; c < n4; c++) if (A[(size_t)i*n4 + c] < INFTY) { live[i] = 1; break; }
    #pragma omp parallel for collapse(2) schedule(dynamic,2)
    for (int j0 = 0; j0 < n0; j0++) for (int j1 = 0; j1 < n1; j1++) { R* b = &B[((size_t)j0*n1 + j1)*n4];
      if (G0[t*n0 + j0] < INFTY && G1[t*n1 + j1] < INFTY)
      for (int i0 = 0; i0 < n0; i0++) for (int i1 = 0; i1 < n1; i1++) { if (!live[i0*n1 + i1]) continue; int x0 = X[3*t] + j0 - i0, x1 = X[3*t+1] + j1 - i1; if (x0 < 0 || x1 < 0 || x0 >= p0[t] || x1 >= p1[t]) continue; R c = P[po[t] + (long)x0*p1[t] + x1]; if (c >= INFTY) continue; const R* a = &A[((size_t)i0*n1 + i1)*n4];
        for (int x4 = 0; x4 < q4; x4++) { R c4 = Q4[(long)t*q4 + x4]; if (c4 >= INFTY) continue; R k = c + c4 + lc(t, x0, x1, x4); int sh = x4 - X[3*t+2]; int lo = std::max(0, sh), hi = std::min(n4, n4 + sh); for (int z = lo; z < hi; z++) { R v = a[z - sh] + k; b[z] = v < b[z] ? v : b[z]; } } }
      R g = G0[t*n0 + j0] + G1[t*n1 + j1]; for (int z = 0; z < n4; z++) { if (b[z] >= INFTY) continue; long c0 = C[3*t] + j0 - a0, c1 = C[3*t+1] + j1 - a1, c4 = C[3*t+2] + z - a4; R e = g + G4[t*n4 + z]; for (int r = 0; r < nr; r++) { long u = rest2[(long)t*nr + r] + c0*use2[3*r] + c1*use2[3*r+1] + c4*use2[3*r+2]; e += s[t*nr + r]*0.5f*md(-u, lot2[r]); } b[z] += e; } } }
  size_t e = 0; R best = INFTY; if (endfix) { e = ((size_t)a0*n1 + a1)*n4 + a4; best = V[T][e]; } else for (size_t q = 0; q < S; q++) if (V[T][q] < best) { best = V[T][q]; e = q; }
  if (best >= INFTY) return 1e18;
  for (int t = T-1; t >= 0; t--) { int z = e % n4, j1 = (e / n4) % n1, j0 = e / n4 / n1; long c0 = C[3*t] + j0 - a0, c1 = C[3*t+1] + j1 - a1, c4 = C[3*t+2] + z - a4; R add = G0[t*n0 + j0] + G1[t*n1 + j1] + G4[t*n4 + z]; for (int r = 0; r < nr; r++) { long u = rest2[(long)t*nr + r] + c0*use2[3*r] + c1*use2[3*r+1] + c4*use2[3*r+2]; add += s[t*nr + r]*0.5f*md(-u, lot2[r]); }
    R bv = INFTY; size_t be = 0; for (int i0 = 0; i0 < n0; i0++) for (int i1 = 0; i1 < n1; i1++) { int x0 = X[3*t] + j0 - i0, x1 = X[3*t+1] + j1 - i1; if (x0 < 0 || x1 < 0 || x0 >= p0[t] || x1 >= p1[t]) continue; R c = P[po[t] + (long)x0*p1[t] + x1]; if (c >= INFTY) continue; const R* a = &V[t][((size_t)i0*n1 + i1)*n4];
      for (int x4 = 0; x4 < q4; x4++) { R c4_ = Q4[(long)t*q4 + x4]; int q = z - (x4 - X[3*t+2]); if (c4_ >= INFTY || q < 0 || q >= n4) continue; R v = a[q] + c + c4_ + lc(t, x0, x1, x4); if (v < bv) { bv = v; be = ((size_t)i0*n1 + i1)*n4 + q; path[3*t] = x0; path[3*t+1] = x1; path[3*t+2] = x4; } } }
    e = be; }
  return best;
}
}
