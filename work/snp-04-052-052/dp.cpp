// Exact integer dynamic programme for one plant.
// State: cumulative batches (x1,x2,x5) relative to a reference path, dense box. Costs are int64 (micro units), all non-negative.
// Returns min(DP optimum, cheapest cost at which a path left the box) so truncation is always safe.
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
typedef int64_t L;
static const L INF = (L)4e18;
extern "C" {
// T weeks; nstage stages per week given by stage arrays. stage kinds: 0 = (a,b) step on dims 0,1; 1 = step on dim 2
// pts[off[s]..off[s+1]) : da, db, cost  (already relative to the reference step)
// week w consists of stages wk[w]..wk[w+1)
// raws: for week w, raw r: s[w*R+r] micro cost per unit, lot[r], base[w*R+r] = (n0 - usage(reference)) , coef[r*3+k], phi[w*R+r] micro units fraction,
//       room[w*R+r]: usage above reference allowed (hard), or INF
// lo/hi[w*3+k]: bounds on the deviation of cumulative x_k at the end of week w
L solve(int T, const int* R, const int* wk, const int* kind, const int* off, const int* da, const int* db, const L* cost,
        int nr, const L* s, const L* lot, const L* base, const L* coef, const L* phi, const L* room, const L* lo, const L* hi,
        L cap, int back, int* path, L* leave, L* weekmin, L* final_dev, const L* dc) {
  int n0 = 2*R[0]+1, n1 = 2*R[1]+1, n2 = 2*R[2]+1; size_t N = (size_t)n0*n1*n2;
  std::vector<L> A(N, INF), B(N), rm((size_t)n0*n1); auto id = [&](int i,int j,int k){ return ((size_t)i*n1+j)*n2+k; };
  A[id(R[0],R[1],R[2])] = 0; *leave = INF; int S = wk[T];
  std::vector<uint16_t> bk; if (back) bk.assign((size_t)S*N, 65535);
  for (int w = 0; w < T; w++) {
    for (int st = wk[w]; st < wk[w+1]; st++) {
      std::fill(B.begin(), B.end(), INF); uint16_t* bp = back ? &bk[(size_t)st*N] : nullptr;
      if (kind[st] == 0) for (int i = 0; i < n0; i++) for (int j = 0; j < n1; j++) { L m = INF; const L* a = &A[id(i,j,0)]; for (int k = 0; k < n2; k++) m = std::min(m, a[k]); rm[(size_t)i*n1+j] = m; }
      for (int p = off[st]; p < off[st+1]; p++) {
        L c = cost[p]; uint16_t tag = (uint16_t)(p-off[st]);
        if (kind[st] == 0) {
          for (int i = 0; i < n0; i++) { int i2 = i+da[p];
            for (int j = 0; j < n1; j++) { int j2 = j+db[p]; L m = rm[(size_t)i*n1+j]; if (m >= INF) continue; const L* a = &A[id(i,j,0)];
              if (m+c > cap || i2 < 0 || i2 >= n0 || j2 < 0 || j2 >= n1) { *leave = std::min(*leave, m+c); continue; }
              L* b = &B[id(i2,j2,0)];
              if (back) { uint16_t* q = bp+id(i2,j2,0); for (int k = 0; k < n2; k++) { L v = a[k]+c; if (a[k] < INF && v < b[k]) { b[k] = v; q[k] = tag; } } }
              else for (int k = 0; k < n2; k++) { L v = a[k] < INF ? a[k]+c : INF; b[k] = std::min(b[k], v); }
            } }
        } else {
          int d = da[p];
          for (size_t r = 0; r < (size_t)n0*n1; r++) { const L* a = &A[r*n2]; L* b = &B[r*n2];
            for (int k = 0; k < n2; k++) if (a[k] < INF) { int k2 = k+d; if (k2 < 0 || k2 >= n2) { *leave = std::min(*leave, a[k]+c); continue; }
              L v = a[k]+c; if (v < b[k2]) { b[k2] = v; if (back) bp[r*n2+k2] = tag; } } }
        }
      }
      A.swap(B);
    }
    L wm = INF;
    for (int i = 0; i < n0; i++) for (int j = 0; j < n1; j++) for (int k = 0; k < n2; k++) {
      L& v = A[id(i,j,k)]; if (v >= INF) continue; L x[3] = {i-R[0], j-R[1], k-R[2]};
      bool ok = true; if (dc) { const L* z = dc + (size_t)w*(n0+n1+n2); v += z[i] + z[n0+j] + z[n0+n1+k]; }
      for (int q = 0; q < 3; q++) if (x[q] < lo[w*3+q] || x[q] > hi[w*3+q]) ok = false;
      if (ok) for (int r = 0; r < nr; r++) { L u = coef[r*3]*x[0]+coef[r*3+1]*x[1]+coef[r*3+2]*x[2]; if (u > room[w*nr+r]) { ok = false; break; }
        L sc = s[w*nr+r]; if (!sc) continue; L m = (base[w*nr+r]-u) % lot[r]; if (m < 0) m += lot[r];
        v += sc*m + (L)(((__int128)sc*phi[w*nr+r])/1000000); }
      if (!ok) { v = INF; continue; }
      if (v > cap) { *leave = std::min(*leave, v); v = INF; continue; }
      wm = std::min(wm, v);
    }
    weekmin[w] = wm;
  }
  size_t bi = 0; for (size_t q = 0; q < N; q++) if (A[q] < A[bi]) bi = q;
  L best = A[bi];
  if (back && best < INF) { int i = bi/((size_t)n1*n2), j = (bi/n2)%n1, k = bi%n2; final_dev[0]=i-R[0]; final_dev[1]=j-R[1]; final_dev[2]=k-R[2];
    for (int st = S-1; st >= 0; st--) { int p = bk[(size_t)st*N+id(i,j,k)]; path[st] = p; p += off[st]; if (kind[st] == 0) { i -= da[p]; j -= db[p]; } else k -= da[p]; } }
  return best;
}
}
