"""Write model.txt (floats) and windows.txt for the decomposition search."""
import sys, os, numpy as np, scipy.sparse as sp, highspy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import mps, check_primal
def model(path, sol):
    m = mps.read(path); n = 1024; I = [i for j in range(n) for i, _ in m.col[j]]; J = [j for j in range(n) for _ in m.col[j]]; V = [float(a) for j in range(n) for _, a in m.col[j]]
    A = sp.csr_matrix((V, (I, J)), shape=(len(m.rname), n)); A.sort_indices(); b = np.array([float(v) for v in m.lo]); c = np.array([float(v) for v in m.cost[:n]])
    x = np.array([int(v) for v in check_primal.read_sol(m, sol)[:n]]); return m, A, b, c, x
def rootlp(A, b, c):
    h = highspy.Highs(); h.setOptionValue('output_flag', False); lp = highspy.HighsLp(); n = len(c); lp.num_col_ = n; lp.num_row_ = len(b); lp.col_cost_ = c; lp.col_lower_ = np.zeros(n); lp.col_upper_ = np.full(n, 255.); lp.row_lower_ = b; lp.row_upper_ = np.full(len(b), highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data; h.passModel(lp); h.run(); s = h.getSolution()
    y = np.array(s.row_dual); y[np.abs(y) < 1e-9] = 0; return np.array(s.col_value), y, c - A.T @ y, h.getInfo().objective_function_value
def clusters(A, x, y, cap, ethr):
    I = np.flatnonzero(y); J = np.flatnonzero(np.abs(x - x.round()) > 1e-6); B = abs(A[I][:, J]).toarray(); N = B / np.sqrt((B ** 2).sum(1))[:, None]; W = N @ N.T; np.fill_diagonal(W, 0); cl = [[i] for i in range(len(I))]
    while True:
        best = None
        for a in range(len(cl)):
            for q in range(a + 1, len(cl)):
                if len(cl[a]) + len(cl[q]) <= cap:
                    w = W[np.ix_(cl[a], cl[q])].sum() / min(len(cl[a]), len(cl[q]))
                    if best is None or w > best[0]: best = (w, a, q)
        if best is None or best[0] < 0.01: break
        _, a, q = best; cl[a] += cl[q]; del cl[q]
    ext = []
    for K in cl: e = W[K].sum(0); e[K] = 0; ext.append([i for i in np.argsort(-e) if e[i] > ethr])
    return I, cl, ext
def dump(A, b, c, x, path):
    with open(path, 'w') as f:
        f.write('%d %d %d\n' % (len(c), len(b), A.nnz)); f.write(''.join('%.17g 0 255\n' % v for v in c))
        for i in range(len(b)): s = slice(A.indptr[i], A.indptr[i + 1]); f.write('%d %.17g ' % (s.stop - s.start, b[i]) + ' '.join('%d %.17g' % q for q in zip(A.indices[s], A.data[s])) + '\n')
        f.write(' '.join(map(str, x)) + '\n')
def windows(A, y, rc, I, cl, ext, beta, path):
    cnt = np.zeros(len(I)); supp = np.zeros(A.shape[1]); S = []
    for k, K in enumerate(cl): cnt[ext[k]] += 1; S.append(np.unique(A[I[K + ext[k]]].indices)); supp[S[k]] += 1
    with open(path, 'w') as f:
        f.write('%d\n' % len(cl))
        for k, K in enumerate(cl):
            w = np.zeros(len(y)); w[I[K]] = [1 - beta if cnt[i] else 1 for i in K]; w[I[ext[k]]] = beta / cnt[ext[k]]; ck = A.T @ (w * y) + rc / np.maximum(supp, 1)
            f.write('%d ' % len(S[k]) + ' '.join('%d %.17g' % (j, ck[j]) for j in S[k]) + '\n')
if __name__ == '__main__':
    mp, sol, od, cap, ethr, beta = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    m, A, b, c, x = model(mp, sol); xl, y, rc, z = rootlp(A, b, c); print('LP', z, 'incumbent', c @ x); I, cl, ext = clusters(A, xl, y, cap, ethr)
    print(len(cl), 'windows core', [len(k) for k in cl], 'ext', [len(e) for e in ext]); dump(A, b, c, x, od + '/model.txt'); windows(A, y, rc, I, cl, ext, beta, od + '/windows.txt')
