struct Mod { int n, R; std::vector<D> c, l, u, b; std::vector<std::vector<std::pair<int, D>>> row; std::vector<std::vector<int>> cr; std::vector<D> inc; };
static Mod readmod(const char *p) { FILE *f = fopen(p, "r"); Mod m; int nz; if (!f || fscanf(f, "%d %d %d", &m.n, &m.R, &nz) != 3) exit(1); m.c.resize(m.n); m.l = m.u = m.inc = m.c;
  for (int j = 0; j < m.n; j++) if (fscanf(f, "%lf %lf %lf", &m.c[j], &m.l[j], &m.u[j]) != 3) exit(1);
  m.row.resize(m.R); m.b.resize(m.R); m.cr.resize(m.n); for (int i = 0; i < m.R; i++) { int k; if (fscanf(f, "%d %lf", &k, &m.b[i]) != 2) exit(1); while (k--) { int j; D a; if (fscanf(f, "%d %lf", &j, &a) != 2) exit(1); m.row[i].push_back({j, a}); m.cr[j].push_back(i); } }
  for (auto &x : m.inc) if (fscanf(f, "%lf", &x) != 1) exit(1); fclose(f); return m; }
static Win mkwin(const Mod &m, const std::vector<int> &cols, const std::vector<D> &c) { Win w; w.n = cols.size(); w.col = cols; w.c = c; std::vector<int> pos(m.n, -1); for (int k = 0; k < w.n; k++) pos[cols[k]] = k, w.l.push_back(m.l[cols[k]]), w.u.push_back(m.u[cols[k]]);
  std::vector<char> seen(m.R, 0); w.rs.push_back(0);
  for (int j : cols) for (int i : m.cr[j]) if (!seen[i]) { seen[i] = 1; D fav = 0, lo = 0; for (auto &q : m.row[i]) { if (pos[q.first] < 0) fav += std::max(q.second * m.l[q.first], q.second * m.u[q.first]); else lo += std::min(q.second * m.l[q.first], q.second * m.u[q.first]); }
    D b = m.b[i] - fav; if (lo >= b - 1e-9) continue; for (auto &q : m.row[i]) if (pos[q.first] >= 0) w.ri.push_back(pos[q.first]), w.rv.push_back(q.second); w.rs.push_back(w.ri.size()); w.b.push_back(b); w.rid.push_back(i); }
  return w; }
