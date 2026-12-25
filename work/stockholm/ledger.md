# stockholm: notes
- Structure: minimum tollbooth problem, 416 nodes, 962 arcs, 45 commodities. Free columns are node potentials.
- Exact witness (MIPLIB solution 6): U = 120.
- Covers: a set P of arcs such that no toll vector supported outside P is feasible gives sum_P x >= 1, a CG cut of original rows (free columns cancel).
- Runs: 51833053478 structure; 51834494982 implicit hitting set, covering master optimum (floating point) 113 after 10 min.
- bc2.py: covers + mod-k cuts + local cuts (refuted by subtrees) + tree. Re-encoded copy of the MPS: L = 112 accepted by check_bound.py; replay on the original file pending (runs 51856229638, 51856241374). Floating-point master: run 51856252385.
