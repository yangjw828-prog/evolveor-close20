# stockholm: notes
- Structure: minimum tollbooth problem, 416 nodes, 962 arcs, 45 commodities. Free columns are node potentials.
- Exact witness (MIPLIB solution 6): U = 120.
- Covers: a set P of arcs such that no toll vector supported outside P is feasible gives sum_P x >= 1, a CG cut of original rows (free columns cancel).
- Runs: 51833053478 structure; 51834494982 implicit hitting set, covering master optimum (floating point) 113 after 10 min.
