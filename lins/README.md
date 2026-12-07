# Lin, Lim & Bard (2016) on TROTS patient 107

Reference: *Benders decomposition and an IP-based heuristic for selecting IMRT treatment beam
angles*, EJOR 251 (2016) 715-726. Paper copy: `../paper/lin2016.pdf`.

This folder is separate from `../bao_fmo`. `thesis_src/` is a copy of the thesis code, used only
to load the same patient and to score plans the same way.

| ID | Method | Paper |
|---|---|---|
| L0 | Model (2) given straight to the MIP solver | "CPLEX" column of Table 4 |
| L1 | Traditional Benders, two-phase | Fig. 1 |
| L2 | Modern Benders, lazy constraints | Fig. 2 |
| L3 | LP-rounding heuristic | Fig. 3 |
| L4 | LP rounding, then local branching | Fig. 3 + Fig. 4 |

SA-LNS in Table 4 comes from a different paper (Lim et al. 2014) and is not included.

**Same resources as the thesis campaign:** patient 107, same machine, same Gurobi 13.0.3, 12 threads,
seed 0, 3600 s per run, n in {3, 4, 5, 7, 9}. All solver and master time counts.

Paper parameters used as printed (P1/P2): theta_U 1.05, theta_L 0.97, L_v 0.94, U_v 1.15, phi 0.3,
all lambdas 1, phase-1 target 95 %, k_min 1, k_max 3.

## Adaptations and choices (not in the paper)

1. Gurobi replaces CPLEX 12.4, and Python replaces Java.
2. The dose is relative to the prescription (78 Gy here, 76 Gy in the paper), as in the paper.
3. The OARs are the five TROTS OARs of the thesis (the paper had bladder and rectum only). The paper's
   model has no hard OAR limits, so none are imposed, which is a real difference from the thesis model.
4. Keep 12 angles (U* = N − 12 = 11; the paper keeps 12 of 36).
5. M_ab = U_v / max_v d_vb. The paper defers this to Lim et al. (2007), which was not available here.
   It is valid because D_v <= U_v and doses are non-negative.
6. Voxel-dominance reduction (Section 3, second bullet) is skipped; the other two are applied.
7. The Benders subproblem and LP relaxation use exact row generation.
8. Fig. 1 Step 3 says "LP relaxation of model (7)"; from the text it must be the integer master.
9. Fig. 4 reads "if k < k_max", but the text says k = 3 was tried, so k <= k_max is used.
10. Phase 1 stops early at 50 % of the time limit (no cap in the paper; its largest used 47 %).
11. A fractional master point can make the subproblem infeasible, for which the paper has no rule;
    phase 1 then stops and is reported in `info`.
12. LP rounding has at most 70 % of the time limit for its LPs, leaving time for the reduced IP. If an LP
    run ends early, the reduced IP keeps more angles. The top-n LP solution is the MIP start.
13. W >= W_LP in phase 2 (Lemma 2 needs this bound; the paper states W >= 0).
14. tau = 40 % of the limit (the paper used 2 h of 5 h). Stage 1 and stage 2 share the 1-hour limit.

## Matching the thesis instance (`experiment.match_thesis: true`)

With this switch on, the runs use the thesis values in place of the paper's where the two can be the same:
target band L = 0.95 and U = 1.04 (paper 0.94 and 1.15), hard OAR, PTV-shell and patient max-dose limits as
explicit rows, beamlet cap M_ab = min(U_v / max d, WL), and exact cardinality Σψ = n. θ_U and θ_L are clipped
into the band, which makes θ_U = 1.04. Lin's objective (2a), its soft terms with φ = 0.3, its cut family and its
algorithms are unchanged, because those define the method. Hard rows are added by row generation in the LPs and
by lazy constraints in the MIPs; both are exact. Item 3 above describes the paper's model with the switch off.

Memory: each Gurobi solve has `SoftMemLimit` 6 GB (`experiment.soft_mem_limit_gb`). A solve that reaches it stops
with its best solution so far; the run records how often this happened in `mem_limit_hits`. The thesis runs had
no such cap, and V0 was killed several times at n = 9 for lack of memory.

## Run

    experiments/queue_lin.sh                 # waits for the thesis campaign, runs everything
    python experiments/run_lin.py --compare  # rebuilds experiments/results/COMPARISON.md

Results: `experiments/results/runs.csv`, `COMPARISON.md`, `comparison.csv`; logs in `logs/`.
Tests: `python -m pytest tests` (each exact method must match brute force on toy data).
