# bao_fmo — Strengthened Benders Decomposition for Integrated BAO–FMO in IMRT

Computational implementation of the MPhil thesis *Strengthening Mixed Integer Linear
Formulations for Beam Orientation Optimization in Intensity Modulated Radiation Therapy*
(Hafsa Sohail, University of Gujrat, 2024–2026), run on the TROTS Prostate_VMAT data.

The detailed specification (`ALGORITHM_SPEC.md`) is kept with the thesis materials, not in this repository. Every number below is set in
`config/default.yaml`.

---

## 1. What is solved

Pick at most `n` of the `N = 23` coplanar gantry angles, and the intensity `w_ip ≥ 0` of
every beamlet of the chosen beams, so that:

* every PTV voxel receives a dose in `[L·PD, U·PD]` (PD = 78 Gy),
* every OAR voxel stays under its limit `DL_k`,
* the weighted mean OAR dose `Σ_k (PF_k/M_k) Σ_j D_jk` is as small as possible.

This is the thesis MILP **(3.3.1)**. It is solved by:

| ID | Method | Feasibility cuts | Optimality cuts |
|---|---|---|---|
| V0 | monolithic MILP (3.3.1) | — | — |
| V1 | classical Benders | Farkas (3.5.7) | dual (3.5.4) |
| V2 | Benders + MIS | IIS-strengthened (§3.6), fallback classical, then no-good | dual (3.5.4) |
| V3 | Benders + MW | Farkas (3.5.7) | Magnanti–Wong (3.7.1) |
| **V4** | **full hybrid: the thesis method** | IIS-strengthened | Magnanti–Wong |
| V5 | V4 as one branch-and-bound tree with lazy constraints (§5.7 Version B) | IIS-strengthened | Magnanti–Wong |
| V6 | V4 with the Papadakos core-point variant | IIS-strengthened | Papadakos |

V5 and V6 are performance extensions. They are not part of the thesis.

## 2. Thesis → code map

| Thesis | What | Code |
|---|---|---|
| §3.2, (3.3.1) | sets, data, MILP | `src/instance.py`, `src/compact.py`, `src/monolithic.py` |
| §3.4.1, (3.4.1) | FMO subproblem Φ(b̄) | `src/subproblem.py` (`Subproblem.solve`, Algorithm 2) |
| (3.4.2) | relaxed master problem | `src/master.py` (iterative), `src/benders.py::LazyBenders` (single tree) |
| (3.5.1)–(3.5.2) | compact form and dual | `src/compact.py`, `src/farkas.py` (solver → thesis signs) |
| (3.5.3)–(3.5.4) | classical optimality cut | `src/cuts.py::optimality_cut` |
| (3.5.6)–(3.5.7) | classical feasibility cut | `src/cuts.py::feasibility_cut` |
| §3.6 | IIS/MIS-strengthened feasibility cut | `src/iis.py` (Path A deletion filter / Path B `computeIIS`) |
| §3.7.1 | core point `b⁰ = n/(2N)`, update `λb⁰ + (1−λ)b̄` | `src/benders.py::Benders.evaluate` |
| (3.7.1) | Magnanti–Wong auxiliary dual | `src/dual_lp.py::mw_auxiliary` |
| §3.8, Algorithms 1–3 | main loop and cut selection | `src/benders.py` |
| Props. 4.2–4.7 | validity of each cut | `src/validity.py` (each cut is checked before it enters the master) |
| §4.8 | counterexample: cardinality cuts are invalid | `tests/test_counterexample.py`, `src/cuts.py::cardinality_cut` (refused) |

Every cut is verified numerically before it is added:

* dual feasibility, or Farkas conditions (F1)–(F3), on the **full** system;
* it must not cut off any beam set already evaluated as feasible.

A cut that fails is logged and counted, and a weaker valid cut is used instead. The
lower bound must never decrease; the run stops with an error if it does.

## 3. Adaptations required by the data (to be stated in the thesis)

1. **L is measured, not assumed.** TROTS has no linear PTV minimum, and even the
   23-beam clinical plan does not reach 0.95·PD. Per patient: `L_max` = the best possible
   minimum PTV dose / PD with every beam open, and `L = floor(0.97·L_max, 3)`
   (`src/calibrate.py`, spec §3.5).
2. **U = 1.04** comes from the file (PTV max 81.12 Gy / 78 Gy).
3. **Extra max-dose structures** from TROTS (PTV Shell 50 mm ≤ 39 Gy, Patient ≤ 81.12 Gy,
   PTV low Maximum on 2xx) enter as extra `D ≤ limit` rows. They have the same form as the
   OAR limits but are not in the objective.
4. **Two-target patients (2xx)** get a second band `L_2·72.2 ≤ D ≤ U_2·72.2` on PTV Vesicles.
5. **PF_k = 1** for every OAR. This is a modelling choice; TROTS's own weights come from a
   lexicographic solver.
6. **Exact speed-ups.** None of these changes the optimum, and each has a test:
   * the scaling `w' = w/WL`;
   * removal of rows that can never bind;
   * row generation inside every LP;
   * one warm-started subproblem model per run.
7. **Magnanti–Wong optimal face.** It is written as `≥ Φ(b̄) − δ`, with δ = 1e-6·max(1,|Φ|),
   instead of `=`, for numerical robustness. The cut stays valid (Prop. 4.7 needs only dual
   feasibility).
8. **WL = 1.5 × the largest beamlet intensity** of the all-beams plan, rounded up
   (`src/calibrate.py`, spec §5.2).
9. **The clinical floor L = 0.95 in experiments.** The calibrated `0.97·L_max` (e.g. 0.947
   for patient 107) lets the optimiser put cold PTV voxels just below 95 % of PD, which
   fails the ICRU-83 near-minimum D98 ≥ 95 %. The experiments therefore use
   `L = max(L_calibrated, model.L_clinical_min = 0.95)` whenever `L_max ≥ 0.95`. That is the
   thesis's own default value, and it makes D98 ≥ 95 % and V95 = 100 % hold by construction.
   The value used is recorded in `runs.csv` (`L`, `L_source`, `L_calibrated`).
10. **Bound cuts from all beams.** Before the first master solve, the subproblem is solved
    with every beam open, and its classical optimality cut is added (`Benders.bound_cuts`).
    This is valid because the dual feasible region of (3.5.2) does not depend on b̄
    (Prop. 4.2), and it gives `LB ≥ Φ(all beams)` from the start. Without it, LB stays at 0
    for a long time on the real data. The reason is that the γ-coefficients of unselected
    beams (5–30 Gy each against Φ ≈ 55 Gy) let the master avoid every cut by opening 2–3
    other beams. Config: `benders.warm_start_all_beams` and `warm_start_leave_one_out`.
11. **Exactly n beams (Σb = n).** Opening a beam only relaxes its linking rows, so Φ is
    non-increasing in b, and some optimal beam set always has exactly n beams. Replacing
    `Σb ≤ n` with `Σb = n` (the thesis's exact-cardinality case: core point `n/N` in §3.7.1,
    and the valid cardinality cut of §4.7) therefore gives the same optimum
    (`tests/test_exact_cardinality.py`). It also stops the master from proposing hopeless
    2–4-beam sets: on patient 107 with Σb ≤ n, most of V2/V4's IIS time went into those.
    `runs.csv` column `cardinality` = `le` / `eq`. Runs before 2026-11-07 18:40 used `le`.
12. **Safeguard for re-proposed beam sets.** A Farkas cut can be violated by less than the
    solver's feasibility tolerance at its own b̄. If the master proposes an evaluated b̄
    again, the code adds an exact cut instead (`Benders.repeat_cut`): a no-good cut
    (Prop. 4.6) if b̄ is infeasible, or the integer optimality cut
    `η ≥ Φ(b̄)·(1 − dist(b, b̄))` (Laporte & Louveaux 1993, valid since Φ ≥ 0) if it is
    feasible. Before this fix, V5 on patient 107 accepted an infeasible b̄ inside the tree.
    The consistency check stopped that run (status FAILED in `runs.csv`) instead of
    reporting a wrong optimum.

13. **All-beams LP solved once offline (C-1).** The Φ(1) of item 10 is computed once per
    patient (`experiments/precompute_all_beams.py`) and reused by every run; the time is
    reported separately. Full list of every change vs. the thesis: **`CHANGES_LOG.md`**.

## 4. Clinical screening of every plan

A plan meets the model's hard constraints by construction. `src/clinical.py` additionally
checks each final plan, and the TROTS reference plan, **on the full unreduced matrices**
against the criteria in `config/default.yaml → clinical`:

| Structure | Criterion | Source |
|---|---|---|
| PTV | D98 ≥ 95 % PD and D2 ≤ 107 % PD (ICRU Report 83); V95 ≥ 95 % (common planning goal) | ICRU Report 83 |
| Rectum | V50 < 50 %, V60 < 35 %, V65 < 25 %, V70 < 20 %, V75 < 15 % | QUANTEC (Michalski et al. 2010) |
| Bladder | V65 < 50 %, V70 < 35 %, V75 < 25 %, V80 < 15 % | QUANTEC (Viswanathan et al. 2010) |
| Femoral heads | V50 < 10 % | RTOG 0415 |
| every structure | max dose ≤ the TROTS hard limit | TROTS `problem` |

The result columns are `clin_*` (and `ref_clin_*` for the reference plan), and `clin_pass` is
True only if every criterion holds. **This is a screening against published criteria,
not a clinical approval.** Any plan has to be reviewed by a radiation oncologist and a
medical physicist before it could be called clinically acceptable. In particular, the
model has no dose-volume, delivery (MLC) or robustness constraints.

## 5. How to run

The venv is `../.venv`. Run everything from `bao_fmo/`, and use `nohup setsid … &` for long runs.

```bash
# M4: calibrate a patient (hours on ~3000 beamlets), writes experiments/results/calibration.csv
../.venv/bin/python experiments/run_calibration.py --patients 107

# one run: patient, variant(s), n value(s)
../.venv/bin/python experiments/run_experiment.py --patient 107 --variant V4 --n 5 --time-limit 3600

# the full grid of config `experiments`, then all tables/figures and RESULTS_SUMMARY.md
../.venv/bin/python experiments/run_all.py
../.venv/bin/python experiments/run_all.py --report-only        # rebuild the report from runs.csv

# interactive menu (inspect / calibrate / solve one beam set)
../.venv/bin/python experiments/menu.py

# tests: toy counterexample, cut validity, Benders == monolithic == enumeration, …
../.venv/bin/python -m pytest -q
```

## 6. Outputs

| File | Content |
|---|---|
| `experiments/results/calibration.csv` | WL, L_max, L (L_2) per patient |
| `experiments/results/runs.csv` | one row per run: times, iterations, cuts by type, LB/UB/gap, beams, dose and clinical metrics, provenance |
| `experiments/results/history/<run_id>.csv` | per-iteration LB, UB, cut type, support |
| `experiments/results/plans/<run_id>.npy` | final fluence (physical units) |
| `experiments/results/figures/` | Tables 1–2 and Figures 3–8 of spec §7.4 |
| `experiments/results/RESULTS_SUMMARY.md` | auto-generated results report (M10) |
| `logs/` | console logs with one line per Benders iteration |

## 7. Layout

```
src/        trots_loader  instance  compact  calibrate  subproblem  farkas  iis  cuts
            validity  master  dual_lp  benders  monolithic  metrics  clinical  report  plotting
experiments/ run_calibration  run_experiment  run_all  menu  inspect_m1
tests/       counterexample  cut_validity  equivalence  exact_reduction  loader
             scaling_invariance  subproblem_rowgen  warm_start
```
