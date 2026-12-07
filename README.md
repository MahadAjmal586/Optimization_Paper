# Strengthened Benders Decomposition for Integrated Beam Angle and Fluence Map Optimization in IMRT

This is the code that turns the MPhil thesis

> *Strengthening Mixed Integer Linear Formulations for Beam Orientation Optimization in
> Intensity Modulated Radiation Therapy*. Hafsa Sohail, MPhil Mathematics, University of Gujrat
> (2024–2026). Supervisor: Dr Muhammad Abid Dar.

into a computational study on real clinical data. The thesis builds a MILP for choosing beam
angles and beamlet intensities together (BAO–FMO), reformulates it with Benders
decomposition, and proves several cut families valid (Propositions 4.1–4.7). Before this
project it had no implementation and no experiments. This repository holds:

| Folder | What it is |
|---|---|
| [`bao_fmo/`](bao_fmo/README.md) | The thesis method: the monolithic MILP and five Benders variants (classical, IIS/MIS-strengthened, Magnanti–Wong, full hybrid, lazy single-tree), with plan evaluation and reporting. |
| [`lins/`](lins/README.md) | A re-implementation of **Lin, Lim & Bard (2016)**, *Benders decomposition and an IP-based heuristic for selecting IMRT treatment beam angles* (EJOR 251, 715–726). It is the baseline method from the literature, run on the same patient and scored with the same objective. |

Only code, configuration and tests are in this repository. Clinical data, solver licences,
results, logs, the thesis PDF and the reports are kept locally (see [What is not in this
repository](#what-is-not-in-this-repository)).

---

## 1. The problem

There are `N = 23` coplanar candidate gantry angles. Choose **exactly `n`** of them, and a
nonnegative intensity `w_ip` for every beamlet of the chosen beams, so that:

- every tumour (PTV) voxel receives a dose in `[L·PD, U·PD]`;
- every organ-at-risk (OAR) voxel stays under its limit `DL_k`;
- the weighted mean OAR dose `Φ = Σ_k (PF_k / M_k) Σ_{j∈V_k} D_j` is minimised.

The linking constraint `w_ip ≤ WL · b_i` ties the beamlet intensities to the binary beam choice `b_i`.

## 2. What has been done so far

### 2.1 Data (milestone M1)
- **Dataset:** TROTS (The Radiotherapy Optimisation Test Set), **Prostate_VMAT**: 30 patients, 23 beams each.
- **Loader:** reads the MATLAB v7.3 / HDF5 files directly with `h5py`, including sparse dose matrices, object references and uint16 strings (`bao_fmo/src/trots_loader.py`).
- **Beamlet → beam mapping:** TROTS does not document it. We derived it from `patient.Beams.ElementIndex` and checked it four ways, refusing to build the instance if any check fails:
  1. the per-beam counts sum to `data.misc.real`;
  2. the number of gantry angles equals the number of column blocks;
  3. each beam's fluence grid holds exactly its own beamlets;
  4. the per-beam dose matrices (`Sm2 beam k`) are nonzero only inside block k.
- **Patient types:** prescribed dose, OAR limits and weights are read from each patient's `problem` structure. The 30 patients fall into three types: single target with 40 Gy hip limits, single target with 45 Gy hip limits, and two targets (prostate + seminal vesicles, with a second dose band).

### 2.2 Instance building and calibration (M2, M4)
- **Instances:** the `Instance` objects are cached as `.npz`. The objective vector `c` is computed from the **full** OAR matrices, and only the constraint rows are downsampled. Every final plan is re-evaluated on the full matrices.
- **Calibration** (`bao_fmo/src/calibrate.py`) finds data-driven parameters per patient:
  - the beamlet bound `WL`;
  - the largest feasible lower dose factor `L_max`;
  - the `L` used in the runs, which is never below the clinical minimum 0.95.

  The all-beams plan is checked to be feasible. Patients 101, 102, 107, 203, 301 and 304 were calibrated.

### 2.3 The algorithms (M3, M5–M8)
| ID | Method | Feasibility cuts | Optimality cuts |
|---|---|---|---|
| V0 | Monolithic MILP (thesis 3.3.1) | — | — |
| V1 | Classical Benders | Farkas | dual |
| V2 | Benders + MIS | IIS-strengthened (fallback: classical, then no-good) | dual |
| V3 | Benders + Magnanti–Wong | Farkas | Magnanti–Wong (Pareto) |
| **V4** | **Full hybrid: the thesis method** | IIS-strengthened | Magnanti–Wong |
| V5 | V4 in one branch-and-bound tree (lazy constraints) | IIS-strengthened | Magnanti–Wong |
| V6 | V4 with the Papadakos core-point cut | IIS-strengthened | Papadakos |

**Correctness safeguards**
- **Cut verification:** every cut is checked numerically before it enters the master, on the **full** system. Optimality cuts are checked for dual feasibility. Farkas cuts are checked against conditions F1–F3. No cut may remove a beam set already proven feasible. A cut that fails the check is replaced by a weaker valid one.
- **Cardinality cuts:** cuts of the form `Σ_{i∈S} b_i ≤ |S| − 1` are refused unless the cardinality is exact. The thesis's own counterexample (§4.8) shows they are invalid in general, because adding beams can restore feasibility.
- **Exact cardinality:** the runs use `Σ b = n`, chosen after first runs with `Σ b ≤ n`.
- **Bound cuts and warm start:** a valid cut from the all-beams solution lifts the lower bound from 0 to Φ(all beams). Equally spaced beam sets give the run a starting incumbent.
- **Lazy-tree fix:** a safeguard stops the lazy-callback version (V5) from accepting an infeasible beam set whose Farkas cut is violated by less than the tolerance.

**Clinical screen** (`bao_fmo/src/clinical.py`): every plan is checked against ICRU 83 target coverage, QUANTEC rectum and bladder limits, and RTOG 0415 limits. Passing this screen is **not** clinical approval.

**Tests** (`bao_fmo/tests`, 39 tests) cover:
- the §4.8 counterexample, including the sign convention of the Farkas certificates;
- validity of every cut type;
- Benders = monolithic MILP = brute-force enumeration on synthetic instances;
- exact-cardinality reduction, warm start, bound cuts and repeated-cut handling;
- scaling invariance and row generation in the subproblem;
- the TROTS loader.

### 2.4 Experiments on patient 107 (M9)
Patient 107 (Prostate_VMAT, 1651 beamlets) was run for `n ∈ {3, 4, 5, 7, 9}` with every
variant V0–V6, 1 h per run. This was done twice:

- **Laptop:** 12 threads.
- **University compute server:** 8 threads, no memory cap. Lin's methods were run on the same machine with the same limits, which makes this the fair comparison.

**Best objective Φ found** (lower is better; the server results are the same-machine comparison):

| n | Thesis, laptop | Thesis, server | Lin et al., server (scored with Φ) |
|---|---|---|---|
| 3 | 65.58 | no plan | no plan |
| 4 | 59.72 | 59.72 | no plan |
| 5 | 52.16 | 52.15 | 67.57 |
| 7 | 47.86 | 47.86 | 52.98 |
| 9 | 45.84 | 46.25 | 48.24 |

**Findings so far**
- The thesis method finds better plans than Lin et al. at every `n` where either method finds one. Every plan that was found passes the clinical screen.
- The monolithic MILP (V0) and Lin's direct MIP (L0) found **no** feasible plan within 1 h at any `n`.
- **No run proved optimality.** The Benders lower bound stays at the all-beams bound (42.49) in every run, so the reported gaps (≈ 18–40 %) are mostly the bound's weakness.
- Every IIS computation hit its 60 s limit. The strengthened feasibility cuts were therefore valid but not minimal: on average they involve 18–20 of the 23 beams.
- V4 (the full hybrid) beats classical Benders only at `n = 5` on the server.
- **Fairness caveats:**
  - Lin et al. optimise a different objective. Scored on their own objective, Lin's plans win at `n = 7, 9`.
  - The thesis variants start from equally spaced beams, and Lin's methods do not. That starting incumbent alone already beats Lin's best Φ at `n = 5, 7, 9`.
  - The lazy-tree variant V5 (and V6 once) overran the 1 h limit, so those runs are not fair 1 h results.

### 2.5 Lin, Lim & Bard (2016) baseline (`lins/`)
- **Methods:** L0 direct MIP, L1 traditional two-phase Benders, L2 lazy ("modern") Benders, L3 LP rounding, and L4 LP rounding + local branching. The paper's parameters are used as printed.
- **Matching the thesis instance:** with `experiment.match_thesis: true`, Lin runs on the same instance as the thesis: the same `L`, `U`, OAR limits, `WL` and exact cardinality. Lin's objective and algorithms are unchanged.
- **Scoring:** every Lin plan is also evaluated with the thesis objective Φ at the beams Lin selected, so the two can be compared directly.
- **`lins/thesis_src/`** is a verbatim copy of `bao_fmo/src/`. It is used only to load the same patient and score plans the same way, so `lins/` runs on its own.

## 3. Still open
- Optimality is not proven on real data. The master lower bound needs strengthening, for example with stronger cuts or a longer time limit.
- IIS computation is too slow on real instances, so the 60 s limit is always reached.
- The V5 lazy-tree variant overruns its time limit.
- Only patient 107 has been run in full. Other patients, and the Head-and-Neck dataset, are not run yet.
- The `inf_norm` objective variant mentioned in the thesis abstract is not implemented.
- The thesis text still needs the corrections found during this work: the abstract's claims, the invalid MIS cardinality cut in Chapters 1–2, citation and reference fixes, and others.

## 4. How to run

Requirements: Python 3.10+, a Gurobi licence (the free academic licence works), and the
packages in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# put the TROTS Prostate_VMAT .mat files in bao_fmo/data/raw/ (config: data.raw_dir)

cd bao_fmo
python -m pytest -q                                        # 39 tests, toy data only
python experiments/inspect_m1.py --patient 107             # M1: inspect one patient
python -m experiments.run_calibration --patients 107       # M4: calibrate (hours)
python experiments/run_experiment.py --help                # one run
python experiments/run_all.py --patients 107 --n 3 4 5 7 9 # full grid + report
python experiments/menu.py                                 # interactive menu

cd ../lins
python -m pytest -q                                        # 3 toy tests
python experiments/run_lin.py                              # Lin grid on patient 107
python experiments/run_lin.py --compare                    # thesis vs Lin comparison
```

All parameters live in `bao_fmo/config/default.yaml` and `lins/config/*.yaml`. See the
README in each folder for the thesis → code map, the data adaptations, and the output files.

## 5. What is not in this repository
- **TROTS data:** download it from <https://sebastiaanbreedveld.nl/trots/> (Zenodo DOIs 10.5281/zenodo.2708302 and 10.5281/zenodo.3461021).
- **Solver licence files** (`*.lic`).
- **Results, figures, logs, cached instances**, the thesis and paper PDFs, and the written reports.

## References
- Breedveld, S. & Heijmen, B. (2017). Data for TROTS – The Radiotherapy Optimisation Test Set. *Data in Brief* 12, 143–149.
- Lin, D., Lim, G. J. & Bard, J. F. (2016). Benders decomposition and an IP-based heuristic for selecting IMRT treatment beam angles. *European Journal of Operational Research* 251, 715–726.
- Magnanti, T. L. & Wong, R. T. (1981). Accelerating Benders decomposition. *Operations Research* 29, 464–484.
- Papadakos, N. (2008). Practical enhancements to the Magnanti–Wong method. *Operations Research Letters* 36, 444–449.
