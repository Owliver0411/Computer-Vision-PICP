# Probability Iterative Closest Point (PICP): 2D reproduction and 3D extension

**Course:** Computer Vision, Vrije Universiteit Brussel  
**Paper:** Liu, J., Du, S., Zhang, C., Zhu, J., Li, K., and Xue, J. (2014). *Probability Iterative Closest Point Algorithm for Position Estimation*, ITSC, pp. 458–463. DOI: [10.1109/ITSC.2014.6957732](https://doi.org/10.1109/ITSC.2014.6957732). Original paper in `PICP.pdf`.

**Team:** [Add the names and order of all three students before submission.]  
**Experimental environment:** Windows (PowerShell), Intel Core i7-1065G7 @ 1.30 GHz (4 physical cores, 8 logical processors), 11.75 GiB reported physical RAM, Python 3.13.7 in `.venv`. Registration is CPU-based; no GPU is required. Wall-clock time for the complete reproduction workflow has not yet been measured.

## What we implemented

- **Standard ICP:** hard nearest-neighbour correspondence; unweighted SVD transformation.
- **Soft-EM-ICP (simplified):** Gaussian soft correspondences; this is *not* a complete reproduction of the Granger–Pennec EM-ICP algorithm.
- **PICP (original study configuration):** nearest-neighbour correspondence and probability-weighted SVD, with variance annealing. Our chosen baseline configuration is `lambda=1.4`, `variance_scale=0.20`; these are **our** choices, not uniquely prescribed by the paper.
- **PICP (slow-annealing exploratory variant):** `lambda=1.1`, `variance_scale=0.05`, compared without replacing the original baseline.

- **PICP (tuned):** `lambda=1.01`, `variance_scale=0.40`, maximum 500 iterations; selected by a systematic search, without altering the native update equations.
- **PICP (adaptive ESS):** an experimental stopping guard that monitors relative ESS, geometric improvement and pose stability. Both slow and tuned parameter configurations were evaluated with the same 40% threshold in the final benchmark.

The original project uses MPEG-7 **2D** Apple, Cup, and Children contour images. The **3D extension** includes two **procedurally generated** 3D point clouds **and the real reconstructed Stanford Bunny geometry** (`bun_zipper.ply`, 35,947 vertices). The expanded study also uses the Stanford Dragon reconstructed mesh (`dragon_vrip.ply`, download required). The 3D extension is **not** a numerical replication of the paper's 2D Table II.

## Python requirements

Python **3.10+** and a CPU. No GPU is necessary.

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open3D is **optional** (only for external interactive viewing); the included project uses Matplotlib for 3D figures and NumPy for PLY parsing. Git is optional and should not go in `requirements.txt`.

## One-command reproduction

Install the requirements and obtain the Dragon mesh as described below. Use an active Python environment. The original runners require Python 3.10+; Python 3.13.7 was used for development of the expanded experiments. The tested environment is recorded in `requirements-tested.txt` (the Windows/Python 3.13.7 `pip freeze` snapshot). Key versions: NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, Pillow 13.0.0, tabulate 0.10.0 and pytest 9.2.0. Keep `requirements.txt` as the general installation file; the snapshot is platform-specific and has not been independently reinstalled in a clean environment.

Final local checks: all 10 pytest tests passed (6.52 s); the numerical audit passed weighted SVD, proper rotation, probability normalization and clean local registration. The Bash entry point and clean-environment reproduction still require verification.

From the project root, on Linux/macOS or Git Bash on Windows:

```bash
bash run.sh
```

This runs the existing 2D/3D reproduction and all of the new report experiments, including the final eight-method comparison. It creates a fresh workspace under `reproduction_runs/all_*` so committed results are not overwritten. New CSVs, configuration files and plots are written under that workspace's `results/`. The command does not download the data or install packages automatically. A complete run is computationally substantial; timing depends on hardware.

For a shorter verification or to reproduce only the primary comparison:

```bash
bash run.sh audit   # unit tests and mathematical audit only
bash run.sh pilot   # small final-comparison smoke test
bash run.sh final   # 1,280 final benchmark registrations (seed 442)
bash run.sh legacy  # original 2D and 3D run_all.py workflow
```

Every non-audit invocation creates a separate fresh workspace. Archived CSVs remain untouched. Each expanded run includes environment/version records in its `results/` folder. Python defaults to the active `python` interpreter; set `PYTHON=python3` if needed. The wrapper has been syntax checked; verify it in the final checkout before submission.

On Windows PowerShell without Bash, the original workflow is still available via `python run_all.py`. The new studies can also be run directly with the individual Python commands below. Several scripts intentionally refuse to overwrite existing output directories; use a clean checkout or a separate copy of the project when reproducing fixed-seed archived results. The parameter search and final comparison support checkpoint resumption with matching configuration.

### 3D experiment alone

```bash
python run_picp_3d.py
```

Defaults: 2 offline synthetic shapes, 350 target points each, 10% and 30% injected outliers, 3 seeds each, max 35 iterations, full overlap; 12 datasets/cases × 4 methods = 48 algorithm results. Seed base: `20261112`, with deterministic offsets for each shape, outlier rate, and trial. Gaussian inlier noise is 0.005 normalised units. Output under `results/3d/` includes trials, mean/std summary, figures, and an experiment config JSON.

Optional partial overlap (source retains the lowest-z 75% of corresponding surface points, plus corruption):

```bash
python run_picp_3d.py --overlap 0.75 --outliers 0.30 --output results/3d_partial
```

Defaults as above except overlap/rate; partial experiment output is included in this ZIP. This is a **controlled synthetic missing-surface condition**, not a real partial sensor scan.

### Real Stanford Bunny (included)

The official Stanford Bunny reconstructed mesh is **bundled** in
`data/3d/bun_zipper.ply`. The original archive was supplied by a group member;
Stanford Computer Graphics Laboratory must be credited. A separate original raw
range scan (`bun000_raw.ply`) and the original Stanford dataset notes are also
bundled for provenance, but the experiments below use the **reconstructed mesh
vertices**, not the raw scan.

```powershell
python run_picp_3d.py --bunny-only --output results/3d_bunny
python run_picp_3d.py --bunny-only --overlap 0.75 --outliers 0.30 --output results/3d_bunny_partial
```

The legacy `python run_all.py` runs **both** Bunny experiments, saving
full-overlap results under `results/3d_bunny/` and 75% source-coverage results under
`results/3d_bunny_partial/`. The separate commands above let you run only one condition.

**Important difference:** The original 3D object geometry is from a real
optical scan, but the two registration inputs are NOT two independently
captured sensor scans. We sample vertices from the **same reconstructed Bunny**,
apply a known 3D rotation, translation, Gaussian noise, and some synthetic
outlier displacements. This provides ground-truth registration error and
reproducible comparison, but should be described as **synthetic transformations
of real scanned geometry**. The partial-overlap experiment removes part of
one source surface, also in software.

No extra PIP package (including Open3D) is required to read the official
Bunny's PLY. A fresh download is **not** required. In case of a missing file,
`python prepare_3d_data.py --download-bunny` can recover it when internet is
available. See `data/3d/README-data.txt` for source credit and usage terms.


## Optional single-case runtime and accuracy demo

`benchmark_single_case.py` compares **one generated registration case** on one
2D object and/or one 3D object, using the **same input point sets** for ICP,
the simplified Soft-EM-ICP baseline, the original PICP configuration, and the
slower-annealing PICP variant. It is separate from the multi-trial experiments
and is **not run by `run_all.py`**.

From the project root (put `benchmark_single_case.py` next to `run_all.py`):

```powershell
python benchmark_single_case.py
python benchmark_single_case.py --mode 2d
python benchmark_single_case.py --mode 3d
python benchmark_single_case.py --mode 2d --shape cup-1.gif
```

The default 2D input is Apple (`apple-1.gif`, 300 points) and the default 3D
input is Stanford Bunny (`bun_zipper.ply`, 350 sampled points), both with
synthetically introduced misalignment and corruption. The script uses seed 42
by default. It saves:

- `results/single_case_benchmark/single_case_results.csv` (per-method runtime,
  iterations, all-point NN-RMSE, direct inlier RMSE, and PICP weighted RMS)
- `results/single_case_benchmark/2d_registration.png`
- `results/single_case_benchmark/3d_registration.png`

**How to interpret:** Execution time measures registration only, excluding
file loading, plotting, and metric computation. For 2D and 3D, timings use the
same process but different datasets; they are not directly comparable as
algorithmic complexity measures. 2D errors are in pixels and 3D errors in
normalised object units. One timed run can be affected by machine load and
Python start-up/warm-up effects, so it is a **demonstration, not a statistically
reliable speed ranking**. For report-quality runtime claims, repeat the same
case many times and report median and variability on the submission machine.

The `tests/` folder is different: its unit tests check correctness and are
worth keeping. Run them with `python -m pytest -q`.

## Dataset and methods (read before reporting results)

### 2D

`data/` includes MPEG-7 binary shape GIFs. `code/main.py` thresholds contours, samples at most 600 boundary points, rotates by 15°, translates by `(12,-8)` pixels, adds Gaussian noise (0.4 px) and region-specific displaced points. The 2D baseline uses five trials per shape, random seed base `42`. The 2D Apple diagnostic examined annealing sensitivity; see `results/diagnostics/`.

### 3D

`data/3d/asymmetric_shell.ply` and `data/3d/curved_tube.ply` were generated with fixed seed `2026` by `code/three_d_data.py`; in addition, **Stanford Bunny reconstructed scanned geometry** is bundled as `data/3d/bun_zipper.ply`. They have nonzero depth variation in all dimensions. Points are centred and scaled so the longest bounding-box dimension is 1 unit. For each trial, the script samples 350 model points with fixed seed, applies the known 3D Euler rotation `(12°, -9°, 15°)` about xyz axes and translation `(0.18,-0.10,0.08)`, adds Gaussian noise (std 0.005 units), and corrupts a fixed fraction of source points with displaced noise (mean `(0.22,-0.22,0.15)` and std 0.18). Labels identify true inliers and their exact source-to-model correspondence. The underlying 3D coordinates remain real 3D rather than lifted planar 2D curves.

`--overlap 0.75` removes the highest-z 25% of points from the source cloud before noise and outlier injection. The target retains the full sampled surface. The experiment reports that overlap is generated, not measured.

### Metrics

- **Common all-point NN-RMSE:** distance of *each* aligned source point to the closest target point, including injected outliers.
- **NN-RMSE inliers:** same metric restricted to clean-correspondence source points.
- **Direct inlier RMSE:** distance to each point's original known counterpart, only possible for these synthetic test cases. The most interpretable registration accuracy measure here.
- **3D rotation error (degrees):** geodesic angle between estimated and known inverse rigid rotation.
- **3D translation error (normalised units):** distance between estimated and known inverse translation.
- **Pose success:** rotation error < 5 degrees **and** translation error < 0.05 normalised units (predeclared evaluation criterion, not from the paper).
- **PICP weighted RMS:** PICP-internal objective, **not** directly comparable to unweighted ICP errors.
- **Effective sample size (ESS):** `1 / sum(p_i^2)` (normalised probabilities); small values indicate concentrated weights.

The original `run_picp_3d.py` runner does not tune hyperparameters to win. It compares fixed original-project and exploratory configurations on identical generated point sets. The exploratory configuration came from earlier 2D Apple experiments: it is **not an independently pre-registered hypothesis**. A separate external scanner dataset or independent held-out geometry would be required for a stronger generalisation claim.

## Expanded 3D study: Bunny and Dragon

### Dataset setup

Bunny is already bundled. Dragon is not required for the legacy workflow but is required for the expanded two-dataset studies. Obtain the reconstructed mesh from the Stanford 3D Scanning Repository:

- Source: <https://graphics.stanford.edu/data/3Dscanrep/>
- Archive: <https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz>
- Extract `dragon_vrip.ply` and put it at `data/3d/dragon_vrip.ply`.

Credit Stanford University Computer Graphics Laboratory and follow the usage terms on the source page. Keep Dragon local until redistribution permission has been checked. No GPU or Open3D is required by these scripts. Each registration uses a synthetic transformation of sampled vertices of the same reconstructed geometry, not two independent sensor scans.

### New scripts and reproduction commands

Run from the root of a fresh project copy, with both datasets present where required. `bash run.sh all` executes these studies in a fresh workspace. The commands below document the actual experimental settings; several runners will reject existing result directories by design.

```bash
python -m pytest -q
python run_extended_study.py --audit-only
python run_extended_study.py --trials 10 --seed 42
python run_final_validation.py --dataset bun_zipper.ply --trials 10 --seed 142
python run_final_validation.py --dataset dragon_vrip.ply --trials 10 --seed 142
python run_adaptive_ess.py --dataset bun_zipper.ply --trials 10 --seed 242
python run_adaptive_ess.py --dataset dragon_vrip.ply --trials 10 --seed 242
python run_rotation_diagnostics.py --trials 10 --seed 242
python run_picp_parameter_search.py --trials 10 --screen-trials 5 --seed 242 --validation-seed 342
python run_final_comparison.py --trials 10 --seed 442
```

| Script | Purpose | Archived outputs |
|---|---|---|
| `analyze_noise_sensitivity.py` | Aggregate the five earlier noise runs (seed 42) | `results/noise_sensitivity/analysis/` |
| `run_extended_study.py` | Eight one-factor sweeps (noise, rotation, translation, outliers, overlap, points, lambda, initial variance scale) and mathematical audit | `results/extended_study/bun_zipper/` |
| `run_final_validation.py` | Three PICP configurations, 35/50/100/200 iteration budgets and six scenarios | `results/final_validation/` |
| `run_adaptive_ess.py` | Slow PICP with 5/10/20/30/40% relative ESS guards and iteration traces | `results/adaptive_ess/` |
| `run_rotation_diagnostics.py` | Axis, angle, corruption isolation, density, hyperparameters, stopping and correspondence diagnostics | `results/rotation_diagnostics/seed_242/both/all/full/` |
| `run_picp_parameter_search.py` | Screen 25 pairs, refine the shortlist, validate selected parameters on a new seed | `results/picp_parameter_search/seed_242_validation_342/full/` |
| `run_final_comparison.py` | Frozen eight-method comparison across both datasets | `results/final_comparison/seed_442/full/` |

The rotation diagnostic script includes `--recover` to regenerate summaries from completed saved trial records. The parameter search and final comparison write checkpoints; repeating the same command can resume matching incomplete runs. Pilot outputs are exploratory smoke tests and should not be used as full report results. All numerical claims should be traced to the relevant CSV and config JSON.

### Final comparison protocol

The primary benchmark comprises 2 datasets, 8 scenarios, 8 methods and 10 trials: **1,280 registrations**, 160 per method. Seed base 442 is independent of tuning seed 242 and validation seed 342. Geometry/corruption are paired across methods, with points resampled for each trial. Each case uses 350 target points. Default perturbations are Euler xyz `(12,-9,15)` degrees, translation `(0.18,-0.10,0.08)`, noise std 0.005, 10% outliers and full coverage. Individual scenarios change one aspect: high noise 0.05, 50% outliers, 50% retained source, Z45, Z60, X60, Y60, plus the baseline. Success requires rotation error strictly below 5 degrees and translation error strictly below 0.05 normalized units.

| Method | Lambda | Initial variance scale | Maximum iterations | Relative ESS threshold |
|---|---:|---:|---:|---:|
| ICP | -- | -- | 35 | -- |
| Soft-EM-ICP (simplified) | -- | -- | 35 | -- |
| PICP original | 1.4 | 0.20 | 35 | -- |
| PICP slow 50 | 1.1 | 0.05 | 50 | -- |
| PICP slow 200 | 1.1 | 0.05 | 200 | -- |
| PICP adaptive ESS | 1.1 | 0.05 | 200 | 0.40 |
| PICP tuned | 1.01 | 0.40 | 500 | -- |
| PICP tuned adaptive ESS | 1.01 | 0.40 | 500 | 0.40 |

The ESS guard uses a warm-up of 20 iterations, three consecutive low-ESS iterations, a five-iteration geometric improvement window, and checks for less than 1% median NN improvement OR pose increments below both 0.1 degrees and 0.001 normalized units. It returns the last ESS-safe checkpoint if triggered. Ground truth is not used for stopping. See the expanded pseudocode in `algorithm.txt` and `run_adaptive_ess.py`. Numerical parity checks compare the unguarded traced implementation with the native PICP update.

### Archived final results (seed 442)

| Method | Success (out of 160) | Success rate | Direct inlier RMSE | Mean runtime (s) |
|---|---:|---:|---:|---:|
| ICP | 73 | 45.625% | 0.12407 | 0.0817 |
| Soft-EM-ICP (simplified) | 87 | 54.375% | 0.07380 | 0.5295 |
| PICP original | 71 | 44.375% | 0.13031 | 0.1127 |
| PICP slow 50 | 113 | 70.625% | 0.09133 | 0.1536 |
| PICP slow 200 | 108 | 67.500% | 0.09147 | 0.4000 |
| PICP adaptive ESS | 114 | 71.250% | 0.09105 | 0.2867 |
| PICP tuned | 135 | 84.375% | 0.05873 | 1.3426 |
| PICP tuned adaptive ESS | 135 | 84.375% | 0.05873 | 1.8195 |

Source: `results/final_comparison/seed_442/full/overall.csv`. Tuned PICP improves success by 40 percentage points over the original configuration in this benchmark, but costs more computation; large Z-axis rotations remain difficult. Adaptive ESS improves slow-200 success by 3.75 percentage points, but the guard does not activate on tuned PICP in this final benchmark. The tuned adaptive variant gives identical registration results with higher measured runtime. Timings for instrumented adaptive variants include tracing/guard overhead; they are machine- and implementation-dependent. The ICP and simplified Soft-EM-ICP references have only 35 maximum iterations, so this is not an equal-budget speed comparison. The reported bootstrap intervals are conditional on the two fixed geometries; see `paired_comparison.csv` for paired outcomes and intervals. These results are not evidence of universal superiority.

### Final report and submission

Keep the original paper, existing baseline scripts, tests and data provenance. The expanded report should be submitted as `report.pdf` (with the editable report retained if desired). Confirm the author names and order, retain the recorded hardware and package versions, and verify the Bash entry point and clean-environment reproduction. Record complete workflow wall-clock time if measured. Avoid committing virtual environments, caches, pilot folders, fresh reproduction workspaces and local-only dataset files. Use `git status` and review any generated files before staging.

## Where to find output

| Output | Content |
|---|---|
| `results/metrics.csv`, `results/metrics_summary.csv` | Original 2D trial values and summary |
| `results/figures/` | Original 2D figures |
| `results/robustness/` | 2D outlier sweep |
| `results/diagnostics/` | 2D Apple hyperparameter and pose diagnostics |
| `results/3d/trials.csv` | One row per 3D method and trial |
| `results/3d/summary.csv` | Mean/std per object, noise, method |
| `results/3d/3d_results_table.md` | Readable 3D table |
| `results/3d/figures/` | Static 3D registration and common-metric convergence figures |
| `results/3d_partial/` | Extra synthetic partial-overlap experiment |
| `results/3d_bunny/` | Real Stanford Bunny geometry, synthetic misalignment/noise/outliers; saved CSVs and figures |
| `results/3d_bunny_partial/` | 75% source coverage on Stanford Bunny geometry; synthetic corruption |
| `results/report_tables/` | 2D report-oriented tables |
| `results/single_case_benchmark/` | Optional one-case runtime and alignment demonstration (created only if run) |
| `PICP_Report.tex`, `PICP_Report.pdf` | Editable and compiled course report |
| `algorithm.txt` | Instructor pseudocode submission |

The legacy 3D results in this archive were produced with **3 repeats** per condition: they demonstrate feasibility but are too few for strong statistical conclusions. The expanded studies use ten trials per condition (five for initial screening), as documented below.

### Expected verification values (archive's saved defaults)

At 30% injected 3D outliers, full overlap, mean direct inlier RMSE (normalised units) approximately:

| Dataset | ICP | PICP original | PICP slow |
|---|---:|---:|---:|
| Asymmetric shell | 0.1575 | 0.0086 | 0.0086 |
| Curved tube | 0.1388 | 0.0089 | 0.0089 |

### Stanford Bunny results (real scanned geometry, synthetic registration task)

The bundled high-resolution Bunny reconstruction has 35,947 vertices, from
which we sample 350 points for each experiment. All metrics are in normalised
object units. Mean direct inlier RMSE at 30% outliers and full overlap,
over three independent fixed seeds:

| ICP | Simplified Soft-EM-ICP | PICP original | PICP slow |
|---:|---:|---:|---:|
| 0.1359 | 0.1278 | **0.0086** | **0.0086** |

At 75% source coverage and 30% outliers, the means were 0.0729, 0.0813,
0.0086 and 0.0087 respectively. All-point NN-RMSE did **not** always favour
PICP, since outliers are included. See `results/3d_bunny/summary.csv` and
`results/3d_bunny_partial/summary.csv` for rotation, translation, runtime,
ESS and full tables. Three trials cannot support broad real-world claims.

The 2D main all-point NN-RMSE means are approximately: Apple ICP `4.747`, PICP `5.857`; Cup ICP `4.801`, PICP `5.704`; Children ICP `4.831`, PICP `5.497` (pixel units). Do not confuse 2D pixel values with 3D normalised units.

**Warnings:** PICP need not win the all-point NN-RMSE; it discounts outliers. The original PICP paper's Table II is for different conditions and RMS definitions; do not directly compare the table's tiny PICP RMS with our inlier RMSE. Soft-EM-ICP is simplified. Two 3D datasets are synthetic; the included Stanford Bunny is genuinely scanned reconstructed geometry, but all source-target pairs are synthetically transformed, not independently captured scans. Runtime in CSV is measured by script on the environment that created the archive; measure it again on your own computer for your report.

## Legacy project files

```text
PICP_Project/
  README.md, requirements.txt, run.sh, run_all.py
  PICP.pdf, PICP_Report.tex, PICP_Report.pdf, algorithm.txt
  code/main.py, code/utils.py, code/three_d_data.py, code/experiment_3d.py
  data/                            # unchanged MPEG-7 shapes
    3d/asymmetric_shell.ply, 3d/curved_tube.ply, 3d/bun_zipper.ply,
    3d/bun000_raw.ply, 3d/README-data.txt, Stanford provenance files
  prepare_3d_data.py, run_picp_3d.py, benchmark_single_case.py
  run_picp_apple_diagnostic.py, run_picp_pose_diagnostic.py,
  run_picp_validation.py, run_picp_robustness.py, generate_picp_tables.py
  tests/                           # original + new 3D tests
  results/                         # full experiment outputs
  figures/                         # report figures (2D and 3D)
  MPEG7_CE-Shape-1_Part_B/          # original extra shape dataset
```

## Project limitations and attribution

This is an *educational reproduction and 3D extension*. It does not exactly reimplement all details of the original paper, its specific Delaunay neighbour search or full EM-ICP baseline. The 3D experiments use constructed poses with known correspondence and synthetic noise, including on Stanford Bunny scanned geometry; they are not independent multi-view sensor scans. Results use data sampled from the *same object surface* within each trial. The expanded study uses two fixed scanned geometries, which broadens the evaluation but does not establish generalisation to arbitrary new objects or independently captured scans. The Stanford Bunny is included with credit to Stanford University Computer Graphics Laboratory; the repository permits research use and free redistribution with acknowledgement but disallows commercial use without permission: <https://graphics.stanford.edu/data/3Dscanrep/>.

See `results/3d/3d_results_table.md` and `results/3d_partial/3d_results_table.md` for the full table. The existing `PICP_Report.tex` and `PICP_Report.pdf` describe the legacy project. Update or clearly distinguish those files from the expanded submission report (`report.pdf`), and confirm team names and order before submission. Hardware and package versions are recorded above; complete workflow wall-clock runtime remains to be measured.
