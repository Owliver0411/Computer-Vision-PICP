# Probability Iterative Closest Point (PICP): 2D Reproduction and 3D Extension

**Course:** Computer Vision, Vrije Universiteit Brussel  
**Paper:** Liu, J., Du, S., Zhang, C., Zhu, J., Li, K., and Xue, J. (2014). *Probability Iterative Closest Point Algorithm for Position Estimation*, IEEE ITSC, pp. 458–463. DOI: [10.1109/ITSC.2014.6957732](https://doi.org/10.1109/ITSC.2014.6957732). The original paper is included as `PICP.pdf`.

**Team:** Stefanni Corrales Barreto, Alessandro De Sessa, and Leon Jose Mathew.  
**Report:** `PICP_Report.pdf`  
**Development environment:** Windows (PowerShell), Intel Core i7-1065G7 @ 1.30 GHz (4 cores, 8 logical processors), 11.75 GiB RAM, Python 3.13.7 in `.venv`. Cross-machine reproducibility was verified on a second Windows laptop (AMD Ryzen 7 5800H, Python 3.11.3). All registration code runs on CPU; no GPU is required.

## Implemented Methods

- **Standard ICP:** Hard nearest-neighbour correspondence with unweighted SVD rigid transformation.
- **Soft-EM-ICP (simplified):** Gaussian soft correspondences across all target points with unweighted SVD. This serves as a reference baseline rather than a complete reimplementation of the multi-scale Granger–Pennec EM-ICP algorithm.
- **PICP (original):** Nearest-neighbour correspondence and probability-weighted SVD with deterministic variance annealing (`lambda=1.4`, `variance_scale=0.20`). These baseline values were chosen for our reproduction rather than uniquely prescribed by the paper.
- **PICP (slow annealing):** Exploratory slower-cooling variant (`lambda=1.1`, `variance_scale=0.05`), evaluated alongside the original configuration.
- **PICP (tuned):** Selected via a two-stage joint parameter search (`lambda=1.01`, `variance_scale=0.40`, up to 500 iterations) without modifying the core PICP update equations.
- **PICP (adaptive ESS):** Experimental early-stopping and checkpoint-rollback guard that monitors relative Effective Sample Size (ESS), geometric progress, and pose stability. Both slow and tuned PICP were evaluated with a 40% relative ESS threshold in the final benchmark.

The 2D reproduction uses MPEG-7 Apple, Cup, and Children contour silhouettes. The 3D extension evaluates two procedurally generated point clouds alongside vertices sampled from two reconstructed meshes of real optical scans: the Stanford Bunny (`bun_zipper.ply`, 35,947 vertices, bundled) and the Stanford Dragon (`dragon_vrip.ply`, downloaded separately).

## Requirements

Python **3.10+** on CPU (no GPU required).

**Windows PowerShell:**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists the general project dependencies, while `requirements-tested.txt` records the exact Windows/Python 3.13.7 environment snapshot (NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, Pillow 13.0.0, tabulate 0.10.0, pytest 9.2.0). Open3D is optional and only needed for external interactive viewing; all scripts use NumPy for PLY parsing and Matplotlib for figures.

## Reproduction

All 10 unit tests pass (`python -m pytest -q`), and the numerical audit verifies weighted SVD recovery, proper rotation constraints, probability normalisation, clean local alignment, and parity between native and instrumented PICP.

> **Note:** Before running `bash run.sh`, download `dragon_vrip.ply` and place it at `data/3d/dragon_vrip.ply` (see [Dataset setup](#dataset-setup) below).

From the project root (Linux, macOS, or Git Bash on Windows):

```bash
bash run.sh
```

This runs the 2D/3D legacy workflow and all expanded 3D studies, including the final eight-method benchmark. Each non-audit run writes outputs to a fresh directory under `reproduction_runs/` so archived results under `results/` are not overwritten. The script does not download datasets or install packages automatically.

Shorter entry points are also available:

```bash
bash run.sh audit   # unit tests and mathematical audit only
bash run.sh pilot   # small final-comparison smoke test (32 runs)
bash run.sh final   # final eight-method benchmark (1,280 runs, seed 442)
bash run.sh legacy  # original 2D and 3D run_all.py workflow
```

`run.sh` uses the active `python` interpreter by default; set `PYTHON=python3` if needed. On Windows PowerShell without Bash, the legacy workflow can be run via `python run_all.py`, and each expanded study can be invoked directly with the Python commands below. To avoid overwriting archived fixed-seed results, several scripts refuse to write into existing output directories; the parameter search and final comparison scripts support checkpoint resumption when rerun with matching settings.

## Datasets and Evaluation Metrics

### 2D Reproduction Data

`data/` contains binary MPEG-7 silhouette GIFs (`apple-1.gif`, `cup-1.gif`, `children-1.gif`). `code/main.py` extracts boundary pixels, centres them without rescaling, and subsamples to at most 600 points. Source clouds are generated by rotating by 15°, translating by `(12, -8)` pixels, adding Gaussian noise (std 0.4 px), and displacing a left-side patch as structured outliers. The 2D baseline runs five trials per shape with base seed `42`.

### 3D Extension Data

`data/3d/` bundles two procedural 3D shapes generated with seed `2026` (`asymmetric_shell.ply`, `curved_tube.ply`) and the reconstructed Stanford Bunny mesh (`bun_zipper.ply`, plus `bun000_raw.ply` and original Stanford notes for provenance).

Each 3D cloud is centred and uniformly scaled so its longest bounding-box dimension equals 1 unit. For each trial, 350 target vertices are sampled by default, and the source cloud is formed by applying a known rigid transform—default Euler `xyz` angles `(12°, -9°, 15°)` and translation `(0.18, -0.10, 0.08)`—followed by Gaussian noise (std 0.005) and displaced outliers (mean `(0.22, -0.22, 0.15)`, std `0.18`). Partial-overlap cases (e.g., `--overlap 0.75`) drop the highest-z source points before noise and outlier injection. All 3D registration inputs are synthetic transformations of vertices sampled from the same reconstructed surface rather than independently captured sensor scans.

### Metrics

- **All-point NN-RMSE:** Nearest-neighbour RMSE across all source points, including outliers.
- **Inlier NN-RMSE:** Nearest-neighbour RMSE restricted to true inlier points.
- **Direct inlier RMSE:** Distance from each aligned inlier to its known ground-truth target vertex. This is our primary geometric accuracy metric.
- **3D rotation error (degrees):** Geodesic angle between the estimated and ground-truth inverse rotation.
- **3D translation error (normalised units):** Euclidean distance between the estimated and ground-truth inverse translation.
- **Pose success:** Rotation error < 5° **and** translation error < 0.05 normalised units.
- **PICP weighted RMS:** Internal probability-weighted objective of PICP, reported separately because it is not directly comparable to unweighted ICP errors.
- **Effective Sample Size (ESS):** `1 / sum(p_i^2)`, measuring how many points effectively contribute to the weighted alignment (relative ESS divides by the number of source points).

## Expanded 3D Study: Bunny and Dragon

### Dataset setup

The Stanford Bunny (`data/3d/bun_zipper.ply`) is bundled in the repository (and can be recovered via `python prepare_3d_data.py --download-bunny` if missing). The Stanford Dragon is required for the expanded two-dataset experiments and must be downloaded from the Stanford 3D Scanning Repository:

- Source: [https://graphics.stanford.edu/data/3Dscanrep/](https://graphics.stanford.edu/data/3Dscanrep/)
- Archive: [https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz](https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz)
- Extract `dragon_vrip.ply` and place it at `data/3d/dragon_vrip.ply`.

Following Stanford's usage terms, `dragon_vrip.ply` is not redistributed in this repository. Both meshes are credited to the Stanford University Computer Graphics Laboratory (see `data/3d/README-data.txt`).

### Expanded Experiment Commands

Individual scripts can be run from the root of a fresh checkout once both meshes are in place:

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
| `analyze_noise_sensitivity.py` | Aggregate earlier noise sensitivity runs (seed 42) | `results/noise_sensitivity/analysis/` |
| `run_extended_study.py` | Eight one-factor sweeps (noise, rotation, translation, outliers, overlap, density, lambda, initial variance scale) and mathematical audit | `results/extended_study/bun_zipper/` |
| `run_final_validation.py` | Three PICP variants across 35/50/100/200 iteration budgets and six scenarios | `results/final_validation/` |
| `run_adaptive_ess.py` | Slow PICP with 5–40% relative ESS guards and iteration traces | `results/adaptive_ess/` |
| `run_rotation_diagnostics.py` | Controlled diagnostics for large-rotation failure (axis, angle, corruption isolation, density, lambda, initial variance scale, stopping, oracle SVD) | `results/rotation_diagnostics/seed_242/both/all/full/` |
| `run_picp_parameter_search.py` | Screen 25 (lambda, alpha) pairs, refine top candidates across budgets, and validate on seed 342 | `results/picp_parameter_search/seed_242_validation_342/full/` |
| `run_final_comparison.py` | Matched eight-method comparison across both meshes (seed 442) | `results/final_comparison/seed_442/full/` |

`run_rotation_diagnostics.py` supports `--recover` to rebuild summaries from saved trial CSVs. Pilot directories contain small exploratory smoke tests; all reported metrics come from the full-run CSVs and configuration files.

### Final Comparison Protocol (Seed 442)

The primary benchmark evaluates 2 meshes × 8 scenarios × 8 methods × 10 trials (**1,280 registrations**, 160 per method) using held-out seed `442`, independent of tuning seed `242` and validation seed `342`. Within each trial, all methods receive the exact same resampled geometry and corruption. Scenarios cover the baseline pose, high Gaussian noise (std 0.05), 50% outliers, 50% retained source, and single-axis rotations Z45, Z60, X60, and Y60.

| Method | Lambda | Initial variance scale (alpha) | Max iterations | Relative ESS threshold |
|---|---:|---:|---:|---:|
| ICP | -- | -- | 35 | -- |
| Soft-EM-ICP (simplified) | -- | -- | 35 | -- |
| PICP original | 1.4 | 0.20 | 35 | -- |
| PICP slow 50 | 1.1 | 0.05 | 50 | -- |
| PICP slow 200 | 1.1 | 0.05 | 200 | -- |
| PICP adaptive ESS | 1.1 | 0.05 | 200 | 0.40 |
| PICP tuned | 1.01 | 0.40 | 500 | -- |
| PICP tuned adaptive ESS | 1.01 | 0.40 | 500 | 0.40 |

The adaptive ESS guard uses a 20-iteration warm-up, triggers after three consecutive low-ESS iterations combined with stalled geometric improvement (< 1% median NN improvement over 5 iterations) or negligible pose updates (< 0.1° and < 0.001 units), and rolls back to the last ESS-safe checkpoint without using ground truth. Pseudocode is provided in `algorithm.txt` and `algorithm_extension.txt`.

### Archived Final Results (Seed 442)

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

Source: `results/final_comparison/seed_442/full/overall.csv` (paired differences and 95% trial-block bootstrap intervals are in `paired_comparison.csv`). Tuned PICP improves pose success by 40.0 percentage points over original PICP at higher computational cost, while Dragon Z60 remains unresolved. Adaptive ESS improves slow-200 success by 3.75 percentage points and reduces runtime, whereas on tuned PICP the guard never activates and only adds tracking overhead. ICP and simplified Soft-EM-ICP use a 35-iteration cap, so timings are not an equal-budget runtime comparison and depend on hardware and instrumentation overhead.

## Legacy 3D Scripts and Single-Case Demo

The earlier 3-trial 3D feasibility runners remain available independently of the expanded study:

```bash
python run_picp_3d.py
python run_picp_3d.py --overlap 0.75 --outliers 0.30 --output results/3d_partial
python run_picp_3d.py --bunny-only --output results/3d_bunny
python run_picp_3d.py --bunny-only --overlap 0.75 --outliers 0.30 --output results/3d_bunny_partial
```

An optional single-case demonstration script compares ICP, simplified Soft-EM-ICP, original PICP, and slow PICP on one 2D shape (`apple-1.gif`, 300 points) and/or one 3D cloud (`bun_zipper.ply`, 350 points) using seed `42` (not called by `run_all.py`):

```bash
python benchmark_single_case.py
python benchmark_single_case.py --mode 2d --shape cup-1.gif
python benchmark_single_case.py --mode 3d
```

Outputs are written to `results/single_case_benchmark/` (`single_case_results.csv`, `2d_registration.png`, `3d_registration.png`). Because a single timed run is sensitive to system load and warm-up effects, this script is intended as a quick demonstration rather than a statistical speed benchmark.

## Expected Baseline Reference Values

- **2D baseline (seed 42, 5 trials, pixels):** Mean all-point NN-RMSE is `4.747` (ICP) vs. `5.857` (PICP) on Apple, `4.801` vs. `5.704` on Cup, and `4.831` vs. `5.497` on Children; PICP direct inlier RMSE drops to `4.956`, `0.576`, and `0.565` px respectively.
- **Legacy 3D synthetic shapes (30% outliers, full overlap, 3 trials, normalised units):** Mean direct inlier RMSE is `0.1575` (ICP) vs. `0.0086` (PICP original/slow) on the asymmetric shell, and `0.1388` vs. `0.0089` on the curved tube.
- **Legacy Stanford Bunny (30% outliers, 3 trials, normalised units):** Mean direct inlier RMSE is `0.1359` (ICP), `0.1278` (simplified Soft-EM-ICP), and `0.0086` (PICP original/slow) at full overlap; at 75% source coverage, means are `0.0729`, `0.0813`, `0.0086`, and `0.0087` respectively.

Note that PICP discounts outliers and therefore does not necessarily minimise all-point NN-RMSE. Furthermore, Table II of Liu et al. (2014) reports probability-weighted RMS under different experimental conditions and is not directly comparable to our unweighted direct inlier RMSE. Archived runtimes were measured on our development machine and will vary across hardware.

## Output Locations and Project Structure

| Output | Content |
|---|---|
| `PICP_Report.pdf` | Final course project report |
| `PICP.pdf` | Original reference paper (Liu et al., 2014) |
| `algorithm.txt`, `algorithm_extension.txt` | Algorithm pseudocode (baseline and 3D/ESS extension) |
| `results/metrics.csv`, `results/metrics_summary.csv`, `results/figures/` | 2D baseline trials, summaries, and plots |
| `results/robustness/`, `results/diagnostics/`, `results/report_tables/` | 2D outlier sweep, Apple annealing diagnostics, and summary tables |
| `results/3d/`, `results/3d_partial/`, `results/3d_bunny/`, `results/3d_bunny_partial/` | Legacy 3-trial 3D experiments (tables, CSVs, and figures) |
| `results/extended_study/`, `results/final_validation/`, `results/adaptive_ess/` | Expanded 3D sensitivity, iteration budget, and ESS guard outputs |
| `results/rotation_diagnostics/`, `results/picp_parameter_search/`, `results/final_comparison/` | Large-rotation diagnostics, parameter search, and seed-442 final benchmark |

```text
.
├── README.md, requirements.txt, requirements-tested.txt, run.sh, run_all.py
├── PICP.pdf, PICP_Report.pdf, algorithm.txt, algorithm_extension.txt
├── code/                     # core 2D/3D algorithms, data generators, metrics
├── data/                     # MPEG-7 2D contours and 3D PLY meshes (Bunny + procedural shapes)
├── tests/                    # unit tests (run via `python -m pytest -q`)
├── results/                  # archived experiment CSVs, configs, and plots
├── figures/                  # report figures
└── run_*.py                  # legacy and expanded experiment runners
```

## Limitations and Attribution

This project is an educational reproduction and 3D extension of Liu et al. (2014). It uses a KD-tree rather than Delaunay triangulation for nearest-neighbour search and compares against a simplified Soft-EM-ICP baseline rather than a full multi-scale EM-ICP implementation. All 3D experiments use synthetic rigid transformations, noise, and outliers applied to vertices sampled from two fixed reconstructed surfaces rather than independent multi-view sensor scans; conclusions and bootstrap intervals are therefore conditional on the tested geometries and protocols.

The Stanford Bunny mesh is included with credit to the Stanford University Computer Graphics Laboratory, which permits research use and free redistribution with acknowledgement (non-commercial use only): [https://graphics.stanford.edu/data/3Dscanrep/](https://graphics.stanford.edu/data/3Dscanrep/).
