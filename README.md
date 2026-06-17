# LP-ANN: A Solver-Integrated Alternating Neural Network Framework for Solving Advanced Inverse Optimization Problems

This repository contains the reference implementation and experimental
harness for the LP-ANN framework. Given a single target solution `x_hat`,
LP-ANN recovers the parameters of a linear, integer, or mixed-integer
program so that `x_hat` is certified optimal for the reconstructed forward
problem. The framework couples up to three small neural networks with a
forward solver in an alternating, multi-phase training loop.

The code is released for transparency and reproducibility: anyone can rerun
the studies and check the numbers reported in the paper.

## What the framework recovers

LP-ANN is evaluated in three variants of increasing difficulty:

| Variant | Class                  | Recovers                                   | Constraint matrix `A` |
| ------- | ---------------------- | ------------------------------------------ | --------------------- |
| V1      | `InverseMIPJAXNoBound` | objective `c`, right-hand sides `b`        | fully known           |
| V2      | `InverseMIPJAX`        | `c`, `b` with per-constraint RHS boxes     | fully known           |
| V3      | `InverseMIPMissingA`   | `c`, `b`, and missing entries of `A`       | 10-20% entries missing|

Each variant maps the target `x_hat` through one network per unknown
(`ObjectiveNet` for `c`, `ConstraintNet` for `b`, `ConstraintMatrixNet` for
the missing `A` entries), evaluates the forward problem with a HiGHS solver,
measures the optimality gap, and updates the networks by alternating descent.
The target stays feasible by construction at every step.

## Repository layout

```
.
├── lpann/                     # the Python package
│   ├── config.py              # constants, plotting style, RunConfig + study presets
│   ├── solve.py               # forward solver (dense + sparse HiGHS) and gap helpers
│   ├── networks.py            # ObjectiveNet, ConstraintNet, ConstraintMatrixNet (Flax)
│   ├── losses.py              # objective / RHS / missing-A loss functions
│   ├── solvers.py             # the three inverse-optimization solver classes
│   ├── benchmarks.py          # get_small_problems() and get_large_problems()
│   ├── runner.py              # run_one() and run_all() experiment drivers
│   ├── formulations.py        # human-readable formulation export (TXT + CSV)
│   ├── plots.py               # 2D regions, convergence, and per-class figures
│   ├── io_results.py          # CSV writers and the console summary printer
│   └── study.py               # run_study(cfg): the end-to-end orchestrator
├── scripts/
│   ├── run_small_exact.py     # small suite, exact MIP solver
│   ├── run_small_lp_relax.py  # small suite, LP-relaxed solver
│   └── run_large.py           # large suite, sparse LP-relaxed solver
├── results/                   # committed result artifacts (see below)
│   ├── small_exact/{csv,Predicted Formulations,plots}
│   ├── small_lp_relax/{csv,Predicted Formulations,plots}
│   └── large/{csv,Predicted Formulations,plots}
├── requirements.txt
├── setup.py
├── LICENSE                    # MIT
└── README.md
```

## Installation

The framework needs Python 3.9 or newer.

```bash
git clone <your-repository-url>
cd <repository>
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
pip install -e .                                      # installs the lpann package
```

The forward solver is [HiGHS](https://highs.dev/) via `highspy`. The neural
networks use JAX, Flax, and Optax. On a CPU-only machine the default
`jax`/`jaxlib` wheels are sufficient; no GPU is required to reproduce the
results.

## Reproducing the studies

Each study writes its own `csv/`, `txt/`, and `plots/` folders under
`outputs/<study-name>/`.

```bash
# Small suite (30 instances x 3 variants), exact MIP forward solver
python scripts/run_small_exact.py

# Small suite, LP-relaxed forward solver (faster)
python scripts/run_small_lp_relax.py

# Large suite (9 instances of 100/500/1000 variables), sparse LP-relaxed solver
python scripts/run_large.py
```

Equivalently, from Python:

```python
from lpann import run_study, SMALL_EXACT, SMALL_LP_RELAX, LARGE

run_study(SMALL_EXACT)        # or SMALL_LP_RELAX, or LARGE
```

Set `run_study(cfg, make_plots=False)` to skip figure generation and run a
pure numeric pass (matplotlib and scipy are then not required).

### How the three studies differ

Everything that distinguishes one study from another lives in a single
`RunConfig` object (`lpann/config.py`). The solver classes, losses, and
runner are shared without modification; the runner selects the dense or
sparse forward backend and the exact-or-relaxed mode through
`configure_solver()`.

| Study            | Solver backend     | LP relaxation | Instances         |
| ---------------- | ------------------ | ------------- | ----------------- |
| `SMALL_EXACT`    | dense HiGHS        | no            | 30 small          |
| `SMALL_LP_RELAX` | dense HiGHS        | yes           | 30 small          |
| `LARGE`          | sparse `passModel` | yes           | 9 large           |

## Hyperparameters

The method exposes user-set hyperparameters rather than fixed magic numbers.
The most important are the slack factor and the missing-A penalty weight:

* **Slack factor** (`gamma > 1`): sets the initial non-informative bounds
  `b0 = gamma * A @ x_hat`. Any value strictly greater than one keeps
  `x_hat` feasible; larger values give a looser starting region. The
  experiments use `gamma = 1.4`.
* **Missing-A penalty weight** (`lambda > 0`): in the Variant-3 loss, weights
  the feasibility term that keeps `x_hat` feasible against the term that
  excludes competitors. The experiments use `lambda = 50`.

Phase and alternation budgets (`p1`, `p2`, `p3`, `sc`, `sb`, `pat`,
`p3_cmnet`, `sA`) and the per-problem wall-clock budget (`budget_s`) are also
configurable in `RunConfig`. The defaults reproduce the paper.

## Result files

The `results/` folders are where the committed result artifacts live, one set
per study. After running a study, copy the generated contents from
`outputs/<study-name>/` into the matching `results/<study-name>/` folder: the
`csv/` and `plots/` folders keep their names, and the generated `txt/` folder
is placed under `results/<study-name>/Predicted Formulations/`. Each study
produces:

**CSV (`csv/`)**

* `results_all.csv` — one row per (instance, variant) run
* `summary_by_method.csv` — per-variant aggregate statistics
* `summary_by_type.csv` — class-by-variant statistics
* `class_variant_pivot.csv` — class-by-variant pivot used for paper tables
* `v3_recovery_by_class.csv` — Variant-3 constraint-matrix recovery (MAE and
  masked fraction per class)

**Predicted Formulations (`Predicted Formulations/`)** — initial and learned
mathematical formulations, one block per instance, for each variant
(`*_v1_nobound`, `*_v2_boundknownA`, `*_v3_missingA`), in both human-readable
`.txt` and flat `.csv` form.

**Plots (`plots/`)** — 2D feasible-region figures, training-convergence
curves, and per-class analysis figures (optimality rate, gap distribution,
solve time, and Variant-3 recovery).

## Metric

The optimality gap is reported as a percentage:

```
gap% = 100 * |c^T x_hat - c^T x*| / max(|c^T x_hat|, 1)
```

A gap of 0% means `x_hat` is certified optimal for the reconstructed problem.
The certification tolerance is `OBJ_TOL = 1e-3`. Because the inverse problem
is one-to-many, a recovered constraint matrix may differ from the original
yet still certify `x_hat`; in Variant 3 a nonzero matrix recovery error with a
zero gap is therefore expected, not a failure.

## Citing

If you use this code, please cite the accompanying paper:

> Mahamudul Hassan. *A Solver-Integrated Alternating Neural Network Framework
> for Solving Advanced Inverse Optimization Problems.*

## License

Released under the MIT License. See [LICENSE](LICENSE).
