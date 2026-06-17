"""Global configuration, constants, and the RunConfig dataclass.

All three studies (small-exact, small-LP-relax, large-scale) share the same
code paths and differ only through a RunConfig instance defined here.
"""
from __future__ import annotations
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
np.random.seed(42)
KEY = jax.random.PRNGKey(42)

# --- Objective coefficient range used to initialise / bound c ---
C_MIN, C_MAX = 1.0, 200.0

# --- Tolerances ---
OBJ_TOL  = 0.001    # gap below this (relative) certifies x_hat as optimal
FEAS_TOL = 0.01     # feasibility slack tolerance

# --- Default per-problem wall-clock budget (seconds) for inverse solving ---
SOLVER_TL        = 1000.0
PROBLEM_BUDGET_S = SOLVER_TL

# --- Canonical definition of the three model variants (one source of truth) ---
VARIANTS = ["LP-ANN (no bound, known A)",
            "LP-ANN (bound b, known A)",
            "LP-ANN+CMNet (bound b, missing A)"]
VARIANT_SHORT = {
    "LP-ANN (no bound, known A)"        : "V1: no-bound, known A",
    "LP-ANN (bound b, known A)"         : "V2: bound b, known A",
    "LP-ANN+CMNet (bound b, missing A)" : "V3: bound b, missing A",
}
VARIANT_SUFFIX = {
    "LP-ANN (no bound, known A)"        : "_v1_nobound",
    "LP-ANN (bound b, known A)"         : "_v2_boundknownA",
    "LP-ANN+CMNet (bound b, missing A)" : "_v3_missingA",
}
PTYPES = ["LP", "IP", "MIP"]

# --- Colour palette and per-variant styling for figures ---
PAL = {
    "v1": "#1F77B4", "v2": "#D62728", "v3": "#2CA02C",
    "init": "#AED6F1", "learn": "#A9DFBF", "lp_relax": "#FAD7A0",
    "xhat": "#E74C3C", "xopt": "#8E44AD", "obj": "#7F8C8D",
    "con_init": "#2E86C1", "con_lrn": "#1E8449",
}
VARIANT_COLOR = {
    "LP-ANN (no bound, known A)"        : PAL["v1"],
    "LP-ANN (bound b, known A)"         : PAL["v2"],
    "LP-ANN+CMNet (bound b, missing A)" : PAL["v3"],
}
VARIANT_MARKER = {
    "LP-ANN (no bound, known A)"        : "o",
    "LP-ANN (bound b, known A)"         : "s",
    "LP-ANN+CMNet (bound b, missing A)" : "D",
}


def apply_plot_style():
    """Publication plotting style (bold, serif, 300 dpi)."""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 13, "font.weight": "bold",
        "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.labelsize": 14, "axes.labelweight": "bold",
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 12, "legend.framealpha": 0.9,
        "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.8, "axes.linewidth": 1.6,
        "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    })


@dataclass
class RunConfig:
    """Everything that distinguishes one study from another.

    name        : short tag used in console output
    lp_relax    : if True, solve the LP relaxation of every forward problem
    solver_tl   : per-solve time limit passed to the forward solver
    budget_s    : per-problem wall-clock cap on inverse solving
    out_root    : directory that receives csv/ txt/ plots/ subfolders
    scale       : "small" or "large" (selects the benchmark generator)
    p1,p2,p3    : phase-1/2/3 iteration budgets for the runner
    sc,sb,pat   : alternation steps for c, for b, and the patience
    p3_cmnet,sA : Variant-3 ConstraintMatrixNet phase budget and joint steps
    """
    name: str = "small_exact"
    lp_relax: bool = False
    solver_tl: float = SOLVER_TL
    budget_s: float = PROBLEM_BUDGET_S
    out_root: str = "outputs/small_exact"
    scale: str = "small"
    p1: int = 200
    p2: int = 200
    p3: int = 45
    sc: int = 12
    sb: int = 12
    pat: int = 8
    p3_cmnet: int | None = None
    sA: int | None = None

    @property
    def csv_dir(self):   return os.path.join(self.out_root, "csv")
    @property
    def txt_dir(self):   return os.path.join(self.out_root, "txt")
    @property
    def plots_dir(self): return os.path.join(self.out_root, "plots")

    def make_dirs(self):
        for d in (self.csv_dir, self.txt_dir, self.plots_dir):
            os.makedirs(d, exist_ok=True)


# --- Three ready-made study configurations ---
SMALL_EXACT = RunConfig(
    name="small_exact", lp_relax=False, solver_tl=1000.0, budget_s=1000.0,
    out_root="outputs/small_exact", scale="small",
)
SMALL_LP_RELAX = RunConfig(
    name="small_lp_relax", lp_relax=True, solver_tl=1000.0, budget_s=1000.0,
    out_root="outputs/small_lp_relax", scale="small",
)
LARGE = RunConfig(
    name="large", lp_relax=True, solver_tl=8.0, budget_s=1000.0,
    out_root="outputs/large", scale="large",
)
