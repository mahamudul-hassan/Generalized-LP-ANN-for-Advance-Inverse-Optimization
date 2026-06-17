"""LP-ANN: a solver-integrated alternating neural network framework for
inverse linear, integer, and mixed-integer optimization.

The package recovers, from a single target solution x_hat, the objective
coefficients (c), the right-hand sides (b), and partially missing
constraint-matrix entries (A) so that x_hat is certified optimal for the
reconstructed forward problem. Three variants of increasing difficulty are
provided:

    V1  InverseMIPJAXNoBound  - unknown c, unknown b, known A
    V2  InverseMIPJAX         - adds per-constraint RHS bounds
    V3  InverseMIPMissingA    - adds ConstraintMatrixNet for missing A entries

Typical use:

    from lpann import run_study, SMALL_EXACT
    run_study(SMALL_EXACT)
"""
__version__ = "1.0.0"

from .config import (
    RunConfig, SMALL_EXACT, SMALL_LP_RELAX, LARGE,
    VARIANTS, VARIANT_SHORT, PTYPES, apply_plot_style,
)
from .solve import (
    solve_mip, solve_mip_sparse, compute_gap, compute_gap_pct, is_optimal,
)
from .networks import ObjectiveNet, ConstraintNet, ConstraintMatrixNet
from .solvers import (
    InverseMIPJAXNoBound, InverseMIPJAX, InverseMIPMissingA,
    make_missing_mask, configure_solver,
)
from .benchmarks import get_small_problems, get_large_problems
from .runner import run_one, run_all
from .study import run_study

__all__ = [
    "RunConfig", "SMALL_EXACT", "SMALL_LP_RELAX", "LARGE",
    "VARIANTS", "VARIANT_SHORT", "PTYPES", "apply_plot_style",
    "solve_mip", "solve_mip_sparse", "compute_gap", "compute_gap_pct",
    "is_optimal", "ObjectiveNet", "ConstraintNet", "ConstraintMatrixNet",
    "InverseMIPJAXNoBound", "InverseMIPJAX", "InverseMIPMissingA",
    "make_missing_mask", "configure_solver",
    "get_small_problems", "get_large_problems",
    "run_one", "run_all", "run_study",
]
