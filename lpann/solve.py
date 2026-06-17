"""Forward solver and gap / optimality helpers.

Two HiGHS backends are provided:
  * solve_mip        - dense rows, supports exact MIP or LP relaxation.
  * solve_mip_sparse - bulk passModel() with a CSR matrix, for large instances.
The numerical logic is identical to the original notebooks.
"""
from __future__ import annotations
import time

import numpy as np
import scipy.sparse as sp
import highspy

from .config import OBJ_TOL, FEAS_TOL, SOLVER_TL

_HIGHS_OPTIMAL = highspy.HighsModelStatus.kOptimal
_HIGHS_TIMEOUT = highspy.HighsModelStatus.kTimeLimit


def solve_mip(c, A, b, var_types, time_limit=SOLVER_TL, lp_relax=False):
    """max c^T x  s.t. Ax <= b, x >= 0, using HiGHS (dense rows).

    lp_relax: if True, integer variables are relaxed to continuous and the LP
    relaxation is solved instead of the exact MIP (much faster). If False, the
    exact MIP is solved.
    """
    c = np.asarray(c, dtype=np.double)
    A = np.asarray(A, dtype=np.double)
    b = np.asarray(b, dtype=np.double)
    n = int(c.shape[0])
    m = int(A.shape[0]) if A.ndim == 2 else 0

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", "on")
    h.setOptionValue("threads", 0)
    inf = highspy.kHighsInf

    for _ in range(n):
        h.addVar(0.0, inf)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), c)

    if not lp_relax:
        for j in range(n):
            if var_types[j] == "I":
                h.changeColIntegrality(j, highspy.HighsVarType.kInteger)

    col_idx = np.arange(n, dtype=np.int32)
    for i in range(m):
        h.addRow(-inf, float(b[i]), n, col_idx, A[i])

    h.run()
    status = h.getModelStatus()
    if status in (_HIGHS_OPTIMAL, _HIGHS_TIMEOUT):
        sol = h.getSolution()
        x = np.asarray(sol.col_value, dtype=np.float32)
        if x.size == n and np.all(np.isfinite(x)):
            return x
    return None


def solve_mip_sparse(c, A, b, var_types=None, time_limit=SOLVER_TL):
    """LP relaxation of max c^T x s.t. Ax <= b, x >= 0 via one bulk passModel().

    Used for large instances. var_types is accepted for interface compatibility
    but ignored (all variables are continuous). A CSR matrix gives a row-wise
    sparse representation so there are no per-variable Python objects.
    """
    N = len(c)
    M = len(b)
    A_csr = sp.csr_matrix(np.asarray(A, dtype=np.float64))

    lp = highspy.HighsLp()
    lp.num_col_   = N
    lp.num_row_   = M
    lp.col_cost_  = (-np.asarray(c, dtype=np.float64))     # negate: HiGHS minimises
    lp.col_lower_ = np.zeros(N, dtype=np.float64)
    lp.col_upper_ = np.full(N, highspy.kHighsInf, dtype=np.float64)
    lp.row_lower_ = np.full(M, -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = np.asarray(b, dtype=np.float64)

    lp.a_matrix_.format_  = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.num_col_ = N
    lp.a_matrix_.num_row_ = M
    lp.a_matrix_.start_   = A_csr.indptr.astype(np.int32)
    lp.a_matrix_.index_   = A_csr.indices.astype(np.int32)
    lp.a_matrix_.value_   = A_csr.data.astype(np.float64)

    h = highspy.Highs()
    h.silent()
    h.passModel(lp)
    h.run()
    if h.getModelStatus() == _HIGHS_OPTIMAL:
        return np.array(h.allVariableValues(), dtype=np.float32)
    return None


def _budget_exceeded(deadline):
    """True once the per-problem wall-clock budget is used up."""
    return deadline is not None and time.time() >= deadline


def _round_integer_vars(x, var_types):
    x_use = x.copy()
    if var_types is None:
        return x_use
    for i, vt in enumerate(var_types):
        if vt == "I":
            x_use[i] = round(x_use[i])
    return x_use


def _eval_obj(c, x, var_types):
    return float(c @ _round_integer_vars(x, var_types))


def compute_gap(c, x_hat, x_opt, var_types):
    if x_opt is None:
        return float("inf")
    return abs(_eval_obj(c, x_hat, var_types) - _eval_obj(c, x_opt, var_types))


def compute_gap_pct(c, x_hat, x_opt, var_types):
    gap   = compute_gap(c, x_hat, x_opt, var_types)
    obj_h = abs(_eval_obj(c, x_hat, var_types))
    return 100.0 * gap / max(obj_h, 1.0)


def is_optimal(x_hat, x_opt, c, A, b, var_types,
               obj_tol=OBJ_TOL, feas_tol=FEAS_TOL):
    if x_opt is None:
        return False
    fv  = float(np.maximum(A @ x_hat - b, 0).max())
    gap = compute_gap(c, x_hat, x_opt, var_types)
    return fv <= feas_tol and gap <= obj_tol
