"""Human-readable mathematical formulation export.

Builds per-instance LP/IP/MIP formulation panels (initial vs learned) and
writes them to TXT and CSV, one block per instance and variant."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .config import VARIANT_SUFFIX


def _coef_str(val, is_missing, learned):
    """Format one A coefficient for the math panels.
    Initial panel (learned=False): missing entries are unknown -> shown as '?'.
    Learned panel (learned=True):  missing entries show the recovered value with
    a trailing '*' to flag that ConstraintMatrixNet filled them."""
    if is_missing and not learned:
        return '(?)'                       # unknown at the start
    if is_missing and learned:
        return f'{val:.1f}*'               # recovered value, flagged
    return f'{val:.1f}'                    # known coefficient


def _math_panel_lp(prob, b0, c_lrn, b_lrn, A_init=None, A_lrn=None,
                   show_missing=False):
    A_init = prob['A'] if A_init is None else A_init
    A_lrn  = A_init     if A_lrn  is None else A_lrn
    miss   = prob.get('missing_info', {}).get('mask') if show_missing else None
    def mflag(k, j):
        return bool(miss[k, j]) if miss is not None else False

    lines_init = [
        'Initial:',
        'max c_0^T x',
        's.t.',
    ]
    for k in range(len(b0)):
        row = A_init[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=False)
        a1 = _coef_str(row[1], mflag(k, 1), learned=False)
        lines_init.append(f'  {a0}*x1 + {a1}*x2 <= {b0[k]:.2f}')
    lines_init += ['x >= 0', 'c_0 ~ Uniform[1,200]']
    if miss is not None:
        lines_init.append("((?): A coeff unknown / missing)")

    lines_lrn = [
        'Learned:',
        'max c*^T x',
        's.t.',
    ]
    for k in range(len(b_lrn)):
        row = A_lrn[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=True)
        a1 = _coef_str(row[1], mflag(k, 1), learned=True)
        lines_lrn.append(f'  {a0}*x1 + {a1}*x2 <= {b_lrn[k]:.2f}')
    lines_lrn += ['x >= 0',
                  f'c* = [{c_lrn[0]:.1f}, {c_lrn[1]:.1f}]']
    if miss is not None:
        lines_lrn.append("(*: A coeff recovered by ConstraintMatrixNet)")
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _math_panel_ip(prob, b0, c_lrn, b_lrn, A_init=None, A_lrn=None,
                   show_missing=False):
    A_init = prob['A'] if A_init is None else A_init
    A_lrn  = A_init     if A_lrn  is None else A_lrn
    miss   = prob.get('missing_info', {}).get('mask') if show_missing else None
    def mflag(k, j):
        return bool(miss[k, j]) if miss is not None else False
    lines_init = [
        'Initial (IP):',
        'max c_0^T x',
        's.t.',
    ]
    for k in range(min(len(b0), 4)):
        row = A_init[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=False)
        a1 = _coef_str(row[1], mflag(k, 1), learned=False)
        lines_init.append(f'  {a0}*x1 + {a1}*x2 <= {b0[k]:.2f}')
    lines_init.append('x in Z_>=0^N')
    lines_init.append('b0 = 1.4 * A * x_hat')
    if miss is not None:
        lines_init.append("((?): A coeff missing)")

    lines_lrn = [
        'Learned (IP):',
        'max c*^T x',
        's.t.',
    ]
    for k in range(min(len(b_lrn), 4)):
        row = A_lrn[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=True)
        a1 = _coef_str(row[1], mflag(k, 1), learned=True)
        lines_lrn.append(f'  {a0}*x1 + {a1}*x2 <= {b_lrn[k]:.2f}')
    lines_lrn.append('x in Z_>=0^N')
    lines_lrn.append(f'c* = [{c_lrn[0]:.1f}, {c_lrn[1]:.1f}]')
    if miss is not None:
        lines_lrn.append("(*: A coeff recovered)")
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _math_panel_mip(prob, b0, c_lrn, b_lrn, A_init=None, A_lrn=None,
                    show_missing=False):
    A_init = prob['A'] if A_init is None else A_init
    A_lrn  = A_init     if A_lrn  is None else A_lrn
    miss   = prob.get('missing_info', {}).get('mask') if show_missing else None
    def mflag(k, j):
        return bool(miss[k, j]) if miss is not None else False
    lines_init = [
        'Initial (MIP):',
        'max c_0^T x',
        's.t.',
    ]
    for k in range(min(len(b0), 3)):
        row = A_init[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=False)
        a1 = _coef_str(row[1], mflag(k, 1), learned=False)
        lines_init.append(f'  {a0}*x1 + {a1}*x2 <= {b0[k]:.2f}')
    lines_init.append('x1 in R_>=0, x2 in Z_>=0')
    lines_init.append('b0 = 1.4 * A * x_hat')
    if miss is not None:
        lines_init.append("((?): A coeff missing)")

    lines_lrn = [
        'Learned (MIP):',
        'max c*^T x',
        's.t.',
    ]
    for k in range(min(len(b_lrn), 3)):
        row = A_lrn[k]
        a0 = _coef_str(row[0], mflag(k, 0), learned=True)
        a1 = _coef_str(row[1], mflag(k, 1), learned=True)
        lines_lrn.append(f'  {a0}*x1 + {a1}*x2 <= {b_lrn[k]:.2f}')
    lines_lrn.append('x1 in R_>=0, x2 in Z_>=0')
    lines_lrn.append(f'c* = [{c_lrn[0]:.1f}, {c_lrn[1]:.1f}]')
    if miss is not None:
        lines_lrn.append("(*: A coeff recovered)")
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _add_math_box(ax, text, loc='lower right', fontsize=7.0):
    props = dict(boxstyle='round,pad=0.4', facecolor='#FFFDE7',
                 edgecolor='#B7950B', alpha=0.90, linewidth=1.1)
    locs = {
        'lower right': ((0.98, 0.02), 'right',  'bottom'),
        'lower left' : ((0.02, 0.02), 'left',   'bottom'),
        'upper right': ((0.98, 0.98), 'right',  'top'),
        'upper left' : ((0.02, 0.98), 'left',   'top'),
    }
    xy, ha, va = locs.get(loc, locs['lower right'])
    ax.text(xy[0], xy[1], text, transform=ax.transAxes,
            fontsize=fontsize, ha=ha, va=va, bbox=props,
            zorder=20, linespacing=1.5)


def _fmt_vec(v, label, indent=4, per_row=8):
    """Format a numpy vector as aligned columns with a label."""
    pad   = ' ' * indent
    parts = [f'{x:10.4f}' for x in v]
    lines = []
    for i in range(0, len(parts), per_row):
        chunk = '  '.join(parts[i:i + per_row])
        lines.append(pad + chunk)
    return f'{pad}{label}:\n' + '\n'.join(lines)


def _fmt_matrix(A, label, indent=4, per_row=8):
    """Format a 2D numpy matrix row by row."""
    pad   = ' ' * indent
    lines = [f'{pad}{label}  ({A.shape[0]} x {A.shape[1]}):']
    for i, row in enumerate(A):
        parts = [f'{x:8.4f}' for x in row]
        row_chunks = []
        for j in range(0, len(parts), per_row):
            row_chunks.append('  '.join(parts[j:j + per_row]))
        lines.append(f'{pad}  row {i+1:2d}:  ' + ('\n' + pad + ' ' * 10).join(row_chunks))
    return '\n'.join(lines)


def _fmt_matrix_masked(A, label, mask, indent=4, per_row=8):
    """Format a matrix where masked (missing) entries are shown as '____'."""
    pad   = ' ' * indent
    lines = [f'{pad}{label}  ({A.shape[0]} x {A.shape[1]}):']
    for i, row in enumerate(A):
        cells = []
        for j, x in enumerate(row):
            if mask[i, j]:
                cells.append(f'{"____":>8s}')
            else:
                cells.append(f'{x:8.4f}')
        row_chunks = []
        for j in range(0, len(cells), per_row):
            row_chunks.append('  '.join(cells[j:j + per_row]))
        lines.append(f'{pad}  row {i+1:2d}:  ' + ('\n' + pad + ' ' * 10).join(row_chunks))
    return '\n'.join(lines)


def _fmt_var_types(var_types, indent=4):
    pad = ' ' * indent
    labels = ['C=continuous', 'I=integer']
    return f'{pad}var_types: [{", ".join(var_types)}]  ({", ".join(labels)})'


def _build_formulation_block(prob, our_res, idx):
    """
    Build the full text block for one problem (initial + learned formulations).

    Parameters
    ----------
    prob     : problem dict from get_all_problems()
    our_res  : full_result dict from LP-ANN (or None if run failed)
    idx      : 1-based index for display numbering

    Returns
    -------
    block : str   — human-readable multi-line block
    row   : dict  — flat dict suitable for CSV row
    """
    pid   = prob['id']
    ptype = prob['type']
    name  = prob['name']
    ref   = prob['reference']
    desc  = prob['description']
    A     = prob['A']
    b0    = prob['b0']
    xh    = prob['x_hat']
    vt    = prob['var_types']
    N     = prob['n_vars']
    M     = prob['n_cons']

    SEP  = '=' * 72
    SEP2 = '-' * 72

    # ── Metadata ──────────────────────────────────────────────────────────
    lines = [
        SEP,
        f'  PROBLEM {idx:2d} / 30   [{pid}]  {ptype}',
        f'  Name      : {name}',
        f'  Reference : {ref}',
        f'  Desc      : {desc}',
        f'  Size      : {N} variables  x  {M} constraints',
        SEP2,
    ]

    # ── Target solution x_hat ─────────────────────────────────────────────
    lines.append('  TARGET SOLUTION  x_hat  (given, to be certified as optimal):')
    lines.append(_fmt_vec(xh, 'x_hat', indent=4))
    lines.append(_fmt_var_types(vt))
    lines.append('')

    # ── Constraint matrix A ───────────────────────────────────────────────
    A_hat = our_res.get('A_hat') if our_res is not None else None
    miss  = prob.get('missing_info', {}).get('mask')
    has_missing = (A_hat is not None) and (miss is not None) and bool(np.any(miss))
    if has_missing:
        # Show the OBSERVED matrix (missing entries blanked), then later the
        # recovered A_hat, plus a count of how many cells were missing.
        A_obs = A.copy().astype(float)
        A_obs[miss] = np.nan   # mark unknown cells
        lines.append('  CONSTRAINT MATRIX  A  (partially KNOWN — some coeffs missing):')
        lines.append('  Observed A (missing entries shown as ____):')
        lines.append(_fmt_matrix_masked(A_obs, 'A_observed', miss, indent=4))
        lines.append('')
        n_miss = int(np.sum(miss))
        lines.append(f'  Missing coefficients: {n_miss} of {A.size} '
                     f'({100.0 * n_miss / A.size:.1f}% of A)')
        lines.append('')
    else:
        lines.append('  CONSTRAINT MATRIX  A  (fully KNOWN, fixed):')
        lines.append(_fmt_matrix(A, 'A', indent=4))
        lines.append('')

    # ── INITIAL FORMULATION ───────────────────────────────────────────────
    lines.append(SEP2)
    lines.append('  [INITIAL FORMULATION]')
    lines.append('  Objective : c_init ~ Uniform[1, 200]  (unknown; any valid c)')
    lines.append('  Constraints: b0 = 1.4 * A * x_hat  (40% slack, non-informative)')
    lines.append('')
    lines.append('  Problem (initial):')
    lines.append('      max   c_init^T x')
    lines.append('      s.t.  A x <= b0')
    lines.append('            x >= 0,  integer constraints per var_types')
    lines.append('')
    lines.append(_fmt_vec(b0, 'b0 = 1.4*A*x_hat', indent=4))
    lines.append('')
    usage = A @ xh
    lines.append(_fmt_vec(usage, 'A*x_hat  (resource usage at x_hat)', indent=4))
    lines.append('')

    # ── LEARNED FORMULATION ───────────────────────────────────────────────
    lines.append(SEP2)
    if our_res is not None:
        c_lrn  = our_res.get('c')
        b_lrn  = our_res.get('b')
        x_opt  = our_res.get('x_opt')
        gap    = our_res.get('gap',     float('nan'))
        gap_pct= our_res.get('gap_pct', float('nan'))
        opt    = our_res.get('optimal', False)
        obj_xh = our_res.get('obj_xhat', float('nan'))
        obj_xo = our_res.get('obj_xopt', float('nan'))

        lines.append('  [LEARNED FORMULATION]   (LP-ANN — our method)')
        lines.append('  Objective : c* recovered by ObjectiveNet f_theta')
        lines.append('  Constraints: b* recovered by ConstraintNet g_phi')
        if has_missing:
            lines.append('  Matrix    : A* recovered by ConstraintMatrixNet h_psi')
            lines.append('               (missing coefficients filled within per-entry boxes)')
        lines.append('')
        lines.append('  Problem (learned):')
        lines.append('      max   c*^T x')
        lines.append('      s.t.  A* x <= b*' if has_missing else '      s.t.  A x <= b*')
        lines.append('            x >= 0,  integer constraints per var_types')
        lines.append('')
        lines.append(_fmt_vec(c_lrn, 'c*  (recovered objective coefficients)', indent=4))
        lines.append('')
        # For V3, the matrix used downstream is the recovered A_hat.
        A_used = np.asarray(A_hat, dtype=np.float32) if has_missing else A
        if has_missing:
            lines.append('  A*  (recovered constraint matrix; missing cells filled):')
            lines.append(_fmt_matrix(A_used, 'A_star', indent=4))
            lines.append('')
            # Per-entry detail: true vs recovered on the missing cells.
            A_true_full = our_res.get('A_true', A)
            lines.append('  Recovered missing coefficients (row, col): '
                         'recovered  [true]:')
            rr, cc = np.where(miss)
            detail = []
            for (i, j) in zip(rr, cc):
                detail.append(f'    A[{i+1},{j+1}] = {A_used[i, j]:8.4f}  '
                              f'[true {float(A_true_full[i, j]):.4f}]')
            lines.extend(detail)
            lines.append('')
        lines.append(_fmt_vec(b_lrn, 'b*  (recovered RHS / tightened constraints)', indent=4))
        lines.append('')
        slack_lrn = b_lrn - A_used @ xh
        lines.append(_fmt_vec(slack_lrn, 'slack = b* - A*_used*x_hat  (residual slack at x_hat)', indent=4))
        lines.append('')
        lines.append('  OPTIMALITY VERIFICATION:')
        lines.append(f'      Obj(x_hat)   = c*^T x_hat           = {obj_xh:.8f}')
        if x_opt is not None:
            lines.append(f'      Obj(x*)      = c*^T x* (forward MIP) = {obj_xo:.8f}')
            xo_str = '  '.join(f'{v:.4f}' for v in x_opt)
            lines.append(f'      x*           = [{xo_str}]')
        else:
            lines.append('      Obj(x*)      = N/A  (forward MIP returned None)')
        gap_str  = f'{gap:.8f}'  if np.isfinite(gap)     else 'inf'
        gp_str   = f'{gap_pct:.8f}%' if np.isfinite(gap_pct) else 'inf'
        lines.append(f'      Gap  (abs)   = |Obj(x_hat) - Obj(x*)| = {gap_str}')
        lines.append(f'      Gap% (pct)   = 100 x gap / max(|Obj(x_hat)|, 1) = {gp_str}')
        lines.append(f'      Optimal flag = {opt}  '
                     f'(gap < eps={OBJ_TOL} and feasibility violation < {FEAS_TOL})')
    else:
        lines.append('  [LEARNED FORMULATION]   -- RESULT NOT AVAILABLE (run failed or skipped)')

    lines.append(SEP)
    lines.append('')

    # ── CSV row ────────────────────────────────────────────────────────────
    row = {
        'problem_id'   : pid,
        'problem_name' : name,
        'problem_type' : ptype,
        'reference'    : ref,
        'n_vars'       : N,
        'n_cons'       : M,
        'var_types'    : str(vt),
        'x_hat'        : str(xh.tolist()),
        'A_shape'      : f'{M}x{N}',
        'A_flat'       : str(A.flatten().tolist()),
        'b0'           : str(b0.tolist()),
        'b0_formula'   : '1.4 * A * x_hat',
    }
    if our_res is not None:
        c_lrn   = our_res.get('c')
        b_lrn   = our_res.get('b')
        x_opt   = our_res.get('x_opt')
        gap     = our_res.get('gap',     float('nan'))
        gap_pct = our_res.get('gap_pct', float('nan'))
        opt     = our_res.get('optimal', False)
        obj_xh  = our_res.get('obj_xhat', float('nan'))
        obj_xo  = our_res.get('obj_xopt', float('nan'))
        row.update({
            'c_learned'     : str(c_lrn.tolist())  if c_lrn  is not None else 'N/A',
            'b_learned'     : str(b_lrn.tolist())  if b_lrn  is not None else 'N/A',
            'slack_learned' : str((b_lrn - A @ xh).tolist()) if b_lrn is not None else 'N/A',
            'x_opt'         : str(x_opt.tolist())  if x_opt  is not None else 'N/A',
            'obj_xhat'      : f'{obj_xh:.8f}'  if np.isfinite(obj_xh) else 'nan',
            'obj_xopt'      : f'{obj_xo:.8f}'  if np.isfinite(obj_xo) else 'nan',
            'gap_abs'       : f'{gap:.8f}'     if np.isfinite(gap)     else 'inf',
            'gap_pct'       : f'{gap_pct:.8f}' if np.isfinite(gap_pct) else 'inf',
            'optimal'       : str(opt),
            'gap_pct_note'  : '100x|c^Tx_hat-c^Tx*|/max(|c^Tx_hat|,1) [0=optimal]',
        })
    else:
        row.update({k: 'N/A' for k in
                    ['c_learned', 'b_learned', 'slack_learned', 'x_opt',
                     'obj_xhat', 'obj_xopt', 'gap_abs', 'gap_pct', 'optimal']})
        row['gap_pct_note'] = 'run failed or skipped'

    return '\n'.join(lines), row


def save_formulations_txt(problems, records, savedir='txt',
                          method='LP-ANN (bound b, known A)', suffix=''):
    """
    Save the initial and learned mathematical formulations for all 30 problems.

    Outputs
    -------
    txt/formulations_all.txt  — full human-readable report, one block per problem
    txt/formulations_all.csv  — flat CSV, one row per problem (LP-ANN results only)

    Parameters
    ----------
    problems : list of problem dicts from get_all_problems()
    records  : list of result dicts from run_all()
    savedir  : output directory (default 'txt')
    """
    os.makedirs(savedir, exist_ok=True)

    # Build lookup: problem_id -> selected method's full_result
    lp_ann_results = {}
    for rec in records:
        if rec['method'] == method and rec.get('full_result') is not None:
            lp_ann_results[rec['problem_id']] = rec['full_result']

    txt_path = os.path.join(savedir, f'formulations_all{suffix}.txt')
    csv_path = os.path.join(savedir, f'formulations_all{suffix}.csv')

    header_lines = [
        '=' * 72,
        '  LP-ANN INVERSE OPTIMISATION — MATHEMATICAL FORMULATIONS',
        '  All 30 Benchmark Problems: Initial and Learned (LP-ANN)',
        '',
        '  NOTATION:',
        '    x_hat  : target solution to be certified as optimal',
        '    A      : constraint matrix  (fixed, given)',
        '    b0     : initial RHS  = 1.4 * A * x_hat  (40% slack)',
        '    c_init : initial objective  ~ Uniform[1, 200]  (unknown)',
        '    c*     : learned objective  from ObjectiveNet f_theta',
        '    b*     : learned RHS        from ConstraintNet g_phi',
        '    gap    : |c*^T x_hat - c*^T x*|  where x* = argmax c*^T x s.t. Ax<=b*',
        '    gap%   : 100 x gap / max(|c*^T x_hat|, 1)   [0% = optimal]',
        '    OBJ_TOL: ' + str(OBJ_TOL) + '   (problem declared optimal when gap < OBJ_TOL)',
        '=' * 72,
        '',
    ]

    all_rows = []
    all_blocks = header_lines[:]

    for idx, prob in enumerate(problems, start=1):
        pid      = prob['id']
        our_res  = lp_ann_results.get(pid)    # None if LP-ANN run failed
        block, row = _build_formulation_block(prob, our_res, idx)
        all_blocks.append(block)
        all_rows.append(row)
        print(f"  Formulation block: {pid}")

    # Write TXT
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_blocks))
    print(f"  Saved: {txt_path}  ({len(problems)} problem blocks)")

    # Write CSV
    if all_rows:
        csv_cols = [
            'problem_id', 'problem_name', 'problem_type', 'reference',
            'n_vars', 'n_cons', 'var_types',
            'x_hat', 'A_shape', 'A_flat', 'b0', 'b0_formula',
            'c_learned', 'b_learned', 'slack_learned',
            'x_opt', 'obj_xhat', 'obj_xopt',
            'gap_abs', 'gap_pct', 'optimal', 'gap_pct_note',
        ]
        df_form = pd.DataFrame(all_rows, columns=csv_cols)
        df_form.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}  ({len(df_form)} rows)")

    return txt_path, csv_path


# ==============================================================================
