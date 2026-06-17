"""Experiment runner: run_one solves a single (problem, variant) pair;
run_all sweeps every variant over every problem and returns the records."""
from __future__ import annotations

import time
import numpy as np

from .config import VARIANTS, VARIANT_SHORT, PROBLEM_BUDGET_S
from .solvers import (InverseMIPJAXNoBound, InverseMIPJAX, InverseMIPMissingA)


def run_one(prob, method_name, p1=200, p2=200, p3=45, sc=12, sb=12, pat=8,
            p3_cmnet=None, sA=None, budget_s=PROBLEM_BUDGET_S):
    pid = prob['id']
    A   = prob['A']
    b0  = prob['b0']
    xh  = prob['x_hat']
    vt  = prob['var_types']

    # Deterministic per-problem seed so each method's network init is fixed and
    # independent of the order methods run in (otherwise the shared global KEY
    # advances differently depending on which solvers ran before). Uses a stable
    # hash (md5) so the seed is identical across Python processes.
    import hashlib
    seed = 42 + int(hashlib.md5(pid.encode()).hexdigest(), 16) % 100000

    base = dict(problem_id=pid, problem_name=prob['name'],
                problem_type=prob['type'], n_vars=prob['n_vars'],
                n_cons=prob['n_cons'], method=method_name,
                reference=prob['reference'])
    try:
        if method_name == 'LP-ANN (no bound, known A)':
            # Variant 1: fully known A, NO per-constraint b box.
            # b lives on the 40%-slack band [A*x_hat, b0], b0 = 1.4*A*x_hat.
            solver = InverseMIPJAXNoBound(A, b0, xh, vt,
                                          lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                                          scan_chunk=50, hidden=64, verbose=False,
                                          seed=seed)
            res = solver.fit(p1=p1, p2=p2, p3_rounds=p3,
                             steps_c=sc, steps_b=sb, patience=pat,
                             budget_s=budget_s)
        elif method_name == 'LP-ANN (bound b, known A)':
            # Variant 2: fully known A, per-constraint allowable RHS box.
            solver = InverseMIPJAX(A, b0, xh, vt,
                                   b_lo=prob.get('b_lo'), b_hi=prob.get('b_hi'),
                                   lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                                   scan_chunk=50, hidden=64, verbose=False,
                                   seed=seed)
            res = solver.fit(p1=p1, p2=p2, p3_rounds=p3,
                             steps_c=sc, steps_b=sb, patience=pat,
                             budget_s=budget_s)
        elif method_name == 'LP-ANN+CMNet (bound b, missing A)':
            # Variant 3: bound for b + 10-20% of A missing (ConstraintMatrixNet).
            # Phase counts for the 4-phase missing-A solver:
            #   p1        -> Phase 1 (ObjectiveNet)     gradient steps
            #   p2        -> Phase 2 (ConstraintNet)    gradient steps
            #   p3_cmnet  -> Phase 3 (ConstraintMatrixNet) gradient steps
            #                (defaults to p2 if not given)
            #   p3        -> Phase 4 (Joint) alternating rounds
            #   sA        -> inner ConstraintMatrixNet steps per Phase-4 round
            #                (defaults to sb if not given)
            p3cm = p3_cmnet if p3_cmnet is not None else p2
            sAc  = sA        if sA       is not None else sb
            solver = InverseMIPMissingA(
                prob['missing_info'], b0, xh, vt,
                b_lo=prob.get('b_lo'), b_hi=prob.get('b_hi'),
                lr=3e-3, lr_p4=8e-4, grad_clip=1.0, hidden=64, verbose=False,
                seed=seed)
            res = solver.fit(p1=p1, p2=p2, p3=p3cm, p4_rounds=p3,
                             steps_c=sc, steps_b=sb, steps_A=sAc, patience=pat,
                             budget_s=budget_s)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        b_used = res['b']
        fv     = float(np.maximum(A @ xh - b_used, 0).max())

        base.update(dict(
            gap          = res['gap'],
            gap_pct      = res['gap_pct'],
            optimal      = res['optimal'],
            feas_violation = fv,
            solve_time_s = res['time'],
            recovers_c   = res['recovers_c'],
            recovers_b   = res['recovers_b'],
            obj_xhat     = res.get('obj_xhat', float('nan')),
            obj_xopt     = res.get('obj_xopt', float('nan')),
            A_recovery_mae = res.get('A_recovery_mae', ''),
            n_missing      = res.get('n_missing', ''),
            missing_frac   = res.get('missing_frac', ''),
            note         = res.get('note', ''),
            failure_reason = res.get('failure_reason', ''),
            status       = 'success',
            full_result  = res))
    except Exception as e:
        print(f"    ERROR {pid} {method_name}: {e}")
        traceback.print_exc()
        base.update(dict(
            gap=float('nan'), gap_pct=float('nan'),
            optimal=False, feas_violation=float('nan'),
            solve_time_s=float('nan'), recovers_c=False, recovers_b=False,
            obj_xhat=float('nan'), obj_xopt=float('nan'),
            note=str(e), failure_reason=str(e),
            status='error', full_result=None))
    return base


def run_all(problems, verbose=True, **kwargs):
    methods = VARIANTS
    records = []
    total   = len(problems) * len(methods)
    done    = 0

    HDR = (f"  {'#':>5s}  {'ID':<6s}  {'Variant':<34s}  {'V':>2s}  {'miss%':>6s}  "
           f"{'Obj(x^)':>12s}  {'Obj(x*)':>12s}  {'gap%':>12s}  {'gap(abs)':>12s}  {'t(s)':>5s}")
    SEP = "  " + "-" * 117
    if verbose:
        print(SEP)
        print(HDR)
        print(SEP)

    for prob in problems:
        for meth in methods:
            done += 1
            t0  = time.time()
            rec = run_one(prob, meth, **kwargs)
            el  = time.time() - t0

            if verbose:
                opt_s  = 'Y' if rec['optimal'] else 'N'
                obj_h  = rec['obj_xhat']
                obj_o  = rec['obj_xopt']
                gap_a  = rec['gap']
                gp     = rec['gap_pct']
                oh_s   = f"{obj_h:12.4f}" if not np.isnan(obj_h)  else f"{'N/A':>12s}"
                oo_s   = f"{obj_o:12.4f}" if not np.isnan(obj_o)  else f"{'N/A':>12s}"
                ga_s   = f"{gap_a:12.6f}" if not np.isnan(gap_a)  else f"{'N/A':>12s}"
                gp_s   = f"{gp:11.6f}%" if not np.isnan(gp) and not np.isinf(gp) else f"{'N/A':>12s}"
                mf     = rec.get('missing_frac', '')
                mf_s   = f"{100.0*mf:5.1f}%" if isinstance(mf, (int, float)) else f"{'-':>6s}"
                print(f"  [{done:3d}/{total}]  {prob['id']:<6s}  {VARIANT_SHORT[meth]:<34s}  "
                      f"{opt_s:>2s}  {mf_s}  {oh_s}  {oo_s}  {gp_s}  {ga_s}  {el:5.0f}s")

            records.append(rec)

    if verbose:
        print(SEP)
        print(f"  gap% = 100x|c^T x^ - c^T x*| / max(|c^T x^|,1)   "
              f"[0% = x^ IS optimal;  higher = worse]")
        print(SEP)

    return records
