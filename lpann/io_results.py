"""Result serialization and console summary.

save_all_csvs writes the raw and summary CSVs; print_class_analysis prints
the per-class performance table for the three variants."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .config import PTYPES, VARIANTS, VARIANT_SHORT


def save_all_csvs(records, savedir='csv'):
    cols = ['problem_id', 'problem_name', 'problem_type', 'n_vars', 'n_cons',
            'method', 'recovers_c', 'recovers_b',
            'obj_xhat', 'obj_xopt',
            'gap', 'gap_pct',
            'optimal', 'feas_violation', 'solve_time_s',
            'n_missing', 'missing_frac', 'A_recovery_mae',
            'reference', 'note', 'failure_reason', 'status']
    rows = [{c: r.get(c, '') for c in cols} for r in records]
    df   = pd.DataFrame(rows, columns=cols)

    float_cols = ['obj_xhat', 'obj_xopt', 'gap', 'gap_pct',
                  'feas_violation', 'solve_time_s']
    for fc in float_cols:
        df[fc] = df[fc].apply(
            lambda x: f'{x:.8f}'
            if isinstance(x, (float, np.floating)) and np.isfinite(x)
            else x)

    df.to_csv(f'{savedir}/results_all.csv', index=False)
    print(f"  Saved: {savedir}/results_all.csv ({len(df)} rows)")

    df2 = pd.read_csv(f'{savedir}/results_all.csv')

    summ = []
    for meth in df2['method'].unique():
        sub    = df2[df2['method'] == meth]
        sub_gp = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
        sub_gp = sub_gp[~np.isinf(sub_gp)]
        summ.append({
            'method'         : meth,
            'n_problems'     : len(sub),
            'n_optimal'      : int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).sum()),
            'optimality_pct' : round(100 * pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).mean(), 4),
            'gap_pct_mean'   : f'{sub_gp.mean():.8f}'   if len(sub_gp) > 0 else 'nan',
            'gap_pct_median' : f'{sub_gp.median():.8f}' if len(sub_gp) > 0 else 'nan',
            'gap_pct_min'    : f'{sub_gp.min():.8f}'    if len(sub_gp) > 0 else 'nan',
            'gap_pct_max'    : f'{sub_gp.max():.8f}'    if len(sub_gp) > 0 else 'nan',
            'time_mean_s'    : round(pd.to_numeric(sub['solve_time_s'], errors='coerce').mean(), 4),
            'recovers_b'     : str(sub['recovers_b'].any()),
            'gap%_note'      : '100x|c^Tx^-c^Tx*|/max(|c^Tx^|,1)  [0%=optimal]',
        })
    pd.DataFrame(summ).to_csv(f'{savedir}/summary_by_method.csv', index=False)
    print(f"  Saved: {savedir}/summary_by_method.csv")

    type_summ = []
    for pt in ['LP', 'IP', 'MIP']:
        for meth in df2['method'].unique():
            sub = df2[(df2['problem_type'] == pt) & (df2['method'] == meth)]
            if not len(sub):
                continue
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)]
            type_summ.append({
                'problem_type'  : pt, 'method': meth,
                'n_problems'    : len(sub),
                'n_optimal'     : int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).sum()),
                'optimality_pct': round(100 * pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).mean(), 4),
                'gap_pct_mean'  : f'{gps.mean():.8f}'   if len(gps) > 0 else 'nan',
                'gap_pct_median': f'{gps.median():.8f}' if len(gps) > 0 else 'nan',
                'time_mean_s'   : round(pd.to_numeric(sub['solve_time_s'], errors='coerce').mean(), 4),
            })
    pd.DataFrame(type_summ).to_csv(f'{savedir}/summary_by_type.csv', index=False)
    print(f"  Saved: {savedir}/summary_by_type.csv")

    # ── NEW: per-class pivot (rows = class, cols = variant) for the paper ────
    # Optimality rate and mean gap% laid out class x variant, easy to drop into
    # a paper table.
    pivot_rows = []
    for pt in PTYPES:
        row_opt = {'metric': 'optimality_pct', 'problem_type': pt}
        row_gap = {'metric': 'gap_pct_mean',   'problem_type': pt}
        row_tim = {'metric': 'time_mean_s',    'problem_type': pt}
        for meth in VARIANTS:
            sub = df2[(df2['problem_type'] == pt) & (df2['method'] == meth)]
            opt = pd.to_numeric(sub['optimal'], errors='coerce').fillna(0)
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)]
            tim = pd.to_numeric(sub['solve_time_s'], errors='coerce')
            sh = VARIANT_SHORT[meth]
            row_opt[sh] = round(100 * opt.mean(), 4) if len(sub) else 'nan'
            row_gap[sh] = f'{gps.mean():.8f}' if len(gps) else 'nan'
            row_tim[sh] = round(tim.mean(), 4) if len(sub) else 'nan'
        pivot_rows += [row_opt, row_gap, row_tim]
    pivot_cols = ['metric', 'problem_type'] + [VARIANT_SHORT[m] for m in VARIANTS]
    pd.DataFrame(pivot_rows, columns=pivot_cols).to_csv(
        f'{savedir}/class_variant_pivot.csv', index=False)
    print(f"  Saved: {savedir}/class_variant_pivot.csv")

    # ── NEW: V3 constraint-matrix recovery, per class ────────────────────────
    rec_rows = []
    v3 = 'LP-ANN+CMNet (bound b, missing A)'
    for pt in PTYPES:
        sub = df2[(df2['problem_type'] == pt) & (df2['method'] == v3)]
        if not len(sub):
            continue
        mae = pd.to_numeric(sub['A_recovery_mae'], errors='coerce').dropna()
        mf  = pd.to_numeric(sub['missing_frac'], errors='coerce').dropna()
        nm  = pd.to_numeric(sub['n_missing'], errors='coerce').dropna()
        rec_rows.append({
            'problem_type'        : pt,
            'n_problems'          : len(sub),
            'mean_missing_frac'   : f'{mf.mean():.6f}'  if len(mf)  else 'nan',
            'mean_n_missing'      : f'{nm.mean():.2f}'  if len(nm)  else 'nan',
            'mean_A_recovery_mae' : f'{mae.mean():.6f}' if len(mae) else 'nan',
            'max_A_recovery_mae'  : f'{mae.max():.6f}'  if len(mae) else 'nan',
        })
    pd.DataFrame(rec_rows).to_csv(f'{savedir}/v3_recovery_by_class.csv', index=False)
    print(f"  Saved: {savedir}/v3_recovery_by_class.csv")

    return df2


# ==============================================================================


# ─── SECTION 14: PER-CLASS SUMMARY PRINTER ───────────────────────────────────
# ==============================================================================

def print_class_analysis(df):
    """Print a class x variant table of optimality rate and mean gap%, then a
    short per-variant overall line. This is the text companion to the per-class
    plots and the class_variant_pivot.csv."""
    print("\n" + "=" * 78)
    print("  PER-CLASS PERFORMANCE OF THE THREE LP-ANN VARIANTS")
    print("  gap% = 100x|c^T x^ - c^T x*| / max(|c^T x^|,1)   [0% = x^ optimal]")
    print("=" * 78)

    for pt in PTYPES:
        print(f"\n  [{pt} problems]")
        print(f"    {'Variant':<26s}  {'Opt':>7s}  {'MeanGap%':>14s}  "
              f"{'MedGap%':>14s}  {'Time(s)':>8s}")
        print("    " + "-" * 74)
        for meth in VARIANTS:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            if not len(sub):
                continue
            n_o = int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(False).sum())
            n_t = len(sub)
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)]
            tm  = pd.to_numeric(sub['solve_time_s'], errors='coerce').mean()
            mean_s = f'{gps.mean():.8f}'   if len(gps) else 'nan'
            med_s  = f'{gps.median():.8f}' if len(gps) else 'nan'
            print(f"    {VARIANT_SHORT[meth]:<26s}  {n_o:2d}/{n_t:<4d}  "
                  f"{mean_s:>14s}  {med_s:>14s}  {tm:8.1f}")

    # V3 recovery line
    v3 = 'LP-ANN+CMNet (bound b, missing A)'
    sub = df[df['method'] == v3]
    if len(sub):
        mae = pd.to_numeric(sub['A_recovery_mae'], errors='coerce').dropna()
        mf  = pd.to_numeric(sub['missing_frac'], errors='coerce').dropna()
        print("\n  [V3 constraint-matrix recovery, all classes]")
        if len(mf):
            print(f"    Masked fraction of A : mean {100*mf.mean():.1f}% "
                  f"(range {100*mf.min():.1f}-{100*mf.max():.1f}%)")
        if len(mae):
            print(f"    A-recovery MAE       : mean {mae.mean():.4f}  "
                  f"(missing entries vs ground truth)")
        print("    Note: the inverse problem certifies x_hat as optimal; a different A")
        print("          that still certifies x_hat is valid, so MAE>0 with gap%=0 is fine.")
    print("=" * 78)


# ==============================================================================
# ─── MAIN ─────────────────────────────────────────────────────────────────────
# ==============================================================================
