"""Benchmark problem generators.

get_small_problems() returns the 30 small instances (10 LP, 10 IP, 10 MIP)
modeled on classical OR structures. get_large_problems() returns the 9
large sparse instances (100/500/1000 variables across LP, IP, MIP).
Both attach per-constraint RHS boxes (Variant 2) and missing-A masks
(Variant 3) with fixed seeds for reproducibility.
"""
from __future__ import annotations

import numpy as np

from .solvers import make_missing_mask


def get_small_problems():
    problems = []

    # Per-problem RNG so allowable ranges are realistic yet reproducible.
    _bnd_rng = np.random.default_rng(2024)
    _mask_ctr = {'k': 0}     # gives each problem a distinct missing-mask seed

    def _add(pid, ptype, name, ref, desc, A, x_hat, var_types, viz=False):
        A   = np.array(A,     dtype=np.float32)
        xh  = np.maximum(np.array(x_hat, dtype=np.float32), 0.0)
        usage = A @ xh
        usage = np.maximum(usage, 0.1)
        b0  = (1.40 * usage).astype(np.float32)

        # ── Realistic per-constraint allowable RHS range [b_lo, b_hi] ─────────
        # Each constraint is a resource with limits. A constraint may have:
        #   'both'  -> a lower AND an upper resource bound
        #   'upper' -> only a maximum capacity (lower bound is the 0 floor)
        #   'lower' -> only a minimum requirement (upper is open / +inf)
        # All bounds are >= 0 (resources are never negative). The lower bound is
        # allowed to sit BELOW current usage A*x_hat, so the model can tighten a
        # constraint toward its real usage if that is what makes x_hat optimal.
        # x_hat feasibility is enforced separately (recovered b >= A*x_hat).
        m = A.shape[0]
        BIG = np.float32(1e9)   # stand-in for an open (+inf) upper bound

        b_lo = np.zeros(m, np.float32)
        b_hi = np.full(m, BIG, np.float32)
        btype = []
        for k in range(m):
            t = _bnd_rng.choice(['both', 'upper', 'lower'], p=[0.5, 0.3, 0.2])
            btype.append(t)
            u = float(usage[k])
            if t in ('both', 'lower'):
                # minimum resource level: somewhere between 50% and 95% of usage
                lo = _bnd_rng.uniform(0.50, 0.95) * u
                b_lo[k] = max(0.0, lo)
            if t in ('both', 'upper'):
                # maximum resource cap: 15% to 60% above usage
                hi = _bnd_rng.uniform(1.15, 1.60) * u
                b_hi[k] = hi
            # guard against a degenerate empty range
            if b_hi[k] <= b_lo[k]:
                b_hi[k] = b_lo[k] + 0.20 * max(u, 1.0)

        b_lo = b_lo.astype(np.float32)
        b_hi = b_hi.astype(np.float32)

        # ── NEW (v5): per-problem missing-coefficient mask + per-entry ranges ─
        _mask_ctr['k'] += 1
        miss_info = make_missing_mask(A, seed=5000 + _mask_ctr['k'])

        problems.append(dict(
            id=pid, type=ptype, name=name, reference=ref, description=desc,
            A=A, x_hat=xh, var_types=var_types, b0=b0,
            b_lo=b_lo, b_hi=b_hi, bound_type=btype,
            missing_info=miss_info,
            n_vars=A.shape[1], n_cons=A.shape[0], is_2d_viz=viz))

    # LP PROBLEMS
    _add('LP01', 'LP', 'Wyndor Glass Co.', 'Hillier & Lieberman (2014)',
         '2-product 3-resource production planning (2D viz)',
         [[1, 0], [0, 2], [3, 2]], [2.0, 6.0], ['C', 'C'], viz=True)
    _add('LP02', 'LP', 'Stigler Diet (5-food)', 'Stigler (1945)',
         '5-food 4-nutrient diet LP',
         [[1.8, 3.1, 4.2, 0.6, 0.8], [0.7, 5.2, 7.1, 0.1, 0.3],
          [12.1, 4.7, 0.4, 14.2, 2.1], [3.1, 6.8, 5.3, 2.2, 1.4]],
         [2.0, 1.0, 1.0, 3.0, 2.0], ['C'] * 5)
    _add('LP03', 'LP', 'Hitchcock Transport 2x3', 'Hitchcock (1941)',
         '2-source 3-destination transport LP',
         [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0],
          [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]],
         [3.0, 2.0, 2.0, 1.0, 3.0, 2.0], ['C'] * 6)
    _add('LP04', 'LP', 'Multi-Resource Production', 'Hillier & Lieberman (2014)',
         '3-product 6-resource production LP',
         [[2, 1, 4], [3, 2, 1], [1, 3, 2], [2, 2, 3], [1, 1, 1], [0, 2, 1]],
         [3.0, 4.0, 2.0], ['C'] * 3)
    _add('LP05', 'LP', 'Alloy Blending', 'Williams (2013)',
         '6-component alloy blending LP',
         [[0.3, 0.2, 0.5, 0.1, 0.4, 0.2], [0.1, 0.3, 0.2, 0.4, 0.1, 0.3],
          [0.5, 0.1, 0.3, 0.2, 0.3, 0.4], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [0.2, 0.4, 0.1, 0.3, 0.2, 0.5], [0.4, 0.2, 0.3, 0.1, 0.5, 0.1]],
         [2.0, 1.0, 3.0, 2.0, 1.0, 2.0], ['C'] * 6)
    _add('LP06', 'LP', 'Network Flow (8 arcs)', 'Ford & Fulkerson (1962)',
         '7-node 8-arc network flow LP',
         [[1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 0, 0, 0],
          [0, 1, 0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 1, 0, 1, 0],
          [0, 0, 0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 0],
          [0, 0, 0, 0, 0, 0, 0, 1]],
         [3.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0], ['C'] * 8)
    r = np.random.default_rng(101)
    _add('LP07', 'LP', 'Multi-Period Inventory', 'Wagner & Whitin (1958)',
         '10-product 8-period inventory LP',
         r.uniform(0.5, 3.0, (8, 10)).round(1),
         r.uniform(1.0, 6.0, 10).round(1), ['C'] * 10)
    r = np.random.default_rng(202)
    _add('LP08', 'LP', 'Markowitz Portfolio LP', 'Markowitz (1952)',
         '12-asset 10-constraint portfolio LP',
         r.uniform(0.1, 2.0, (10, 12)).round(2),
         r.uniform(0.5, 4.0, 12).round(1), ['C'] * 12)
    r = np.random.default_rng(303)
    _add('LP09', 'LP', 'Resource Allocation (15)', 'Dantzig (1963)',
         '15-activity 12-resource allocation LP',
         r.uniform(1.0, 5.0, (12, 15)).round(1),
         r.uniform(1.0, 5.0, 15).round(1), ['C'] * 15)
    r = np.random.default_rng(404)
    _add('LP10', 'LP', 'Large Production LP (20)', 'Dantzig (1963)',
         '20-product 15-resource large LP',
         r.uniform(0.5, 4.0, (15, 20)).round(1),
         r.uniform(1.0, 8.0, 20).round(1), ['C'] * 20)

    # IP PROBLEMS
    _add('IP01', 'IP', '2D Integer Knapsack', 'Pisinger (1995)',
         '2-item 2-resource integer knapsack (2D viz)',
         [[3, 5], [4, 2]], [2.0, 1.0], ['I', 'I'], viz=True)
    _add('IP02', 'IP', '0-1 Knapsack (5 items)', 'Pisinger (1995)',
         '5-item 0-1 knapsack',
         [[3, 5, 2, 4, 6], [2, 3, 4, 1, 5], [1, 1, 1, 1, 1]],
         [1.0, 0.0, 1.0, 1.0, 0.0], ['I'] * 5)
    _add('IP03', 'IP', 'Weingartner Cap. Budgeting', 'Weingartner (1963)',
         '7-project 5-period binary capital budgeting',
         [[4, 6, 3, 7, 2, 5, 8], [3, 4, 5, 2, 6, 3, 4],
          [5, 3, 4, 6, 3, 7, 2], [2, 5, 6, 3, 4, 2, 5], [6, 2, 3, 5, 5, 4, 3]],
         [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], ['I'] * 7)
    _add('IP04', 'IP', 'Set Covering (8x6)', 'Balas & Ho (1980)',
         '8-facility binary set covering, 6 coverage constraints',
         [[1, 0, 1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0, 1, 1, 0],
          [1, 1, 0, 0, 1, 0, 0, 1], [0, 0, 1, 1, 0, 1, 1, 0],
          [1, 0, 0, 1, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 0, 1]],
         [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], ['I'] * 8)
    _add('IP05', 'IP', 'p-Median Location (9)', 'ReVelle & Swain (1970)',
         '9-facility p-median location, 6 demand zone constraints',
         [[2, 3, 1, 4, 2, 3, 1, 2, 3], [3, 1, 4, 2, 3, 1, 2, 3, 1],
          [1, 4, 2, 3, 1, 4, 3, 1, 2], [1, 1, 0, 1, 1, 0, 1, 1, 0],
          [0, 1, 1, 0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 0, 1, 1, 0, 1]],
         [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], ['I'] * 9)
    r = np.random.default_rng(505)
    x6ip = r.integers(0, 2, 10).astype(float)
    x6ip[:4] = 1.0
    _add('IP06', 'IP', 'Multi-Dim Knapsack (10)', 'Shih (1979)',
         '10-item 8-resource multidimensional 0-1 knapsack',
         r.integers(1, 6, (8, 10)).astype(float), x6ip, ['I'] * 10)
    r = np.random.default_rng(606)
    x7ip = np.zeros(12)
    x7ip[::2] = 1.0
    _add('IP07', 'IP', 'Generalized Assignment (12)', 'Ross & Soland (1975)',
         '12-task 8-agent binary generalized assignment',
         r.integers(1, 5, (8, 12)).astype(float), x7ip, ['I'] * 12)
    r = np.random.default_rng(707)
    x8ip = np.zeros(15)
    x8ip[:8] = 1.0
    _add('IP08', 'IP', 'Bin Packing IP (15)', 'Martello & Toth (1990)',
         '15-item 10-bin integer packing',
         r.integers(1, 4, (10, 15)).astype(float), x8ip, ['I'] * 15)
    r = np.random.default_rng(808)
    x9ip = np.zeros(18)
    x9ip[::3] = 1.0
    _add('IP09', 'IP', 'Max-Weight Clique (18)', 'Balas & Yu (1986)',
         '18-variable 12-constraint maximum weight clique IP',
         r.integers(1, 4, (12, 18)).astype(float), x9ip, ['I'] * 18)
    r = np.random.default_rng(909)
    _add('IP10', 'IP', 'Large Integer Program (20)', 'Wolsey (1998)',
         '20-variable 15-constraint large general IP',
         r.integers(1, 6, (15, 20)).astype(float),
         r.integers(0, 4, 20).astype(float), ['I'] * 20)

    # MIP PROBLEMS
    _add('MIP01', 'MIP', 'Production-Setup (2D)', 'Nemhauser & Wolsey (1988)',
         '2D production MIP: 1 continuous + 1 integer (2D viz)',
         [[1, 4], [2, 1]], [4.0, 2.0], ['C', 'I'], viz=True)
    _add('MIP02', 'MIP', 'Lot Sizing Wagner-Whitin', 'Wagner & Whitin (1958)',
         '4-period lot sizing: continuous quantities + binary setups',
         [[1, 50, 0, 0, 0, 0, 0, 0], [0, 0, 1, 50, 0, 0, 0, 0],
          [0, 0, 0, 0, 1, 50, 0, 0], [0, 0, 0, 0, 0, 0, 1, 50],
          [1, 0, 1, 0, 1, 0, 1, 0]],
         [30., 1., 25., 1., 20., 1., 15., 0.],
         ['C', 'I', 'C', 'I', 'C', 'I', 'C', 'I'])
    _add('MIP03', 'MIP', 'Fixed-Charge Transport', 'Balinski (1961)',
         '2x2 fixed-charge transportation with binary route decisions',
         [[1, 0, 1, 0, 30, 0, 30, 0], [0, 1, 0, 1, 0, 30, 0, 30],
          [1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0],
          [1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]],
         [10., 8., 5., 12., 1., 1., 0., 1.],
         ['C', 'C', 'C', 'C', 'I', 'I', 'I', 'I'])
    _add('MIP04', 'MIP', 'Capacitated Facility Location', 'Khumawala (1972)',
         '4-facility 5-zone capacitated facility location MIP',
         [[1, 0, 0, 0, 10, 0, 0, 0, 0], [0, 1, 0, 0, 0, 10, 0, 0, 0],
          [0, 0, 1, 0, 0, 0, 10, 0, 0], [0, 0, 0, 1, 0, 0, 0, 10, 0],
          [1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1],
          [1, 0, 1, 0, 0, 0, 0, 0, 5]],
         [6., 5., 4., 7., 1., 1., 0., 1., 0.],
         ['C', 'C', 'C', 'C', 'I', 'I', 'I', 'I', 'I'])
    r = np.random.default_rng(1010)
    x5m = np.zeros(10)
    x5m[::2]  = r.uniform(1., 5., 5).round(1)
    x5m[1::2] = r.integers(0, 3, 5).astype(float)
    _add('MIP05', 'MIP', 'Job-Shop Scheduling (2x3)', 'Manne (1960)',
         '3-job 2-machine job-shop MIP',
         r.uniform(1.0, 5.0, (8, 10)).round(1), x5m, ['C', 'I'] * 5)
    _add('MIP06', 'MIP', 'Unit Commitment (3-gen)', 'Garver (1963)',
         '3-generator unit commitment: continuous dispatch + binary on/off',
         [[1, 0, 0, 50, 0, 0], [0, 1, 0, 0, 50, 0], [0, 0, 1, 0, 0, 50],
          [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 1, 0, 0, 0],
          [0, 1, 0, 0, 1, 0], [0, 0, 0, 1, 0, 1]],
         [30., 25., 20., 1., 1., 1.],
         ['C', 'C', 'C', 'I', 'I', 'I'])
    r = np.random.default_rng(1111)
    x7m = np.zeros(12)
    x7m[:6] = r.uniform(1., 5., 6).round(1)
    x7m[6:] = r.integers(0, 2, 6).astype(float)
    _add('MIP07', 'MIP', 'Vehicle Routing (CVRP)', 'Dantzig & Ramser (1959)',
         '4-customer CVRP: continuous loads + binary routes',
         r.uniform(0.5, 4.0, (10, 12)).round(1), x7m, ['C'] * 6 + ['I'] * 6)
    r = np.random.default_rng(1212)
    x8m = np.zeros(14)
    x8m[:8] = r.uniform(2., 8., 8).round(1)
    x8m[8:] = r.integers(0, 2, 6).astype(float)
    _add('MIP08', 'MIP', 'Supply Chain Design (14)', 'Geoffrion & Graves (1974)',
         '14-var supply chain: continuous flows + binary facility decisions',
         r.uniform(1.0, 5.0, (10, 14)).round(1), x8m, ['C'] * 8 + ['I'] * 6)
    r = np.random.default_rng(1313)
    x9m = np.zeros(15)
    x9m[:7] = r.uniform(1., 5., 7).round(1)
    x9m[7:] = r.integers(0, 2, 8).astype(float)
    _add('MIP09', 'MIP', 'Project Selection (15)', 'Lorie & Savage (1955)',
         '15-var project selection: continuous effort + binary project decisions',
         r.uniform(1.0, 6.0, (12, 15)).round(1), x9m, ['C'] * 7 + ['I'] * 8)
    r = np.random.default_rng(1414)
    x10m = np.zeros(20)
    x10m[:10] = r.uniform(1., 8., 10).round(1)
    x10m[10:] = r.integers(0, 3, 10).astype(float)
    _add('MIP10', 'MIP', 'Large-Scale MIP (20)', 'Nemhauser & Wolsey (1988)',
         '20-var large MIP: 10 continuous + 10 integer, 15 constraints',
         r.uniform(1.0, 5.0, (15, 20)).round(1), x10m, ['C'] * 10 + ['I'] * 10)

    return problems


def get_large_problems():
    problems = []

    # Per-problem RNG so allowable ranges are realistic yet reproducible.
    _bnd_rng = np.random.default_rng(2024)
    _mask_ctr = {'k': 0}     # gives each problem a distinct missing-mask seed

    def _add(pid, ptype, name, ref, desc, A, x_hat, var_types, viz=False):
        A   = np.array(A,     dtype=np.float32)
        xh  = np.maximum(np.array(x_hat, dtype=np.float32), 0.0)
        usage = A @ xh
        usage = np.maximum(usage, 0.1)
        b0  = (1.40 * usage).astype(np.float32)

        # ── Realistic per-constraint allowable RHS range [b_lo, b_hi] ─────────
        # Each constraint is a resource with limits. A constraint may have:
        #   'both'  -> a lower AND an upper resource bound
        #   'upper' -> only a maximum capacity (lower bound is the 0 floor)
        #   'lower' -> only a minimum requirement (upper is open / +inf)
        # All bounds are >= 0 (resources are never negative). The lower bound is
        # allowed to sit BELOW current usage A*x_hat, so the model can tighten a
        # constraint toward its real usage if that is what makes x_hat optimal.
        # x_hat feasibility is enforced separately (recovered b >= A*x_hat).
        m = A.shape[0]
        BIG = np.float32(1e9)   # stand-in for an open (+inf) upper bound

        b_lo = np.zeros(m, np.float32)
        b_hi = np.full(m, BIG, np.float32)
        btype = []
        for k in range(m):
            t = _bnd_rng.choice(['both', 'upper', 'lower'], p=[0.5, 0.3, 0.2])
            btype.append(t)
            u = float(usage[k])
            if t in ('both', 'lower'):
                # minimum resource level: somewhere between 50% and 95% of usage
                lo = _bnd_rng.uniform(0.50, 0.95) * u
                b_lo[k] = max(0.0, lo)
            if t in ('both', 'upper'):
                # maximum resource cap: 15% to 60% above usage
                hi = _bnd_rng.uniform(1.15, 1.60) * u
                b_hi[k] = hi
            # guard against a degenerate empty range
            if b_hi[k] <= b_lo[k]:
                b_hi[k] = b_lo[k] + 0.20 * max(u, 1.0)

        b_lo = b_lo.astype(np.float32)
        b_hi = b_hi.astype(np.float32)

        # ── NEW (v5): per-problem missing-coefficient mask + per-entry ranges ─
        _mask_ctr['k'] += 1
        miss_info = make_missing_mask(A, seed=5000 + _mask_ctr['k'])

        problems.append(dict(
            id=pid, type=ptype, name=name, reference=ref, description=desc,
            A=A, x_hat=xh, var_types=var_types, b0=b0,
            b_lo=b_lo, b_hi=b_hi, bound_type=btype,
            missing_info=miss_info,
            n_vars=A.shape[1], n_cons=A.shape[0], is_2d_viz=viz))

    # ─── Sparse non-negative A generator ─────────────────────────────────
    def _make_sparse_A(rng, M, N, density, val_lo=0.5, val_hi=3.0,
                       min_row_nz=5, min_col_nz=3):
        """Non-negative sparse A (M,N) at the given density; guarantees each row
        has >= min_row_nz and each column >= min_col_nz nonzeros so the LP is
        well posed."""
        A    = rng.uniform(val_lo, val_hi, (M, N)).astype(np.float32)
        mask = rng.random((M, N)) < density
        for i in range(M):
            if mask[i].sum() < min_row_nz:
                idx = rng.choice(N, min_row_nz, replace=False)
                mask[i, idx] = True
        for j in range(N):
            if mask[:, j].sum() < min_col_nz:
                idx = rng.choice(M, min_col_nz, replace=False)
                mask[idx, j] = True
        return (A * mask).astype(np.float32)

    # ═══════════════════════════════════════════════════════════════════════
    # LP PROBLEMS  (100, 500, 1000 variables)
    # ═══════════════════════════════════════════════════════════════════════
    r = np.random.default_rng(1001)
    N, M = 100, 100
    A_lp1 = _make_sparse_A(r, M, N, density=0.25, min_row_nz=8, min_col_nz=5)
    xh_lp1 = r.uniform(1.0, 5.0, N).astype(np.float32)
    _add('LP01', 'LP',
         'Dantzig Multi-Resource Allocation LP (100x100)',
         'Dantzig (1963)',
         '100-variable 100-constraint large-scale resource allocation LP '
         '(Dantzig 1963 benchmark class; density 25%)',
         A_lp1, xh_lp1, ['C'] * N)

    r = np.random.default_rng(1002)
    N, M = 500, 500
    A_lp2 = _make_sparse_A(r, M, N, density=0.10, min_row_nz=8, min_col_nz=5)
    xh_lp2 = r.uniform(0.5, 3.0, N).astype(np.float32)
    _add('LP02', 'LP',
         'Netlib CYCLE-style Large Transportation LP (500x500)',
         'Gay (1985) - Netlib LP Test Suite',
         '500-variable 500-constraint large-scale transportation LP '
         '(Netlib CYCLE / STOCFOR benchmark class; density 10%)',
         A_lp2, xh_lp2, ['C'] * N)

    r = np.random.default_rng(1003)
    N, M = 1000, 1000
    A_lp3 = _make_sparse_A(r, M, N, density=0.05, min_row_nz=8, min_col_nz=5)
    xh_lp3 = r.uniform(0.5, 2.0, N).astype(np.float32)
    _add('LP03', 'LP',
         'Netlib GREENBEA Production Planning LP (1000x1000)',
         'Gay (1985) - Netlib LP Test Suite',
         '1000-variable 1000-constraint large-scale production planning LP '
         '(Netlib GREENBEA / PILOT benchmark class; density 5%)',
         A_lp3, xh_lp3, ['C'] * N)

    # ═══════════════════════════════════════════════════════════════════════
    # IP PROBLEMS  (100, 500, 1000 binary variables)
    # ═══════════════════════════════════════════════════════════════════════
    r = np.random.default_rng(2001)
    N, M = 100, 50
    A_ip1 = (r.random((M, N)) < 0.30).astype(np.float32)
    for i in range(M):
        if A_ip1[i].sum() < 5:
            A_ip1[i, r.choice(N, 5, replace=False)] = 1.0
    for j in range(N):
        if A_ip1[:, j].sum() < 2:
            A_ip1[r.choice(M, 2, replace=False), j] = 1.0
    xh_ip1 = np.zeros(N, dtype=np.float32)
    xh_ip1[r.choice(N, N // 3, replace=False)] = 1.0
    _add('IP01', 'IP',
         'MIPLIB SC105 Set Covering (100 vars x 50 cons)',
         'Balas & Ho (1980) - MIPLIB SC series',
         '100-binary-variable 50-constraint set covering IP '
         '(MIPLIB SC105 benchmark class; binary A matrix)',
         A_ip1, xh_ip1, ['I'] * N)

    r = np.random.default_rng(2002)
    N, M = 500, 200
    A_ip2 = (r.random((M, N)) < 0.15).astype(np.float32)
    for i in range(M):
        if A_ip2[i].sum() < 6:
            A_ip2[i, r.choice(N, 6, replace=False)] = 1.0
    for j in range(N):
        if A_ip2[:, j].sum() < 2:
            A_ip2[r.choice(M, 2, replace=False), j] = 1.0
    xh_ip2 = np.zeros(N, dtype=np.float32)
    xh_ip2[r.choice(N, N // 4, replace=False)] = 1.0
    _add('IP02', 'IP',
         'MIPLIB p0548 p-Median Location (500 vars x 200 cons)',
         'ReVelle & Swain (1970) - MIPLIB p0548',
         '500-binary-variable 200-constraint p-median facility location IP '
         '(MIPLIB p0548 benchmark class; 15% density)',
         A_ip2, xh_ip2, ['I'] * N)

    r = np.random.default_rng(2003)
    N, M = 1000, 300
    A_ip3 = (r.random((M, N)) < 0.08).astype(np.float32)
    A_ip3 = A_ip3 * r.uniform(0.5, 2.0, (M, N)).astype(np.float32)
    for i in range(M):
        if (A_ip3[i] > 0).sum() < 6:
            A_ip3[i, r.choice(N, 6, replace=False)] = r.uniform(0.5, 2.0, 6).astype(np.float32)
    for j in range(N):
        if (A_ip3[:, j] > 0).sum() < 2:
            A_ip3[r.choice(M, 2, replace=False), j] = float(r.uniform(0.5, 2.0))
    A_ip3 = A_ip3.astype(np.float32)
    xh_ip3 = np.zeros(N, dtype=np.float32)
    xh_ip3[r.choice(N, N // 4, replace=False)] = 1.0
    _add('IP03', 'IP',
         'MIPLIB misc07 Binary Packing BP1000 (1000 vars x 300 cons)',
         'Martello & Toth (1990) - MIPLIB misc07',
         '1000-binary-variable 300-constraint binary packing IP '
         '(MIPLIB misc07 benchmark class; 8% density)',
         A_ip3, xh_ip3, ['I'] * N)

    # ═══════════════════════════════════════════════════════════════════════
    # MIP PROBLEMS  (100, 500, 1000 variables; half continuous, half integer)
    # ═══════════════════════════════════════════════════════════════════════
    r = np.random.default_rng(3001)
    n_c, n_i, M = 50, 50, 50
    N = n_c + n_i
    A_m1 = _make_sparse_A(r, M, N, density=0.30, min_row_nz=6, min_col_nz=3)
    xh_m1 = np.zeros(N, dtype=np.float32)
    xh_m1[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m1[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP01', 'MIP',
         'Fixed-Charge Network Flow MIP (100 vars x 50 cons)',
         'Balinski (1961)',
         '100-variable 50-constraint fixed-charge network MIP '
         '(50 continuous flows + 50 integer setup variables; 30% density)',
         A_m1, xh_m1, ['C'] * n_c + ['I'] * n_i)

    r = np.random.default_rng(3002)
    n_c, n_i, M = 250, 250, 200
    N = n_c + n_i
    A_m2 = _make_sparse_A(r, M, N, density=0.12, min_row_nz=8, min_col_nz=4)
    xh_m2 = np.zeros(N, dtype=np.float32)
    xh_m2[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m2[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP02', 'MIP',
         'Multi-Period Lot Sizing MIP (500 vars x 200 cons)',
         'Wagner & Whitin (1958) - extended large-scale',
         '500-variable 200-constraint large-scale lot sizing MIP '
         '(250 continuous + 250 integer; 12% density)',
         A_m2, xh_m2, ['C'] * n_c + ['I'] * n_i)

    r = np.random.default_rng(3003)
    n_c, n_i, M = 500, 500, 400
    N = n_c + n_i
    A_m3 = _make_sparse_A(r, M, N, density=0.06, min_row_nz=8, min_col_nz=4)
    xh_m3 = np.zeros(N, dtype=np.float32)
    xh_m3[:n_c] = r.uniform(1.0, 5.0, n_c).astype(np.float32)
    xh_m3[n_c:] = r.integers(0, 3, n_i).astype(np.float32)
    _add('MIP03', 'MIP',
         'Supply Chain Design MIP (1000 vars x 400 cons)',
         'Geoffrion & Graves (1974) - extended large-scale',
         '1000-variable 400-constraint large-scale supply chain design MIP '
         '(500 continuous + 500 integer; 6% density)',
         A_m3, xh_m3, ['C'] * n_c + ['I'] * n_i)

    return problems
