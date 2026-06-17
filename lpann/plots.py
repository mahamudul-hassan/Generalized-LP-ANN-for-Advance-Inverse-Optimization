"""All figure generation: 2D feasible-region plots, convergence curves,
and the per-class analysis plots. Plots are optional for reproducing the
numeric results and are saved at 300 dpi."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
try:
    from scipy.spatial import ConvexHull
except Exception:
    ConvexHull = None

from .config import (PAL, PTYPES, VARIANTS, VARIANT_COLOR, VARIANT_MARKER,
                     VARIANT_SHORT)
from .solve import solve_mip


def _feasible_verts_2d(A, b, x_max=25):
    A2 = np.vstack([A, [[-1, 0], [0, -1]]])
    b2 = np.concatenate([b, [0., 0.]])
    verts = []
    for i in range(len(b2)):
        for j in range(i + 1, len(b2)):
            try:
                x = np.linalg.solve(A2[[i, j]], b2[[i, j]])
                if (x >= -1e-6).all() and (A2 @ x <= b2 + 1e-6).all():
                    verts.append(np.clip(x, 0, x_max))
            except np.linalg.LinAlgError:
                pass
    if len(verts) < 3:
        return None
    verts = np.array(verts)
    try:
        hull = ConvexHull(verts)
        return verts[hull.vertices]
    except Exception:
        return verts


def _obj_contours(ax, c, xlim, ylim, n=6, alpha=0.35):
    x1g, x2g = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    Z = c[0] * x1g + c[1] * x2g
    ax.contour(x1g, x2g, Z, levels=n, colors=PAL['obj'],
               linewidths=0.7, alpha=alpha, linestyles='--')


def _add_polygon(ax, verts, facecolor, edgecolor, alpha=0.45, lw=2.0, zorder=2):
    if verts is None or len(verts) < 3:
        return
    try:
        hull = ConvexHull(verts)
        poly = plt.Polygon(verts[hull.vertices], closed=True,
                           facecolor=facecolor, edgecolor=edgecolor,
                           alpha=alpha, linewidth=lw, zorder=zorder)
        ax.add_patch(poly)
    except Exception:
        pass


def _draw_constraint_lines(ax, A, b, xlim, ylim, color, ls='-'):
    x1v = np.linspace(0, xlim[1] * 1.1, 300)
    for k, (row, rhs) in enumerate(zip(A, b)):
        a1, a2 = row[0], row[1]
        lbl = f'C{k+1}: {a1:.1f}*x1+{a2:.1f}*x2<={rhs:.1f}'
        if a2 > 1e-6:
            x2v  = (rhs - a1 * x1v) / a2
            mask = (x2v >= -0.1) & (x2v <= ylim[1] * 1.1)
            ax.plot(x1v[mask], x2v[mask], color=color,
                    linewidth=1.4, linestyle=ls, alpha=0.85,
                    label=lbl, zorder=3)
        elif a1 > 1e-6:
            ax.axvline(rhs / a1, color=color, linewidth=1.4,
                       linestyle=ls, alpha=0.85, label=lbl, zorder=3)


def plot_2d_lp(prob, our_res, savedir='plots', suffix=''):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    # For the missing-A variant the learned panel uses the RECONSTRUCTED matrix
    # A_hat; the other variants have no A_hat, so the true A is used for both.
    A_lrn = np.asarray(our_res.get('A_hat', A), dtype=np.float32)
    x1m = max(float(b0.max() / max(A[:, 0].max(), 1e-3)) * 1.2,
              float(xh[0]) * 2.5)
    x2m = max(float(b0.max() / max(A[:, 1].max(), 1e-3)) * 1.2,
              float(xh[1]) * 2.5)
    xlim = (0, x1m);  ylim = (0, x2m)

    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    xo_lrn  = solve_mip(cs, A_lrn, bs, prob['var_types'])
    txt_init, txt_lrn = _math_panel_lp(prob, b0, cs, bs, A_init=A, A_lrn=A_lrn,
                                       show_missing=('A_hat' in our_res))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.suptitle(
        f'LP Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'b_0 (initial, loose) --> b* (learned, tight)',
        fontsize=13, fontweight='bold')

    for ax, A_use, b_use, title, fill, edge, ls, xo_show, txt in zip(
            axes, [A, A_lrn], [b0, bs],
            ['Initial Region (b_0 = 1.4*A*x_hat)',
             'Learned Region (b*)'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            ['--', '-'],
            [xo_init, xo_lrn],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A_use, b_use)
        _add_polygon(ax, verts, fill, edge)
        _draw_constraint_lines(ax, A_use, b_use, xlim, ylim, edge, ls)
        _obj_contours(ax, cs, xlim, ylim)

        ax.scatter(*xh, s=220, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=0.8,
                   label='x_hat (target)')
        if xo_show is not None and not np.allclose(xo_show, xh, atol=0.5):
            ax.scatter(*xo_show[:2], s=120, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor)')

        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)
        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_xlabel('x1', fontsize=12);  ax.set_ylabel('x2', fontsize=12)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.legend(fontsize=8.0, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_lp_{prob["id"]}{suffix}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_lp_{prob['id']}{suffix}")


def plot_2d_ip(prob, our_res, savedir='plots', suffix=''):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    A_lrn = np.asarray(our_res.get('A_hat', A), dtype=np.float32)
    x1m = int(max(float(b0.max() / max(A[:, 0].max(), 1e-3)) * 1.3,
                  float(xh[0]) + 5))
    x2m = int(max(float(b0.max() / max(A[:, 1].max(), 1e-3)) * 1.3,
                  float(xh[1]) + 5))
    xlim = (0, x1m);  ylim = (0, x2m)
    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    txt_init, txt_lrn = _math_panel_ip(prob, b0, cs, bs, A_init=A, A_lrn=A_lrn,
                                       show_missing=('A_hat' in our_res))

    def _int_pts(A_use, b_use):
        pts = []
        for x1 in range(x1m + 1):
            for x2 in range(x2m + 1):
                xv = np.array([x1, x2], np.float32)
                if (A_use @ xv <= b_use + 1e-6).all():
                    pts.append([x1, x2])
        return np.array(pts) if pts else np.empty((0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.suptitle(
        f'IP Integer Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'b_0 (initial) --> b* (learned)',
        fontsize=13, fontweight='bold')

    for ax, A_use, b_use, title, fill, edge, is_init, txt in zip(
            axes, [A, A_lrn], [b0, bs],
            ['Initial (b_0): feasible integer points',
             'Learned (b*): tightened region'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            [True, False],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A_use, b_use)
        _add_polygon(ax, verts, fill, edge, alpha=0.20)

        pts = _int_pts(A_use, b_use)
        if pts.shape[0] > 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=65, c=fill,
                       edgecolors=edge, linewidths=0.9, zorder=5,
                       label='Feasible integer points', alpha=0.85)

        _obj_contours(ax, cs, xlim, ylim)
        ax.scatter(*xh, s=220, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=0.8,
                   label='x_hat (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init, xh, atol=0.5):
            xo_r = _round_integer_vars(xo_init, prob['var_types'])
            ax.scatter(*xo_r[:2], s=130, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor, b_0)')

        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)
        ax.set_xlim(-0.5, x1m + 0.5);  ax.set_ylim(-0.5, x2m + 0.5)
        ax.set_xlabel('x1 (integer)', fontsize=12)
        ax.set_ylabel('x2 (integer)', fontsize=12)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.set_xticks(range(x1m + 1));  ax.set_yticks(range(x2m + 1))
        ax.legend(fontsize=8.0, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_ip_{prob["id"]}{suffix}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_ip_{prob['id']}{suffix}")


def plot_2d_mip(prob, our_res, savedir='plots', suffix=''):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    A_lrn = np.asarray(our_res.get('A_hat', A), dtype=np.float32)
    x1m = max(float(b0[0] / max(A[:, 0].max(), 1e-3)) * 1.4,
              float(xh[0]) + 5)
    x2m = int(max(float(b0[0] / max(A[:, 1].max(), 1e-3)) * 1.1,
                  float(xh[1]) + 4))
    xlim   = (0, x1m);  ylim = (-0.5, x2m + 0.5)
    x2_vals = list(range(x2m + 1))
    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    txt_init, txt_lrn = _math_panel_mip(prob, b0, cs, bs, A_init=A, A_lrn=A_lrn,
                                       show_missing=('A_hat' in our_res))

    def _mip_strips(A_use, b_use):
        slices = {}
        for x2 in x2_vals:
            lo = 0.0;  hi = x1m;  ok = True
            for j in range(len(b_use)):
                rhs = b_use[j] - A_use[j, 1] * x2
                if A_use[j, 0] > 1e-8:
                    hi = min(hi, rhs / A_use[j, 0])
                elif A_use[j, 0] < -1e-8:
                    if rhs / A_use[j, 0] > x1m:
                        ok = False;  break
                elif rhs < -1e-8:
                    ok = False;  break
            if ok and hi >= lo:
                slices[x2] = (lo, min(hi, x1m))
        return slices

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.suptitle(
        f'MIP Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'x1: continuous, x2: integer  |  '
        'Light shade = LP relaxation,  Strips = MIP feasible set  |  '
        'b_0 --> b*',
        fontsize=12, fontweight='bold')

    for ax, A_use, b_use, title, fill_mip, edge_mip, fill_lp, is_init, txt in zip(
            axes, [A, A_lrn], [b0, bs],
            ['Initial (b_0): LP relax + MIP strips',
             'Learned (b*): tightened LP + MIP'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            [PAL['lp_relax'], '#FDEBD0'],
            [True, False],
            [txt_init, txt_lrn]):

        lp_verts = _feasible_verts_2d(A_use, b_use)
        _add_polygon(ax, lp_verts, fill_lp, edge_mip,
                     alpha=0.25, lw=1.2, zorder=1)

        slices = _mip_strips(A_use, b_use)
        for x2, (lo, hi) in slices.items():
            ax.add_patch(plt.Rectangle(
                (lo, x2 - 0.30), hi - lo, 0.60,
                facecolor=fill_mip, edgecolor=edge_mip,
                alpha=0.62, linewidth=1.3, zorder=3))
            ax.plot([lo, hi], [x2, x2], color=edge_mip,
                    linewidth=2.2, alpha=0.92, zorder=4)

        _draw_constraint_lines(ax, A_use, b_use, xlim, ylim, edge_mip,
                               ls='--' if is_init else '-')
        _obj_contours(ax, cs, xlim, ylim, n=7)

        ax.scatter(xh[0], xh[1], s=220, c=PAL['xhat'], marker='*',
                   zorder=10, edgecolors='white', linewidths=0.8,
                   label='x_hat (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init, xh, atol=0.5):
            xo_r = _round_integer_vars(xo_init, prob['var_types'])
            ax.scatter(xo_r[0], xo_r[1], s=130, c=PAL['xopt'],
                       marker='D', zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor, b_0)')

        lp_patch  = mpatches.Patch(facecolor=fill_lp,  edgecolor=edge_mip,
                                    alpha=0.55, label='LP relax. region')
        mip_patch = mpatches.Patch(facecolor=fill_mip, edgecolor=edge_mip,
                                    alpha=0.75, label='MIP feasible strips')
        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)

        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_xlabel('x1 (continuous)', fontsize=12)
        ax.set_ylabel('x2 (integer)',     fontsize=12)
        ax.set_yticks(x2_vals)
        ax.set_title(title, fontsize=11.5, pad=6)
        handles, labels = ax.get_legend_handles_labels()
        handles += [lp_patch, mip_patch]
        labels  += ['LP relax. region', 'MIP feasible strips']
        ax.legend(handles, labels, fontsize=7.5, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_mip_{prob["id"]}{suffix}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_mip_{prob['id']}{suffix}")


# ==============================================================================


def plot_convergence(prob_id, prob_name, history, savedir='plots', suffix=''):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f'Training Convergence -- {prob_name} ({prob_id})',
                 fontsize=13, fontweight='bold')

    ax = axes[0]
    lc = history.get('phase1_loss_c', [])
    if lc:
        ax.semilogy(range(1, len(lc) + 1), lc, color=PAL['v1'],
                    linewidth=1.8, label='L_c')
    ax.set_xlabel('Gradient Step');  ax.set_ylabel('L_c (log scale)')
    ax.set_title('Phase 1: ObjectiveNet Loss', fontsize=11)
    ax.legend(fontsize=9);  ax.set_facecolor('#F8F9FA')

    ax = axes[1]
    lb = history.get('phase2_loss_b', [])
    if lb:
        ax.semilogy(range(1, len(lb) + 1), lb, color=PAL['con_lrn'],
                    linewidth=1.8, label='L_b')
    ax.set_xlabel('Gradient Step');  ax.set_ylabel('L_b (log scale)')
    ax.set_title('Phase 2: ConstraintNet Loss', fontsize=11)
    ax.legend(fontsize=9);  ax.set_facecolor('#F8F9FA')

    ax  = axes[2]
    # Bounded / no-bound variants log Phase-3 gap; the missing-A variant logs
    # its joint phase under phase4_*. Fall back so all three variants plot here.
    g3  = history.get('phase3_gap', [])      or history.get('phase4_gap', [])
    gp3 = history.get('phase3_gap_pct', [])  or history.get('phase4_gap_pct', [])
    r3  = history.get('phase3_round', [])    or history.get('phase4_round', [])
    phase_lbl = 'Phase 3' if history.get('phase3_gap') else 'Phase 4 (Joint)'
    if g3 and r3:
        ax2 = ax.twinx()
        l1, = ax.plot(r3, g3, color=PAL['xhat'], linewidth=1.8,
                      marker='o', markersize=4, label='Gap Delta (abs)')
        l2, = ax2.plot(r3, gp3, color=PAL['v2'], linewidth=1.4,
                       linestyle='-.', marker='s', markersize=3, label='Gap%')
        ax.axhline(OBJ_TOL, color='gray', linewidth=1.0,
                   linestyle='--', alpha=0.7, label=f'eps={OBJ_TOL}')
        ax.set_xlabel(f'{phase_lbl} Round')
        ax.set_ylabel('|c^T x^ - c^T x*| (abs)')
        ax2.set_ylabel('Gap% = 100x|Delta|/max(|c^T x^|,1)', color=PAL['v2'])
        ax.set_title(f'{phase_lbl}: Optimality Gap', fontsize=11)
        ax.legend([l1], [l1.get_label()], fontsize=8.5, loc='upper right')
        ax2.legend([l2], [l2.get_label()], fontsize=8.0, loc='lower right')
    ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/convergence_{prob_id}{suffix}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: convergence_{prob_id}{suffix}")


# ==============================================================================


# (LP / IP / MIP), so the paper can show how the method behaves as the inverse
# problem gets harder: no-bound known A -> bounded b known A -> bounded b +
# missing A. No external baselines.

def _bold_ticks(ax):
    """Make x/y tick labels bold and clearly sized."""
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')


def _variant_handles():
    """Legend handles for the three variants in canonical order."""
    return [mpatches.Patch(facecolor=VARIANT_COLOR[m], edgecolor='black',
                           linewidth=1.0, label=VARIANT_SHORT[m])
            for m in VARIANTS]


def _gp_clip(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 100.0
    if np.isnan(f) or np.isinf(f):
        return 100.0
    return min(f, 100.0)


def plot_gap_by_class(df, savedir='plots'):
    """One panel per problem class. Within a panel, grouped bars give each
    variant's gap% on every problem of that class. Shows per-problem behaviour
    of all three variants, class by class."""
    fig, axes = plt.subplots(len(PTYPES), 1, figsize=(13, 12))
    if len(PTYPES) == 1:
        axes = [axes]
    w = 0.8 / len(VARIANTS)

    for ax, pt in zip(axes, PTYPES):
        pids = sorted(df[df['problem_type'] == pt]['problem_id'].unique())
        x = np.arange(len(pids))
        for mi, meth in enumerate(VARIANTS):
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)] \
                    .set_index('problem_id')
            vals = [_gp_clip(sub.loc[p, 'gap_pct']) if p in sub.index else 100.0
                    for p in pids]
            ax.bar(x + mi * w, vals, width=w, label=VARIANT_SHORT[meth],
                   color=VARIANT_COLOR[meth], edgecolor='black', linewidth=0.8,
                   alpha=0.9, zorder=3)
        ax.set_yscale('symlog', linthresh=0.001)
        ax.axhline(0, color='green', linewidth=1.2, linestyle='--', alpha=0.8)
        ax.set_xticks(x + w * (len(VARIANTS) - 1) / 2.0)
        ax.set_xticklabels(pids, rotation=45, ha='right', fontweight='bold')
        ax.set_ylabel('Gap%  (symlog)', fontweight='bold')
        ax.set_title(f'{pt} problems  —  optimality gap% per problem & variant',
                     fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#F8F9FA')
        _bold_ticks(ax)
        if ax is axes[0]:
            leg = ax.legend(loc='upper right', framealpha=0.95, ncol=1)
            for t in leg.get_texts():
                t.set_fontweight('bold')

    fig.suptitle('Optimality Gap% by Problem Class and Variant  '
                 '[0% = x_hat is optimal]', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/gap_by_class.{ext}', dpi=300)
    plt.close();  print("  Saved: gap_by_class")


def plot_class_summary(df, savedir='plots'):
    """Two panels: (a) optimality rate per class & variant, (b) mean gap% per
    class & variant. The headline per-class comparison figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(PTYPES))
    w = 0.8 / len(VARIANTS)

    for mi, meth in enumerate(VARIANTS):
        rates, means = [], []
        for pt in PTYPES:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            opt = pd.to_numeric(sub['optimal'], errors='coerce').fillna(False)
            rates.append(100.0 * opt.mean() if len(sub) else 0.0)
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)]
            means.append(float(gps.mean()) if len(gps) else 100.0)
        bars = ax1.bar(x + mi * w, rates, width=w, label=VARIANT_SHORT[meth],
                       color=VARIANT_COLOR[meth], edgecolor='black',
                       linewidth=1.0, alpha=0.9, zorder=3)
        for xp, r in zip(x + mi * w, rates):
            ax1.text(xp, r + 1.5, f'{r:.0f}', ha='center', va='bottom',
                     fontsize=10, fontweight='bold', color=VARIANT_COLOR[meth])
        ax2.bar(x + mi * w, means, width=w, label=VARIANT_SHORT[meth],
                color=VARIANT_COLOR[meth], edgecolor='black',
                linewidth=1.0, alpha=0.9, zorder=3)

    ax1.set_xticks(x + w * (len(VARIANTS) - 1) / 2.0)
    ax1.set_xticklabels(PTYPES, fontweight='bold')
    ax1.set_ylim(0, 118)
    ax1.set_ylabel('Optimality Rate (%)', fontweight='bold')
    ax1.set_title('(a) Optimality Rate by Class  (gap < eps)', fontweight='bold')
    ax1.axhline(100, color='gray', linewidth=1.0, linestyle='--', alpha=0.6)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_facecolor('#F8F9FA')
    _bold_ticks(ax1)
    leg1 = ax1.legend(loc='lower right', framealpha=0.95)
    for t in leg1.get_texts():
        t.set_fontweight('bold')

    ax2.set_xticks(x + w * (len(VARIANTS) - 1) / 2.0)
    ax2.set_xticklabels(PTYPES, fontweight='bold')
    ax2.set_ylabel('Mean Gap%  (symlog, 0% = optimal)', fontweight='bold')
    ax2.set_yscale('symlog', linthresh=0.001)
    ax2.set_title('(b) Mean Gap% by Class', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_facecolor('#F8F9FA')
    _bold_ticks(ax2)
    leg2 = ax2.legend(loc='upper left', framealpha=0.95)
    for t in leg2.get_texts():
        t.set_fontweight('bold')

    fig.suptitle('Per-Class Performance of the Three LP-ANN Variants',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/class_summary.{ext}', dpi=300)
    plt.close();  print("  Saved: class_summary")


def plot_gap_distribution(df, savedir='plots'):
    """Box + jittered points of gap% for each class x variant, so the spread
    (not just the mean) is visible."""
    fig, axes = plt.subplots(1, len(PTYPES), figsize=(15, 5.5), sharey=True)
    if len(PTYPES) == 1:
        axes = [axes]
    rng = np.random.default_rng(0)

    for ax, pt in zip(axes, PTYPES):
        data, cols = [], []
        for meth in VARIANTS:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)].clip(upper=100.0).tolist()
            data.append(gps if gps else [0.0])
            cols.append(VARIANT_COLOR[meth])
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color='black', linewidth=2.2),
                        whiskerprops=dict(linewidth=1.4),
                        capprops=dict(linewidth=1.4))
        for patch, c in zip(bp['boxes'], cols):
            patch.set(facecolor=c, alpha=0.55, edgecolor='black', linewidth=1.2)
        # jittered raw points
        for i, (vals, c) in enumerate(zip(data, cols), start=1):
            xj = rng.normal(i, 0.05, size=len(vals))
            ax.scatter(xj, vals, s=28, color=c, edgecolors='black',
                       linewidths=0.5, alpha=0.9, zorder=4)
        ax.set_yscale('symlog', linthresh=0.001)
        ax.axhline(0, color='green', linewidth=1.1, linestyle='--', alpha=0.7)
        ax.set_xticks(range(1, len(VARIANTS) + 1))
        ax.set_xticklabels(['V1', 'V2', 'V3'], fontweight='bold')
        ax.set_title(f'{pt}', fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#F8F9FA')
        _bold_ticks(ax)
        if ax is axes[0]:
            ax.set_ylabel('Gap%  (symlog)', fontweight='bold')

    handles = _variant_handles()
    leg = fig.legend(handles=handles, loc='upper center', ncol=3,
                     framealpha=0.95, bbox_to_anchor=(0.5, 0.99))
    for t in leg.get_texts():
        t.set_fontweight('bold')
    fig.suptitle('Gap% Distribution by Class and Variant',
                 fontsize=16, fontweight='bold', y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/gap_distribution.{ext}', dpi=300, bbox_inches='tight')
    plt.close();  print("  Saved: gap_distribution")


def plot_time_by_class(df, savedir='plots'):
    """Wall-clock time vs problem size (N x M), one panel per class, three
    variants overlaid. Shows scalability per class."""
    fig, axes = plt.subplots(1, len(PTYPES), figsize=(15, 5), sharey=True)
    if len(PTYPES) == 1:
        axes = [axes]
    for ax, pt in zip(axes, PTYPES):
        for meth in VARIANTS:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            if not len(sub):
                continue
            size = pd.to_numeric(sub['n_vars'], errors='coerce') * \
                   pd.to_numeric(sub['n_cons'], errors='coerce')
            tt = pd.to_numeric(sub['solve_time_s'], errors='coerce').clip(upper=1200)
            order = np.argsort(size.values)
            ax.plot(size.values[order], tt.values[order],
                    color=VARIANT_COLOR[meth], marker=VARIANT_MARKER[meth],
                    markersize=8, linewidth=2.0, alpha=0.9,
                    markeredgecolor='black', markeredgewidth=0.6,
                    label=VARIANT_SHORT[meth])
        ax.set_xlabel('Problem Size  (N x M)', fontweight='bold')
        ax.set_title(f'{pt}', fontweight='bold')
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_facecolor('#F8F9FA')
        _bold_ticks(ax)
        if ax is axes[0]:
            ax.set_ylabel('Wall-Clock Time (s)', fontweight='bold')
            leg = ax.legend(loc='upper left', framealpha=0.95)
            for t in leg.get_texts():
                t.set_fontweight('bold')
    fig.suptitle('Scalability: Solve Time vs Problem Size, by Class',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/time_by_class.{ext}', dpi=300)
    plt.close();  print("  Saved: time_by_class")


def plot_recovery_v3(df, savedir='plots'):
    """V3-only: mean A-recovery MAE and masked fraction per class, since only
    the missing-A variant recovers constraint-matrix coefficients."""
    meth = 'LP-ANN+CMNet (bound b, missing A)'
    sub_all = df[df['method'] == meth]
    if not len(sub_all):
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    x = np.arange(len(PTYPES))

    maes, mfs = [], []
    for pt in PTYPES:
        sub = sub_all[sub_all['problem_type'] == pt]
        mae = pd.to_numeric(sub['A_recovery_mae'], errors='coerce').dropna()
        mf  = pd.to_numeric(sub['missing_frac'], errors='coerce').dropna()
        maes.append(float(mae.mean()) if len(mae) else 0.0)
        mfs.append(100.0 * float(mf.mean()) if len(mf) else 0.0)

    ax1.bar(x, maes, width=0.6, color=PAL['v3'], edgecolor='black',
            linewidth=1.0, alpha=0.9, zorder=3)
    for xp, v in zip(x, maes):
        ax1.text(xp, v, f'{v:.3f}', ha='center', va='bottom',
                 fontsize=11, fontweight='bold')
    ax1.set_xticks(x);  ax1.set_xticklabels(PTYPES, fontweight='bold')
    ax1.set_ylabel('Mean |A_hat - A_true| on missing entries', fontweight='bold')
    ax1.set_title('(a) Constraint-Matrix Recovery Error (V3)', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_facecolor('#F8F9FA');  _bold_ticks(ax1)

    ax2.bar(x, mfs, width=0.6, color=PAL['v3'], edgecolor='black',
            linewidth=1.0, alpha=0.7, hatch='//', zorder=3)
    for xp, v in zip(x, mfs):
        ax2.text(xp, v, f'{v:.1f}%', ha='center', va='bottom',
                 fontsize=11, fontweight='bold')
    ax2.set_xticks(x);  ax2.set_xticklabels(PTYPES, fontweight='bold')
    ax2.set_ylabel('Mean Masked Fraction of A (%)', fontweight='bold')
    ax2.set_title('(b) Fraction of A Missing (V3)', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_facecolor('#F8F9FA');  _bold_ticks(ax2)

    fig.suptitle('Variant 3: Constraint-Matrix Recovery by Class',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/recovery_v3_by_class.{ext}', dpi=300)
    plt.close();  print("  Saved: recovery_v3_by_class")


def make_all_analysis_plots(df, savedir='plots'):
    plot_class_summary(df, savedir)
    plot_gap_by_class(df, savedir)
    plot_gap_distribution(df, savedir)
    plot_time_by_class(df, savedir)
    plot_recovery_v3(df, savedir)


# ==============================================================================
