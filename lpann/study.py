"""End-to-end study orchestrator.

run_study(cfg) runs the whole pipeline for a RunConfig: generate the
benchmark suite, sweep the three variants over every instance, save CSVs and
formulation files, print the per-class summary, and (optionally) render the
plots. The three studies in the paper are reproduced by passing SMALL_EXACT,
SMALL_LP_RELAX, or LARGE.
"""
from __future__ import annotations

import time

from .config import (RunConfig, VARIANTS, VARIANT_SUFFIX, VARIANT_SHORT,
                     OBJ_TOL, apply_plot_style)
from .solvers import configure_solver
from .benchmarks import get_small_problems, get_large_problems
from .runner import run_all
from .io_results import save_all_csvs, print_class_analysis
from .formulations import save_formulations_txt


def _get_problems(cfg):
    if cfg.scale == "large":
        return get_large_problems()
    return get_small_problems()


def run_study(cfg: RunConfig = None, make_plots: bool = True):
    """Run the full inverse-optimization study described by ``cfg``.

    Parameters
    ----------
    cfg : RunConfig
        Study configuration (defaults to the small exact study).
    make_plots : bool
        If True, also generate the 2D / convergence / analysis figures.

    Returns
    -------
    (df, records, problems)
    """
    if cfg is None:
        cfg = RunConfig()

    apply_plot_style()
    cfg.make_dirs()

    # Select the forward-solver backend for this study.
    use_sparse = (cfg.scale == "large")
    configure_solver(lp_relax=cfg.lp_relax, use_sparse=use_sparse)

    print("\n" + "=" * 72)
    print("  LP-ANN INVERSE OPTIMISATION -- THREE-VARIANT STUDY")
    print(f"  study = {cfg.name} | scale = {cfg.scale} | lp_relax = {cfg.lp_relax}")
    print("  V1 no-bound known A | V2 bound b known A | V3 bound b missing A")
    print(f"  OBJ_TOL = {OBJ_TOL}  |  gap% = 100x|Delta|/max(|c^Tx^|,1)  [0%=optimal]")
    print("=" * 72)

    print("\n[1] Generating benchmark problems ...")
    problems = _get_problems(cfg)
    for pt in ("LP", "IP", "MIP"):
        n = sum(1 for p in problems if p["type"] == pt)
        print(f"    {pt}: {n} problems")

    n_prob = len(problems)
    print(f"\n[2] Running experiments ({n_prob} x 3 = {n_prob * 3} runs) ...")
    t0 = time.time()
    records = run_all(
        problems, verbose=True,
        p1=cfg.p1, p2=cfg.p2, p3=cfg.p3,
        sc=cfg.sc, sb=cfg.sb, pat=cfg.pat,
        p3_cmnet=(cfg.p3_cmnet if cfg.p3_cmnet is not None else 300),
        sA=(cfg.sA if cfg.sA is not None else 50),
        budget_s=cfg.budget_s,
    )
    print(f"\n    Total elapsed: {time.time() - t0:.0f}s")

    print("\n[3] Saving CSV results ...")
    df = save_all_csvs(records, savedir=cfg.csv_dir)

    print("\n[3b] Saving mathematical formulations (TXT + CSV, all 3 variants) ...")
    for meth in VARIANTS:
        save_formulations_txt(problems, records, savedir=cfg.txt_dir,
                              method=meth, suffix=VARIANT_SUFFIX[meth])

    print("\n[4] Per-class summary")
    print_class_analysis(df)

    if make_plots:
        _make_plots(cfg, problems, records, df)

    print("\n" + "=" * 72)
    print(f"  ALL OUTPUTS SAVED under {cfg.out_root}/")
    print("    csv/    raw + summary results")
    print("    txt/    per-variant formulations (initial + learned)")
    print("    plots/  figures (if generated)")
    print("=" * 72 + "\n")
    return df, records, problems


def _make_plots(cfg, problems, records, df):
    # Imported lazily so a headless numeric run never needs matplotlib/scipy.
    from .plots import (plot_2d_lp, plot_2d_ip, plot_2d_mip,
                        plot_convergence, make_all_analysis_plots)

    print("\n[5] Generating 2D feasible-region + convergence plots ...")
    for meth in VARIANTS:
        suf = VARIANT_SUFFIX[meth]
        rec_dict = {r["problem_id"]: r for r in records if r["method"] == meth}
        for prob in [p for p in problems if p.get("is_2d_viz")]:
            pid = prob["id"]
            r = rec_dict.get(pid)
            if r is None or r.get("full_result") is None:
                continue
            fr = r["full_result"]
            if prob["type"] == "LP":
                plot_2d_lp(prob, fr, savedir=cfg.plots_dir, suffix=suf)
            elif prob["type"] == "IP":
                plot_2d_ip(prob, fr, savedir=cfg.plots_dir, suffix=suf)
            elif prob["type"] == "MIP":
                plot_2d_mip(prob, fr, savedir=cfg.plots_dir, suffix=suf)
            if fr.get("history"):
                plot_convergence(pid, prob["name"], fr["history"],
                                 savedir=cfg.plots_dir, suffix=suf)

    print("\n[6] Generating per-class analysis plots ...")
    make_all_analysis_plots(df, savedir=cfg.plots_dir)
