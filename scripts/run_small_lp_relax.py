#!/usr/bin/env python
"""Reproduce the small-scale study with the LP-RELAXED forward solver.

Same 30 instances x 3 variants, but every forward problem is solved as its
LP relaxation (much faster). Outputs land in outputs/small_lp_relax/.
"""
from lpann import run_study, SMALL_LP_RELAX

if __name__ == "__main__":
    run_study(SMALL_LP_RELAX)
