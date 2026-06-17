#!/usr/bin/env python
"""Reproduce the small-scale study with the EXACT MIP forward solver.

30 instances (10 LP, 10 IP, 10 MIP) x 3 variants. Integer variables are
solved to integer optimality. Outputs land in outputs/small_exact/.
"""
from lpann import run_study, SMALL_EXACT

if __name__ == "__main__":
    run_study(SMALL_EXACT)
