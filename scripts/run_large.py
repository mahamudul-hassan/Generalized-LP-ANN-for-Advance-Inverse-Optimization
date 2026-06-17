#!/usr/bin/env python
"""Reproduce the large-scale study (LP-relaxed, sparse passModel backend).

9 large instances (100/500/1000 variables across LP, IP, MIP) x 3 variants.
Outputs land in outputs/large/.
"""
from lpann import run_study, LARGE

if __name__ == "__main__":
    run_study(LARGE)
