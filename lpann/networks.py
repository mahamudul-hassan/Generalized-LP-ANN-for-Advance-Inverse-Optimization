"""Neural network definitions (Flax): ObjectiveNet, ConstraintNet,
ConstraintMatrixNet."""
from __future__ import annotations

import jax.numpy as jnp
import flax.linen as nn

from .config import C_MIN, C_MAX


class ObjectiveNet(nn.Module):
    n_vars: int
    hidden: int = 64

    @nn.compact
    def __call__(self, ctx):
        x = nn.relu(nn.Dense(self.hidden)(ctx))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return C_MIN + (C_MAX - C_MIN) * nn.sigmoid(nn.Dense(self.n_vars)(x))


class ConstraintNet(nn.Module):
    n_con: int
    hidden: int = 64

    @nn.compact
    def __call__(self, ctx):
        x = nn.relu(nn.Dense(self.hidden)(ctx))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.sigmoid(nn.Dense(self.n_con)(x))


class ConstraintMatrixNet(nn.Module):
    """NEW (v5). Emits one scalar in (0,1) per MISSING coefficient of A.
    The caller maps each scalar into that entry's box [a_lo, a_hi]."""
    n_missing: int
    hidden: int = 64

    @nn.compact
    def __call__(self, ctx):
        x = nn.relu(nn.Dense(self.hidden)(ctx))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.sigmoid(nn.Dense(self.n_missing)(x))
