"""Loss functions for the objective, right-hand-side, and missing-A
recovery, plus the A-reconstruction helper."""
from __future__ import annotations

import jax
import jax.numpy as jnp

# Compatibility shim: some JAX builds expose relu only under jax.nn.
if not hasattr(jnp, 'relu'):
    jnp.relu = jax.nn.relu


def loss_c_fn(params_c, model_c, ctx, x_hat_n, x_opt_n, N):
    c = model_c.apply(params_c, ctx)
    return (c @ (x_hat_n - x_opt_n)) ** 2 / (N * N)


def loss_b_fn(params_b, model_b, ctx, A_n, x_hat_n, Axhat_n, slack0_n, x_opt_n):
    s    = model_b.apply(params_b, ctx)
    Ax_n = A_n @ x_opt_n
    mask = (Ax_n > Axhat_n).astype(jnp.float32)
    return (s ** 2 * slack0_n ** 2 * mask).sum()


def feas_loss_fn(params_b, model_b, ctx, A_n, x_hat_n, Axhat_n, slack0_n):
    s   = model_b.apply(params_b, ctx)
    b_n = Axhat_n + s * slack0_n
    return jnp.relu(A_n @ x_hat_n - b_n).sum()


def loss_b_box_fn(params_b, model_b, ctx, A_n, x_opt_n, b_lo_n, width_n, Axhat_n):
    """Box version: RHS lives in [b_lo, b_hi]; push it down to exclude
    competitors x_opt that beat x_hat, weighted by how far each row can move."""
    s    = model_b.apply(params_b, ctx)
    Ax_n = A_n @ x_opt_n
    mask = (Ax_n > Axhat_n).astype(jnp.float32)
    return (s ** 2 * width_n ** 2 * mask).sum()


def feas_loss_box_fn(params_b, model_b, ctx, A_n, x_hat_n, b_lo_n, width_n):
    """Box version of the feasibility penalty: b = b_lo + s*(b_hi-b_lo)."""
    s   = model_b.apply(params_b, ctx)
    b_n = b_lo_n + s * width_n
    return jnp.relu(A_n @ x_hat_n - b_n).sum()


# ── NEW (v5): losses that depend on the RECONSTRUCTED constraint matrix ───────
# A_hat_n = known entries + recovered missing entries (all normalised), so the
# gradient flows into ConstraintMatrixNet h_psi.

def reconstruct_A_n(params_A, model_A, ctx, A_known_n,
                    miss_rows, miss_cols, a_lo_n, a_width_n):
    """Rebuild the normalised matrix with the net's recovered missing entries."""
    s = model_A.apply(params_A, ctx)                 # (n_missing,) in (0,1)
    a_vals_n = a_lo_n + s * a_width_n                 # map into each box
    return A_known_n.at[miss_rows, miss_cols].set(a_vals_n)


def loss_A_box_fn(params_A, model_A, ctx, A_known_n, miss_rows, miss_cols,
                  a_lo_n, a_width_n, x_opt_n, x_hat_n, b_lo_n, width_b_n, s_b):
    """ConstraintMatrixNet objective (Phase 3 / Phase 4):
    push the recovered A so the competitor x_opt becomes infeasible under the
    current RHS, while x_hat stays feasible. Mirrors the RHS box loss."""
    A_hat_n = reconstruct_A_n(params_A, model_A, ctx, A_known_n,
                              miss_rows, miss_cols, a_lo_n, a_width_n)
    b_n = b_lo_n + s_b * width_b_n                    # recovered RHS (b frozen)
    violation_opt = jnp.relu(A_hat_n @ x_opt_n - b_n)   # competitor -> cut
    keep_feasible = jnp.relu(A_hat_n @ x_hat_n - b_n)   # x_hat must stay feasible
    return -violation_opt.sum() + 50.0 * keep_feasible.sum()


def feas_loss_A_box_fn(params_A, model_A, ctx, A_known_n, miss_rows, miss_cols,
                       a_lo_n, a_width_n, x_hat_n, b_lo_n, width_b_n, s_b):
    """Pure feasibility for the A-net: keep x_hat feasible under (A_hat, b)."""
    A_hat_n = reconstruct_A_n(params_A, model_A, ctx, A_known_n,
                              miss_rows, miss_cols, a_lo_n, a_width_n)
    b_n = b_lo_n + s_b * width_b_n
    return jnp.relu(A_hat_n @ x_hat_n - b_n).sum()
