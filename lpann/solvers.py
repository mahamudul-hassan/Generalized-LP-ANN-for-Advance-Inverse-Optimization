"""The three inverse-optimization solver variants.

InverseMIPJAXNoBound   - Variant 1 (unknown c, unknown b, known A)
InverseMIPJAX          - Variant 2 (adds per-constraint RHS bounds)
InverseMIPMissingA     - Variant 3 (adds ConstraintMatrixNet for missing A)
"""
from __future__ import annotations

import time, copy
import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, lax, value_and_grad
import optax

from .config import KEY, C_MIN, C_MAX, OBJ_TOL, FEAS_TOL, SOLVER_TL, PROBLEM_BUDGET_S
from .networks import ObjectiveNet, ConstraintNet, ConstraintMatrixNet
from .losses import (loss_c_fn, loss_b_fn, feas_loss_fn, loss_b_box_fn,
                     feas_loss_box_fn, reconstruct_A_n, loss_A_box_fn,
                     feas_loss_A_box_fn)
from .solve import (solve_mip, solve_mip_sparse, compute_gap, compute_gap_pct,
                    is_optimal, _budget_exceeded, _round_integer_vars, _eval_obj)


# --- Forward-solver dispatch ---------------------------------------------------
# The runner calls configure_solver() once to pick the backend and LP-relaxation
# mode for the whole study. Every solver class routes its forward solves through
# _forward_solve, so the same class code serves the small (dense, exact or
# relaxed) and large (sparse, relaxed) studies without modification.
_LP_RELAX = False
_USE_SPARSE = False


def configure_solver(lp_relax=False, use_sparse=False):
    """Select the forward-solver backend for the current study."""
    global _LP_RELAX, _USE_SPARSE
    _LP_RELAX = bool(lp_relax)
    _USE_SPARSE = bool(use_sparse)


def _forward_solve(c, A, b, var_types, tl):
    if _USE_SPARSE:
        return solve_mip_sparse(c, A, b, var_types, tl)
    return solve_mip(c, A, b, var_types, tl, lp_relax=_LP_RELAX)


class InverseMIPJAXNoBound:
    def __init__(self, A, b0, x_hat, var_types,
                 lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                 scan_chunk=50, hidden=64, verbose=False, seed=None):
        self.verbose    = verbose
        self.var_types  = var_types
        self.scan_chunk = scan_chunk
        self._grad_clip = grad_clip
        self._lr_p3     = lr_p3

        slack0 = b0 - A @ x_hat
        if float(np.maximum(-slack0, 0).max()) > 1e-4:
            raise ValueError("x_hat violates b0.")

        self.A_np     = A.astype(np.float32)
        self.b0_np    = b0.astype(np.float32)
        self.x_hat_np = x_hat.astype(np.float32)
        self.N        = A.shape[1]
        self.M        = A.shape[0]

        self.x_scale = max(float(x_hat.max()), 1e-3)
        self.b_scale = max(float((A @ x_hat).max()), 1e-3)

        x_hat_n  = (x_hat     / self.x_scale).astype(np.float32)
        Axhat_n  = ((A@x_hat) / self.b_scale).astype(np.float32)
        slack0_n = (slack0    / self.b_scale).astype(np.float32)
        A_n      = (A * self.x_scale / self.b_scale).astype(np.float32)

        self.x_hat_n  = jnp.array(x_hat_n)
        self.Axhat_n  = jnp.array(Axhat_n)
        self.slack0_n = jnp.array(slack0_n)
        self.A_n      = jnp.array(A_n)
        self.ctx      = self.x_hat_n

        global KEY
        self.model_c  = ObjectiveNet(self.N, hidden)
        self.model_b  = ConstraintNet(self.M, hidden)
        # Per-solver deterministic key when a seed is given (keeps each method
        # independent of run order); otherwise fall back to the global KEY.
        if seed is not None:
            k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
        else:
            KEY, k1, k2 = jax.random.split(KEY, 3)
        self.params_c = self.model_c.init(k1, self.ctx)
        self.params_b = self.model_b.init(k2, self.ctx)

        self.best_gap      = float('inf')
        self.best_params_c = copy.deepcopy(self.params_c)
        self.best_params_b = copy.deepcopy(self.params_b)

        self.history = {'phase1_loss_c': [], 'phase2_loss_b': [],
                        'phase3_gap': [], 'phase3_gap_pct': [],
                        'phase3_round': []}

        self._init_optimisers(lr, lr_p3)
        self._build_compiled()

    def _make_tx(self, lr_val):
        return optax.chain(
            optax.clip_by_global_norm(self._grad_clip),
            optax.adam(lr_val))

    def _init_optimisers(self, lr, lr_p3):
        self.tx_c   = self._make_tx(lr)
        self.tx_b   = self._make_tx(lr)
        self.tx_c3  = self._make_tx(lr_p3)
        self.tx_b3  = self._make_tx(lr_p3)
        self.opt_c  = self.tx_c.init(self.params_c)
        self.opt_b  = self.tx_b.init(self.params_b)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def _build_compiled(self):
        mc, mb      = self.model_c, self.model_b
        ctx         = self.ctx
        xhn         = self.x_hat_n
        An          = self.A_n
        Axhn        = self.Axhat_n
        s0n         = self.slack0_n
        N           = self.N
        tx_c        = self.tx_c
        tx_b        = self.tx_b
        tx_c3_local = self.tx_c3
        tx_b3_local = self.tx_b3

        @jit
        def scan_c(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def scan_b(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_b_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n, x_opt_n)
            u, o2 = tx_b.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def jc(p, o, x_opt_n):
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jb(p, o, x_opt_n):
            loss, g = value_and_grad(loss_b_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n, x_opt_n)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jbf(p, o):
            loss, g = value_and_grad(feas_loss_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        self._scan_c = scan_c
        self._scan_b = scan_b
        self._jc     = jc
        self._jb     = jb
        self._jbf    = jbf

    def _c_np(self):
        return np.array(self.model_c.apply(self.params_c, self.ctx))

    def _b_raw_np(self):
        s = self.model_b.apply(self.params_b, self.ctx)
        return np.array((self.Axhat_n + s * self.slack0_n) * self.b_scale)

    def _solve(self, c, b, tl=SOLVER_TL):
        return _forward_solve(c, self.A_np, b, self.var_types, tl)

    def _to_norm(self, x_raw):
        return jnp.array((x_raw / self.x_scale).astype(np.float32))

    def _prefetch(self, c_np, b_np, n):
        sols = []
        last = np.zeros(self.N, np.float32)
        for i in range(n):
            if i % 20 == 0 and i > 0:
                c_np = self._c_np()
            sol = self._solve(c_np, b_np, tl=3)
            if sol is not None:
                last = (sol / self.x_scale).astype(np.float32)
            sols.append(last.copy())
        return jnp.array(np.stack(sols))

    def _try_update_best(self):
        c  = self._c_np()
        b  = self._b_raw_np()
        xo = self._solve(c, b, tl=3)
        if xo is None:
            return float('nan')
        fv  = float(np.maximum(self.A_np @ self.x_hat_np - b, 0).max())
        gap = compute_gap(c, self.x_hat_np, xo, self.var_types)
        if fv < FEAS_TOL and gap < self.best_gap:
            self.best_gap      = gap
            self.best_params_c = copy.deepcopy(self.params_c)
            self.best_params_b = copy.deepcopy(self.params_b)
        return gap

    def _run_scan(self, phase, xops_n):
        T     = xops_n.shape[0]
        chunk = min(self.scan_chunk, T)
        for i in range(T // chunk):
            xs = xops_n[i * chunk:(i + 1) * chunk]
            if phase == 'c':
                (self.params_c, self.opt_c), losses = lax.scan(
                    self._scan_c, (self.params_c, self.opt_c), xs)
                self.history['phase1_loss_c'].extend([float(losses[-1])] * chunk)
            else:
                (self.params_b, self.opt_b), losses = lax.scan(
                    self._scan_b, (self.params_b, self.opt_b), xs)
                self.history['phase2_loss_b'].extend([float(losses[-1])] * chunk)
        self._try_update_best()

    def train_phase1(self, n_steps=200):
        xops_n = self._prefetch(self._c_np(), self.b0_np, n_steps)
        self._run_scan('c', xops_n)
        self.c_locked = self._c_np()

    def train_phase2(self, n_steps=200):
        if not hasattr(self, 'c_locked'):
            self.c_locked = self._c_np()
        xops_n = self._prefetch(self.c_locked, self.b0_np, n_steps)
        self._run_scan('b', xops_n)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def train_phase3(self, max_rounds=45, steps_c=12, steps_b=12, patience=8):
        p3_best_gap = float('inf')
        p3_params_c = copy.deepcopy(self.params_c)
        p3_params_b = copy.deepcopy(self.params_b)
        no_improve  = 0
        current_lr  = self._lr_p3

        for rnd in range(max_rounds):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                self._try_update_best()
                break
            c_np = self._c_np()
            b_np = self._b_raw_np()
            xo   = self._solve(c_np, b_np)
            gap  = compute_gap(c_np, self.x_hat_np, xo, self.var_types)
            gp   = compute_gap_pct(c_np, self.x_hat_np, xo, self.var_types)

            self.history['phase3_gap'].append(min(gap, 9999))
            self.history['phase3_gap_pct'].append(min(gp, 100))
            self.history['phase3_round'].append(rnd + 1)

            if self.verbose:
                obj_h = _eval_obj(c_np, self.x_hat_np, self.var_types)
                print(f"    P3 round {rnd+1:3d}  obj(x^)={obj_h:.4f}"
                      f"  gap={gap:.6f}  gap%={gp:.6f}%  best={self.best_gap:.6f}")

            if is_optimal(self.x_hat_np, xo, c_np, self.A_np, b_np, self.var_types):
                self._try_update_best()
                break

            if not np.isinf(gap) and gap < p3_best_gap - 1e-5:
                p3_best_gap = gap
                p3_params_c = copy.deepcopy(self.params_c)
                p3_params_b = copy.deepcopy(self.params_b)
                no_improve  = 0
                self._try_update_best()
            else:
                no_improve += 1

            if no_improve >= patience:
                self.params_c = copy.deepcopy(p3_params_c)
                self.params_b = copy.deepcopy(p3_params_b)
                current_lr   /= 2.0
                if current_lr < 1e-7:
                    break
                self.tx_c3  = self._make_tx(current_lr)
                self.tx_b3  = self._make_tx(current_lr)
                self.opt_c3 = self.tx_c3.init(self.params_c)
                self.opt_b3 = self.tx_b3.init(self.params_b)
                self._build_compiled()
                no_improve = 0

            b_frz = self._b_raw_np()
            for _ in range(steps_c):
                xo2 = self._solve(self._c_np(), b_frz, tl=2)
                if xo2 is not None:
                    self.params_c, self.opt_c3, _ = self._jc(
                        self.params_c, self.opt_c3, self._to_norm(xo2))

            c_frz = self._c_np()
            for _ in range(steps_b):
                xo2 = self._solve(c_frz, self._b_raw_np(), tl=2)
                if xo2 is None:
                    self.params_b, self.opt_b3, _ = self._jbf(
                        self.params_b, self.opt_b3)
                else:
                    self.params_b, self.opt_b3, _ = self._jb(
                        self.params_b, self.opt_b3, self._to_norm(xo2))

    def fit(self, p1=200, p2=200, p3_rounds=45,
            steps_c=12, steps_b=12, patience=8, budget_s=None):
        t0 = time.time()
        self.deadline = (t0 + budget_s) if budget_s else None
        self.train_phase1(p1)
        self.train_phase2(p2)
        self.train_phase3(p3_rounds, steps_c, steps_b, patience)
        elapsed = time.time() - t0

        self.params_c = copy.deepcopy(self.best_params_c)
        self.params_b = copy.deepcopy(self.best_params_b)

        c_f = self._c_np()
        b_f = self._b_raw_np()
        xo  = self._solve(c_f, b_f)
        gap = compute_gap(c_f, self.x_hat_np, xo, self.var_types)
        gp  = compute_gap_pct(c_f, self.x_hat_np, xo, self.var_types)
        opt = is_optimal(self.x_hat_np, xo, c_f, self.A_np, b_f, self.var_types)

        return {
            'c': c_f, 'b': b_f, 'b0': self.b0_np, 'x_opt': xo,
            'gap': gap, 'gap_pct': gp, 'optimal': opt,
            'obj_xhat': _eval_obj(c_f, self.x_hat_np, self.var_types),
            'obj_xopt': _eval_obj(c_f, xo, self.var_types) if xo is not None else float('nan'),
            'time': elapsed, 'best_gap': self.best_gap,
            'history': self.history,
            'recovers_c': True, 'recovers_b': True,
            'failure_reason': None,
        }


class InverseMIPJAX:
    def __init__(self, A, b0, x_hat, var_types,
                 b_lo=None, b_hi=None,
                 lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                 scan_chunk=50, hidden=64, verbose=False, seed=None):
        self.verbose    = verbose
        self.var_types  = var_types
        self.scan_chunk = scan_chunk
        self._grad_clip = grad_clip
        self._lr_p3     = lr_p3

        Axhat = A @ x_hat

        # ── Allowable RHS box [b_lo, b_hi] per constraint ────────────────────
        # If no bounds are passed, fall back to the legacy 40%-slack band
        # [A*x_hat, b0] so behaviour is unchanged.
        if b_lo is None:
            b_lo = Axhat.astype(np.float32)
        if b_hi is None:
            b_hi = b0.astype(np.float32)
        b_lo = np.asarray(b_lo, np.float32).copy()
        b_hi = np.asarray(b_hi, np.float32).copy()

        # Resources are never negative.
        b_lo = np.maximum(b_lo, 0.0).astype(np.float32)

        # The recovered b must keep x_hat feasible (b >= A*x_hat) AND respect the
        # resource floor (b >= b_lo). Both are lower limits, so the effective
        # lower edge of the search box is their max. Going below A*x_hat is never
        # useful (it makes x_hat infeasible, which the inverse problem forbids),
        # so we never search there.
        eff_lo = np.maximum(b_lo, Axhat).astype(np.float32)

        # Upper edge:
        #     upper = max(b_hi, ...) with open (+inf) bounds capped at b0 so the
        #     sigmoid maps onto a finite band. Open-upper constraints keep only a
        #     real lower limit, so capping the realizable upper changes nothing
        #     that can be violated.
        OPEN = 1e8
        eff_hi = b_hi.copy()
        open_mask = eff_hi >= OPEN
        eff_hi[open_mask] = np.maximum(b0, 1.40 * Axhat)[open_mask]
        eff_hi = np.maximum(eff_hi, eff_lo + 1e-3 * np.maximum(Axhat, 1.0)).astype(np.float32)

        if float(np.maximum(b_lo - b_hi, 0).max()) > 1e-4:
            raise ValueError("b_lo exceeds b_hi for some constraint.")

        # slack0 keeps its old meaning (b0 - A*x_hat) for legacy weighting.
        slack0 = b0 - Axhat

        self.A_np      = A.astype(np.float32)
        self.b0_np     = b0.astype(np.float32)
        self.b_lo_np   = b_lo
        self.b_hi_np   = b_hi          # true bounds (may contain +inf sentinel)
        self.eff_lo_np = eff_lo        # effective lower edge (>= A*x_hat)
        self.eff_hi_np = eff_hi        # finite realizable upper edge
        self.x_hat_np  = x_hat.astype(np.float32)
        self.N         = A.shape[1]
        self.M         = A.shape[0]

        self.x_scale = max(float(x_hat.max()), 1e-3)
        self.b_scale = max(float(Axhat.max()), 1e-3)

        x_hat_n  = (x_hat     / self.x_scale).astype(np.float32)
        Axhat_n  = (Axhat     / self.b_scale).astype(np.float32)
        slack0_n = (slack0    / self.b_scale).astype(np.float32)
        A_n      = (A * self.x_scale / self.b_scale).astype(np.float32)
        # Normalised box edges and width for the constraint-net mapping.
        b_lo_n   = (eff_lo / self.b_scale).astype(np.float32)
        b_hi_n   = (eff_hi / self.b_scale).astype(np.float32)
        width_n  = (b_hi_n - b_lo_n).astype(np.float32)

        self.x_hat_n  = jnp.array(x_hat_n)
        self.Axhat_n  = jnp.array(Axhat_n)
        self.slack0_n = jnp.array(slack0_n)
        self.A_n      = jnp.array(A_n)
        self.b_lo_n   = jnp.array(b_lo_n)
        self.b_hi_n   = jnp.array(b_hi_n)
        self.width_n  = jnp.array(width_n)
        self.ctx      = self.x_hat_n

        global KEY
        self.model_c  = ObjectiveNet(self.N, hidden)
        self.model_b  = ConstraintNet(self.M, hidden)
        # Per-solver deterministic key when a seed is given (keeps each method
        # independent of run order); otherwise fall back to the global KEY.
        if seed is not None:
            k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
        else:
            KEY, k1, k2 = jax.random.split(KEY, 3)
        self.params_c = self.model_c.init(k1, self.ctx)
        self.params_b = self.model_b.init(k2, self.ctx)

        self.best_gap      = float('inf')
        self.best_params_c = copy.deepcopy(self.params_c)
        self.best_params_b = copy.deepcopy(self.params_b)

        self.history = {'phase1_loss_c': [], 'phase2_loss_b': [],
                        'phase3_gap': [], 'phase3_gap_pct': [],
                        'phase3_round': []}

        self._init_optimisers(lr, lr_p3)
        self._build_compiled()

    def _make_tx(self, lr_val):
        return optax.chain(
            optax.clip_by_global_norm(self._grad_clip),
            optax.adam(lr_val))

    def _init_optimisers(self, lr, lr_p3):
        self.tx_c   = self._make_tx(lr)
        self.tx_b   = self._make_tx(lr)
        self.tx_c3  = self._make_tx(lr_p3)
        self.tx_b3  = self._make_tx(lr_p3)
        self.opt_c  = self.tx_c.init(self.params_c)
        self.opt_b  = self.tx_b.init(self.params_b)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def _build_compiled(self):
        mc, mb      = self.model_c, self.model_b
        ctx         = self.ctx
        xhn         = self.x_hat_n
        An          = self.A_n
        Axhn        = self.Axhat_n
        s0n         = self.slack0_n
        b_lon       = self.b_lo_n
        wn          = self.width_n
        N           = self.N
        tx_c        = self.tx_c
        tx_b        = self.tx_b
        tx_c3_local = self.tx_c3
        tx_b3_local = self.tx_b3

        @jit
        def scan_c(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def scan_b(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_b_box_fn)(
                p, mb, ctx, An, x_opt_n, b_lon, wn, Axhn)
            u, o2 = tx_b.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def jc(p, o, x_opt_n):
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jb(p, o, x_opt_n):
            loss, g = value_and_grad(loss_b_box_fn)(
                p, mb, ctx, An, x_opt_n, b_lon, wn, Axhn)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jbf(p, o):
            loss, g = value_and_grad(feas_loss_box_fn)(
                p, mb, ctx, An, xhn, b_lon, wn)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        self._scan_c = scan_c
        self._scan_b = scan_b
        self._jc     = jc
        self._jb     = jb
        self._jbf    = jbf

    def _c_np(self):
        return np.array(self.model_c.apply(self.params_c, self.ctx))

    def _b_raw_np(self):
        s = self.model_b.apply(self.params_b, self.ctx)
        b_n = self.b_lo_n + s * self.width_n
        return np.array(b_n * self.b_scale)

    def _solve(self, c, b, tl=SOLVER_TL):
        return _forward_solve(c, self.A_np, b, self.var_types, tl)

    def _to_norm(self, x_raw):
        return jnp.array((x_raw / self.x_scale).astype(np.float32))

    def _prefetch(self, c_np, b_np, n):
        sols = []
        last = np.zeros(self.N, np.float32)
        for i in range(n):
            if i % 20 == 0 and i > 0:
                c_np = self._c_np()
            sol = self._solve(c_np, b_np, tl=3)
            if sol is not None:
                last = (sol / self.x_scale).astype(np.float32)
            sols.append(last.copy())
        return jnp.array(np.stack(sols))

    def _try_update_best(self):
        c  = self._c_np()
        b  = self._b_raw_np()
        xo = self._solve(c, b, tl=3)
        if xo is None:
            return float('nan')
        fv  = float(np.maximum(self.A_np @ self.x_hat_np - b, 0).max())
        gap = compute_gap(c, self.x_hat_np, xo, self.var_types)
        if fv < FEAS_TOL and gap < self.best_gap:
            self.best_gap      = gap
            self.best_params_c = copy.deepcopy(self.params_c)
            self.best_params_b = copy.deepcopy(self.params_b)
        return gap

    def _run_scan(self, phase, xops_n):
        T     = xops_n.shape[0]
        chunk = min(self.scan_chunk, T)
        for i in range(T // chunk):
            xs = xops_n[i * chunk:(i + 1) * chunk]
            if phase == 'c':
                (self.params_c, self.opt_c), losses = lax.scan(
                    self._scan_c, (self.params_c, self.opt_c), xs)
                self.history['phase1_loss_c'].extend([float(losses[-1])] * chunk)
            else:
                (self.params_b, self.opt_b), losses = lax.scan(
                    self._scan_b, (self.params_b, self.opt_b), xs)
                self.history['phase2_loss_b'].extend([float(losses[-1])] * chunk)
        self._try_update_best()

    def train_phase1(self, n_steps=200):
        # Seed competitors at the loosest realizable RHS (b_hi), the widest
        # feasible region the allowable box permits.
        xops_n = self._prefetch(self._c_np(), self.eff_hi_np, n_steps)
        self._run_scan('c', xops_n)
        self.c_locked = self._c_np()

    def train_phase2(self, n_steps=200):
        if not hasattr(self, 'c_locked'):
            self.c_locked = self._c_np()
        xops_n = self._prefetch(self.c_locked, self.eff_hi_np, n_steps)
        self._run_scan('b', xops_n)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def train_phase3(self, max_rounds=45, steps_c=12, steps_b=12, patience=8):
        p3_best_gap = float('inf')
        p3_params_c = copy.deepcopy(self.params_c)
        p3_params_b = copy.deepcopy(self.params_b)
        no_improve  = 0
        current_lr  = self._lr_p3

        for rnd in range(max_rounds):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                self._try_update_best()
                break
            c_np = self._c_np()
            b_np = self._b_raw_np()
            xo   = self._solve(c_np, b_np)
            gap  = compute_gap(c_np, self.x_hat_np, xo, self.var_types)
            gp   = compute_gap_pct(c_np, self.x_hat_np, xo, self.var_types)

            self.history['phase3_gap'].append(min(gap, 9999))
            self.history['phase3_gap_pct'].append(min(gp, 100))
            self.history['phase3_round'].append(rnd + 1)

            if self.verbose:
                obj_h = _eval_obj(c_np, self.x_hat_np, self.var_types)
                print(f"    P3 round {rnd+1:3d}  obj(x^)={obj_h:.4f}"
                      f"  gap={gap:.6f}  gap%={gp:.6f}%  best={self.best_gap:.6f}")

            if is_optimal(self.x_hat_np, xo, c_np, self.A_np, b_np, self.var_types):
                self._try_update_best()
                break

            if not np.isinf(gap) and gap < p3_best_gap - 1e-5:
                p3_best_gap = gap
                p3_params_c = copy.deepcopy(self.params_c)
                p3_params_b = copy.deepcopy(self.params_b)
                no_improve  = 0
                self._try_update_best()
            else:
                no_improve += 1

            if no_improve >= patience:
                self.params_c = copy.deepcopy(p3_params_c)
                self.params_b = copy.deepcopy(p3_params_b)
                current_lr   /= 2.0
                if current_lr < 1e-7:
                    break
                self.tx_c3  = self._make_tx(current_lr)
                self.tx_b3  = self._make_tx(current_lr)
                self.opt_c3 = self.tx_c3.init(self.params_c)
                self.opt_b3 = self.tx_b3.init(self.params_b)
                self._build_compiled()
                no_improve = 0

            b_frz = self._b_raw_np()
            for _ in range(steps_c):
                xo2 = self._solve(self._c_np(), b_frz, tl=2)
                if xo2 is not None:
                    self.params_c, self.opt_c3, _ = self._jc(
                        self.params_c, self.opt_c3, self._to_norm(xo2))

            c_frz = self._c_np()
            for _ in range(steps_b):
                xo2 = self._solve(c_frz, self._b_raw_np(), tl=2)
                if xo2 is None:
                    self.params_b, self.opt_b3, _ = self._jbf(
                        self.params_b, self.opt_b3)
                else:
                    self.params_b, self.opt_b3, _ = self._jb(
                        self.params_b, self.opt_b3, self._to_norm(xo2))

    def fit(self, p1=200, p2=200, p3_rounds=45,
            steps_c=12, steps_b=12, patience=8, budget_s=None):
        t0 = time.time()
        self.deadline = (t0 + budget_s) if budget_s else None
        self.train_phase1(p1)
        self.train_phase2(p2)
        self.train_phase3(p3_rounds, steps_c, steps_b, patience)
        elapsed = time.time() - t0

        self.params_c = copy.deepcopy(self.best_params_c)
        self.params_b = copy.deepcopy(self.best_params_b)

        c_f = self._c_np()
        b_f = self._b_raw_np()
        xo  = self._solve(c_f, b_f)
        gap = compute_gap(c_f, self.x_hat_np, xo, self.var_types)
        gp  = compute_gap_pct(c_f, self.x_hat_np, xo, self.var_types)
        opt = is_optimal(self.x_hat_np, xo, c_f, self.A_np, b_f, self.var_types)

        return {
            'c': c_f, 'b': b_f, 'b0': self.b0_np, 'x_opt': xo,
            'gap': gap, 'gap_pct': gp, 'optimal': opt,
            'obj_xhat': _eval_obj(c_f, self.x_hat_np, self.var_types),
            'obj_xopt': _eval_obj(c_f, xo, self.var_types) if xo is not None else float('nan'),
            'time': elapsed, 'best_gap': self.best_gap,
            'history': self.history,
            'recovers_c': True, 'recovers_b': True,
            'failure_reason': None,
        }


def make_missing_mask(A, seed, frac_lo=0.10, frac_hi=0.20):
    """Mark 10-20% of A's coefficients as MISSING and give each its own box.

    Only NONZERO positions are eligible (a structural 0 means the variable does
    not appear in that constraint). Each missing entry A[i,j] gets a box that
    contains its true value so recovery is well posed:
        'both'  -> a in [a_lo, a_hi]
        'upper' -> a in [0,    a_hi]   (lower edge is the 0 floor)
        'lower' -> a in [a_lo, +inf)   (upper open; sentinel 1e8)
    Returns: mask, a_true, a_lo, a_hi, btype, idx (list of (i,j))."""
    rng  = np.random.default_rng(seed)
    A    = np.asarray(A, np.float32)
    m, n = A.shape
    total = m * n
    OPEN = np.float32(1e8)

    target = int(round(rng.uniform(frac_lo, frac_hi) * total))
    target = max(1, min(target, total - 1))

    nz = np.argwhere(np.abs(A) > 1e-9)
    z  = np.argwhere(np.abs(A) <= 1e-9)
    rng.shuffle(nz)
    rng.shuffle(z)
    chosen = list(nz[:target])
    if len(chosen) < target:                     # sparse top-up
        chosen += list(z[:target - len(chosen)])
    chosen = chosen[:target]

    mask  = np.zeros((m, n), bool)
    a_lo  = np.zeros((m, n), np.float32)
    a_hi  = A.copy().astype(np.float32)          # known entries: box = true value
    btype = np.full((m, n), 'known', dtype=object)
    idx   = []
    for (i, j) in chosen:
        i, j = int(i), int(j)
        mask[i, j] = True
        idx.append((i, j))
        a_val = float(A[i, j])
        mag   = max(abs(a_val), 1.0)
        t = rng.choice(['both', 'upper', 'lower'], p=[0.5, 0.3, 0.2])
        btype[i, j] = t
        if t in ('both', 'lower'):
            a_lo[i, j] = max(0.0, a_val * rng.uniform(0.40, 0.90))
        else:
            a_lo[i, j] = 0.0
        if t in ('both', 'upper'):
            a_hi[i, j] = a_val * rng.uniform(1.10, 1.60) + 0.05 * mag
        else:
            a_hi[i, j] = OPEN
        if (a_hi[i, j] != OPEN) and (a_hi[i, j] <= a_lo[i, j]):
            a_hi[i, j] = a_lo[i, j] + 0.20 * mag

    return dict(mask=mask, a_true=A.copy(), a_lo=a_lo.astype(np.float32),
                a_hi=a_hi.astype(np.float32), btype=btype, idx=idx)


class InverseMIPMissingA:
    """Inverse optimisation with a partially-unknown constraint matrix.

    Recovers (c, b, A_missing) via three networks and four training phases.
    The reconstructed A_hat is rebuilt whenever it is needed for the forward
    solver, so b coupling, gaps and feasibility all use the current estimate
    of the matrix."""

    def __init__(self, A_partial_info, b0=None, x_hat=None, var_types=None,
                 b_lo=None, b_hi=None,
                 lr=3e-3, lr_p4=8e-4, grad_clip=1.0,
                 hidden=64, verbose=False, seed=None):
        # NOTE: b0 / b_lo / b_hi are accepted for call-compatibility with the
        # other solvers but are DELIBERATELY IGNORED here. Those values were
        # derived from the TRUE A (b0 = 1.4*A*x_hat), which is unavailable when
        # part of A is missing. This solver instead builds b0 and the RHS box
        # from the KNOWN part of A plus the per-entry boxes of the missing
        # coefficients (see "Estimated resource usage WITHOUT the true A").
        self.verbose    = verbose
        self.var_types  = var_types
        self._grad_clip = grad_clip
        self._lr_p4     = lr_p4
        self._seed      = seed

        info          = A_partial_info
        self.mask     = info['mask']
        self.A_true   = info['a_true'].astype(np.float32)
        self.a_lo_raw = info['a_lo'].astype(np.float32)
        self.a_hi_raw = info['a_hi'].astype(np.float32)
        self.idx      = info['idx']
        self.btype_A  = info['btype']

        self.M, self.N = self.A_true.shape
        x_hat = np.asarray(x_hat, np.float32)
        self.x_hat_np = x_hat
        OPEN = np.float32(1e8)

        # ── Known part of A (missing entries zeroed; the net fills them) ─────
        A_known = self.A_true.copy()
        A_known[self.mask] = 0.0
        self.A_known_np = A_known.astype(np.float32)

        # ── Effective per-entry box for the MISSING coefficients ────────────
        miss_rows = np.array([i for (i, j) in self.idx], np.int32)
        miss_cols = np.array([j for (i, j) in self.idx], np.int32)
        self.miss_rows = miss_rows
        self.miss_cols = miss_cols
        self.n_missing = len(self.idx)

        a_lo_m = self.a_lo_raw[miss_rows, miss_cols].astype(np.float32)
        a_hi_m = self.a_hi_raw[miss_rows, miss_cols].astype(np.float32)
        # Cap open-upper ('lower'-type) entries at a finite realizable value.
        # IMPORTANT: do NOT use the true coefficient here (it is unknown in real
        # life). Use the entry's own lower edge scaled up as a finite stand-in.
        open_up    = a_hi_m >= OPEN
        finite_cap = np.maximum(np.maximum(a_lo_m, 0.0) * 2.0 + 1.0,
                                a_lo_m + 1.0).astype(np.float32)
        a_hi_m = np.where(open_up, finite_cap, a_hi_m).astype(np.float32)
        a_hi_m = np.maximum(a_hi_m, a_lo_m + 1e-3)
        self.a_lo_m = a_lo_m
        self.a_hi_m = a_hi_m

        # ── Estimated resource usage WITHOUT the true A ──────────────────────
        # The true A is unknown in the missing positions, so A*x_hat cannot be
        # measured. What IS observable: the known entries, plus a per-entry box
        # for every missing entry. We therefore build a usage BAND from the
        # known part plus the missing entries evaluated at their box edges:
        #     usage_lo = A_known*x_hat + (missing at a_lo)*x_hat
        #     usage_hi = A_known*x_hat + (missing at a_hi)*x_hat
        #     usage_est= A_known*x_hat + (missing at box-midpoint)*x_hat
        # Since the missing coefficients and x_hat are >= 0, plugging a_lo gives
        # the smallest possible usage and a_hi the largest. usage_hi is the
        # worst-case resource consumption x_hat can incur, so seeding b0 from it
        # keeps x_hat feasible no matter where the true value lies in its box.
        xh = x_hat
        usage_known = self.A_known_np @ xh
        Amiss_lo = np.zeros((self.M, self.N), np.float32)
        Amiss_hi = np.zeros((self.M, self.N), np.float32)
        Amiss_lo[miss_rows, miss_cols] = a_lo_m
        Amiss_hi[miss_rows, miss_cols] = a_hi_m
        usage_lo  = usage_known + Amiss_lo @ xh
        usage_hi  = usage_known + Amiss_hi @ xh
        usage_est = 0.5 * (usage_lo + usage_hi)
        usage_lo  = np.maximum(usage_lo,  0.1).astype(np.float32)
        usage_hi  = np.maximum(usage_hi,  0.1).astype(np.float32)
        usage_est = np.maximum(usage_est, 0.1).astype(np.float32)

        # b0 = 40% slack above the WORST-CASE (upper) estimated usage. This is
        # the only b0 that is guaranteed to keep x_hat feasible without knowing
        # the true missing coefficients.
        self.b0_np = (1.40 * usage_hi).astype(np.float32)

        # ── RHS box [eff_lo, eff_hi], derived from the usage band ────────────
        # Lower edge: the worst-case usage (so the recovered b can never make
        # x_hat infeasible). Upper edge: 40% above worst-case usage, the same
        # loose ceiling InverseMIPJAX uses, but built from estimated (not true)
        # usage.
        eff_lo = usage_hi.copy()
        eff_hi = np.maximum(self.b0_np, 1.40 * usage_hi).astype(np.float32)
        eff_hi = np.maximum(eff_hi, eff_lo + 1e-3 * np.maximum(usage_hi, 1.0)).astype(np.float32)
        self.eff_lo_np = eff_lo
        self.eff_hi_np = eff_hi

        self.x_scale = max(float(x_hat.max()), 1e-3)
        self.b_scale = max(float(usage_hi.max()), 1e-3)

        # ── Normalised tensors ──────────────────────────────────────────────
        self.x_hat_n   = jnp.array((x_hat / self.x_scale).astype(np.float32))
        self.A_known_n = jnp.array((self.A_known_np * self.x_scale / self.b_scale).astype(np.float32))
        self.b_lo_n    = jnp.array((eff_lo / self.b_scale).astype(np.float32))
        self.b_hi_n    = jnp.array((eff_hi / self.b_scale).astype(np.float32))
        self.width_b_n = jnp.array(((eff_hi - eff_lo) / self.b_scale).astype(np.float32))
        self.a_lo_n    = jnp.array((a_lo_m * self.x_scale / self.b_scale).astype(np.float32))
        self.a_hi_n    = jnp.array((a_hi_m * self.x_scale / self.b_scale).astype(np.float32))
        self.a_width_n = jnp.array(((a_hi_m - a_lo_m) * self.x_scale / self.b_scale).astype(np.float32))
        self.miss_rows_j = jnp.array(miss_rows)
        self.miss_cols_j = jnp.array(miss_cols)
        self.ctx = self.x_hat_n

        # ── Networks ────────────────────────────────────────────────────────
        global KEY
        self.model_c = ObjectiveNet(self.N, hidden)
        self.model_b = ConstraintNet(self.M, hidden)
        self.model_A = ConstraintMatrixNet(self.n_missing, hidden)
        if seed is not None:
            k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
        else:
            KEY, k1, k2, k3 = jax.random.split(KEY, 4)
        self.params_c = self.model_c.init(k1, self.ctx)
        self.params_b = self.model_b.init(k2, self.ctx)
        self.params_A = self.model_A.init(k3, self.ctx)

        self.best_gap      = float('inf')
        self.best_params_c = copy.deepcopy(self.params_c)
        self.best_params_b = copy.deepcopy(self.params_b)
        self.best_params_A = copy.deepcopy(self.params_A)

        self.history = {'phase1_loss_c': [], 'phase2_loss_b': [],
                        'phase3_loss_A': [], 'phase4_gap': [],
                        'phase4_gap_pct': [], 'phase4_round': [],
                        'A_recovery_err': []}

        self._init_optimisers(lr, lr_p4)
        self._build_compiled()

    def _make_tx(self, lr_val):
        return optax.chain(
            optax.clip_by_global_norm(self._grad_clip),
            optax.adam(lr_val))

    def _init_optimisers(self, lr, lr_p4):
        self.tx_c  = self._make_tx(lr);  self.tx_b  = self._make_tx(lr)
        self.tx_A  = self._make_tx(lr)
        self.tx_c4 = self._make_tx(lr_p4); self.tx_b4 = self._make_tx(lr_p4)
        self.tx_A4 = self._make_tx(lr_p4)
        self.opt_c  = self.tx_c.init(self.params_c)
        self.opt_b  = self.tx_b.init(self.params_b)
        self.opt_A  = self.tx_A.init(self.params_A)
        self.opt_c4 = self.tx_c4.init(self.params_c)
        self.opt_b4 = self.tx_b4.init(self.params_b)
        self.opt_A4 = self.tx_A4.init(self.params_A)

    def _build_compiled(self):
        mc, mb, mA = self.model_c, self.model_b, self.model_A
        ctx  = self.ctx
        xhn  = self.x_hat_n
        Akn  = self.A_known_n
        mr, mc_ = self.miss_rows_j, self.miss_cols_j
        aln, awn = self.a_lo_n, self.a_width_n
        bln, wbn = self.b_lo_n, self.width_b_n
        N = self.N

        # tx is captured as a STATIC closure (one compiled step per optimiser),
        # so JAX never sees an optax transform as a traced argument.
        def make_step_c(tx):
            @jit
            def step(p, o, x_opt_n):
                loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
                u, o2 = tx.update(g, o, p)
                return optax.apply_updates(p, u), o2, loss
            return step

        def make_step_b(tx):
            @jit
            def step(p, o, params_A, x_opt_n):
                def lb(pb):
                    A_hat_n = reconstruct_A_n(params_A, mA, ctx, Akn, mr, mc_, aln, awn)
                    s = mb.apply(pb, ctx)
                    Ax_n    = A_hat_n @ x_opt_n
                    Axhat_n = A_hat_n @ xhn
                    mask = (Ax_n > Axhat_n).astype(jnp.float32)
                    return (s ** 2 * wbn ** 2 * mask).sum()
                loss, g = value_and_grad(lb)(p)
                u, o2 = tx.update(g, o, p)
                return optax.apply_updates(p, u), o2, loss
            return step

        def make_step_b_feas(tx):
            @jit
            def step(p, o, params_A):
                def lf(pb):
                    A_hat_n = reconstruct_A_n(params_A, mA, ctx, Akn, mr, mc_, aln, awn)
                    s = mb.apply(pb, ctx)
                    b_n = bln + s * wbn
                    return jnp.relu(A_hat_n @ xhn - b_n).sum()
                loss, g = value_and_grad(lf)(p)
                u, o2 = tx.update(g, o, p)
                return optax.apply_updates(p, u), o2, loss
            return step

        def make_step_A(tx):
            @jit
            def step(p, o, s_b, x_opt_n):
                loss, g = value_and_grad(loss_A_box_fn)(
                    p, mA, ctx, Akn, mr, mc_, aln, awn,
                    x_opt_n, xhn, bln, wbn, s_b)
                u, o2 = tx.update(g, o, p)
                return optax.apply_updates(p, u), o2, loss
            return step

        def make_step_A_feas(tx):
            @jit
            def step(p, o, s_b):
                loss, g = value_and_grad(feas_loss_A_box_fn)(
                    p, mA, ctx, Akn, mr, mc_, aln, awn, xhn, bln, wbn, s_b)
                u, o2 = tx.update(g, o, p)
                return optax.apply_updates(p, u), o2, loss
            return step

        self._step_c       = make_step_c(self.tx_c)
        self._step_b       = make_step_b(self.tx_b)
        self._step_b_feas  = make_step_b_feas(self.tx_b)
        self._step_A       = make_step_A(self.tx_A)
        self._step_A_feas  = make_step_A_feas(self.tx_A)
        self._step_c4      = make_step_c(self.tx_c4)
        self._step_b4      = make_step_b(self.tx_b4)
        self._step_b4_feas = make_step_b_feas(self.tx_b4)
        self._step_A4      = make_step_A(self.tx_A4)
        self._step_A4_feas = make_step_A_feas(self.tx_A4)

    def _c_np(self):
        return np.array(self.model_c.apply(self.params_c, self.ctx))

    def _A_hat_np(self):
        """Reconstruct the full matrix in raw units."""
        s = np.array(self.model_A.apply(self.params_A, self.ctx))
        A = self.A_known_np.copy()
        a_vals = self.a_lo_m + s * (self.a_hi_m - self.a_lo_m)
        A[self.miss_rows, self.miss_cols] = a_vals
        return A.astype(np.float32)

    def _s_b(self):
        return self.model_b.apply(self.params_b, self.ctx)

    def _b_raw_np(self, A_hat=None):
        """RHS in raw units, coupled to the CURRENT reconstructed matrix:
        b = max(eff_lo, A_hat*x_hat) + s_b*width, clipped to the box."""
        if A_hat is None:
            A_hat = self._A_hat_np()
        s     = np.array(self._s_b())
        Axhat = A_hat @ self.x_hat_np
        lo    = np.maximum(self.eff_lo_np, Axhat)
        width = np.maximum(self.eff_hi_np - lo, 0.0)
        return (lo + s * width).astype(np.float32)

    def _solve(self, c, A_hat, b, tl=SOLVER_TL):
        return _forward_solve(c, A_hat, b, self.var_types, tl)

    def _to_norm(self, x_raw):
        return jnp.array((x_raw / self.x_scale).astype(np.float32))

    def _A_recovery_err(self):
        """Mean abs error on the missing entries vs ground truth (reporting)."""
        if self.n_missing == 0:
            return 0.0
        A_hat = self._A_hat_np()
        err = np.abs(A_hat[self.miss_rows, self.miss_cols]
                     - self.A_true[self.miss_rows, self.miss_cols])
        return float(err.mean())

    def _prefetch(self, c_np, A_hat, b_np, n, tl=3):
        sols = []
        last = np.zeros(self.N, np.float32)
        for i in range(n):
            sol = self._solve(c_np, A_hat, b_np, tl=tl)
            if sol is not None:
                last = (sol / self.x_scale).astype(np.float32)
            sols.append(last.copy())
        return sols

    def _try_update_best(self):
        c     = self._c_np()
        A_hat = self._A_hat_np()
        b     = self._b_raw_np(A_hat)
        xo    = self._solve(c, A_hat, b, tl=3)
        if xo is None:
            return float('nan')
        fv  = float(np.maximum(A_hat @ self.x_hat_np - b, 0).max())
        gap = compute_gap(c, self.x_hat_np, xo, self.var_types)
        if fv < FEAS_TOL and gap < self.best_gap:
            self.best_gap      = gap
            self.best_params_c = copy.deepcopy(self.params_c)
            self.best_params_b = copy.deepcopy(self.params_b)
            self.best_params_A = copy.deepcopy(self.params_A)
        return gap

    # ── PHASE 1: ObjectiveNet ────────────────────────────────────────────────
    def train_phase1(self, n_steps=200):
        A_hat   = self._A_hat_np()
        b_loose = self.eff_hi_np
        xops = self._prefetch(self._c_np(), A_hat, b_loose, n_steps, tl=2)
        for k, xo_n in enumerate(xops):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                break
            self.params_c, self.opt_c, loss = self._step_c(
                self.params_c, self.opt_c, jnp.array(xo_n))
            if k % 20 == 0:
                self.history['phase1_loss_c'].append(float(loss))
            if k % 25 == 0 and k > 0:
                xops[k+1:] = self._prefetch(self._c_np(), A_hat, b_loose,
                                            len(xops)-k-1, tl=2)
        self.c_locked = self._c_np()
        self._try_update_best()

    # ── PHASE 2: ConstraintNet ───────────────────────────────────────────────
    def train_phase2(self, n_steps=200):
        if not hasattr(self, 'c_locked'):
            self.c_locked = self._c_np()
        A_hat = self._A_hat_np()
        for k in range(n_steps):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                break
            b_now = self._b_raw_np(A_hat)
            xo = self._solve(self.c_locked, A_hat, b_now, tl=2)
            if xo is None:
                self.params_b, self.opt_b, loss = self._step_b_feas(
                    self.params_b, self.opt_b, self.params_A)
            else:
                self.params_b, self.opt_b, loss = self._step_b(
                    self.params_b, self.opt_b, self.params_A, self._to_norm(xo))
            if k % 20 == 0:
                self.history['phase2_loss_b'].append(float(loss))
        self._try_update_best()

    # ── PHASE 3: ConstraintMatrixNet ─────────────────────────────────────────
    def train_phase3(self, n_steps=200):
        c_frz = self._c_np()
        for k in range(n_steps):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                break
            A_hat = self._A_hat_np()
            b_now = self._b_raw_np(A_hat)
            s_b   = self._s_b()
            xo = self._solve(c_frz, A_hat, b_now, tl=2)
            if xo is None:
                self.params_A, self.opt_A, loss = self._step_A_feas(
                    self.params_A, self.opt_A, s_b)
            else:
                self.params_A, self.opt_A, loss = self._step_A(
                    self.params_A, self.opt_A, s_b, self._to_norm(xo))
            if k % 20 == 0:
                self.history['phase3_loss_A'].append(float(loss))
                self.history['A_recovery_err'].append(self._A_recovery_err())
        self._try_update_best()
        self.opt_c4 = self.tx_c4.init(self.params_c)
        self.opt_b4 = self.tx_b4.init(self.params_b)
        self.opt_A4 = self.tx_A4.init(self.params_A)

    # ── PHASE 4: joint alternating recovery (c -> b -> A) ────────────────────
    def train_phase4(self, max_rounds=45, steps_c=10, steps_b=10, steps_A=10,
                     patience=8):
        p4_best = float('inf')
        bc = copy.deepcopy(self.params_c)
        bb = copy.deepcopy(self.params_b)
        bA = copy.deepcopy(self.params_A)
        no_improve = 0
        cur_lr = self._lr_p4

        for rnd in range(max_rounds):
            if _budget_exceeded(getattr(self, 'deadline', None)):
                self._try_update_best()
                break
            c_np  = self._c_np()
            A_hat = self._A_hat_np()
            b_np  = self._b_raw_np(A_hat)
            xo  = self._solve(c_np, A_hat, b_np)
            gap = compute_gap(c_np, self.x_hat_np, xo, self.var_types)
            gp  = compute_gap_pct(c_np, self.x_hat_np, xo, self.var_types)
            a_err = self._A_recovery_err()

            self.history['phase4_gap'].append(min(gap, 9999))
            self.history['phase4_gap_pct'].append(min(gp, 100))
            self.history['phase4_round'].append(rnd + 1)

            if self.verbose:
                print(f"    P4 round {rnd+1:3d}  gap={gap:.6f}  gap%={gp:.6f}%"
                      f"  A_err={a_err:.4f}  best={self.best_gap:.6f}")

            if is_optimal(self.x_hat_np, xo, c_np, A_hat, b_np, self.var_types):
                self._try_update_best()
                break

            if not np.isinf(gap) and gap < p4_best - 1e-5:
                p4_best = gap
                bc = copy.deepcopy(self.params_c)
                bb = copy.deepcopy(self.params_b)
                bA = copy.deepcopy(self.params_A)
                no_improve = 0
                self._try_update_best()
            else:
                no_improve += 1

            if no_improve >= patience:
                self.params_c = copy.deepcopy(bc)
                self.params_b = copy.deepcopy(bb)
                self.params_A = copy.deepcopy(bA)
                cur_lr /= 2.0
                if cur_lr < 1e-7:
                    break
                self.tx_c4 = self._make_tx(cur_lr)
                self.tx_b4 = self._make_tx(cur_lr)
                self.tx_A4 = self._make_tx(cur_lr)
                self.opt_c4 = self.tx_c4.init(self.params_c)
                self.opt_b4 = self.tx_b4.init(self.params_b)
                self.opt_A4 = self.tx_A4.init(self.params_A)
                self._build_compiled()
                no_improve = 0

            # --- c step (b, A frozen) ---
            A_frz = self._A_hat_np()
            b_frz = self._b_raw_np(A_frz)
            for _ in range(steps_c):
                xo2 = self._solve(self._c_np(), A_frz, b_frz, tl=2)
                if xo2 is not None:
                    self.params_c, self.opt_c4, _ = self._step_c4(
                        self.params_c, self.opt_c4, self._to_norm(xo2))

            # --- b step (c, A frozen) ---
            c_frz = self._c_np()
            A_frz = self._A_hat_np()
            for _ in range(steps_b):
                b_now = self._b_raw_np(A_frz)
                xo2 = self._solve(c_frz, A_frz, b_now, tl=2)
                if xo2 is None:
                    self.params_b, self.opt_b4, _ = self._step_b4_feas(
                        self.params_b, self.opt_b4, self.params_A)
                else:
                    self.params_b, self.opt_b4, _ = self._step_b4(
                        self.params_b, self.opt_b4, self.params_A,
                        self._to_norm(xo2))

            # --- A step (c, b frozen) ---
            c_frz = self._c_np()
            for _ in range(steps_A):
                A_now = self._A_hat_np()
                b_now = self._b_raw_np(A_now)
                s_b   = self._s_b()
                xo2 = self._solve(c_frz, A_now, b_now, tl=2)
                if xo2 is None:
                    self.params_A, self.opt_A4, _ = self._step_A4_feas(
                        self.params_A, self.opt_A4, s_b)
                else:
                    self.params_A, self.opt_A4, _ = self._step_A4(
                        self.params_A, self.opt_A4, s_b, self._to_norm(xo2))

    def fit(self, p1=200, p2=200, p3=200, p4_rounds=45,
            steps_c=10, steps_b=10, steps_A=10, patience=8, budget_s=None):
        t0 = time.time()
        self.deadline = (t0 + budget_s) if budget_s else None
        self.train_phase1(p1)
        self.train_phase2(p2)
        self.train_phase3(p3)
        self.train_phase4(p4_rounds, steps_c, steps_b, steps_A, patience)
        elapsed = time.time() - t0

        self.params_c = copy.deepcopy(self.best_params_c)
        self.params_b = copy.deepcopy(self.best_params_b)
        self.params_A = copy.deepcopy(self.best_params_A)

        c_f   = self._c_np()
        A_f   = self._A_hat_np()
        b_f   = self._b_raw_np(A_f)
        xo    = self._solve(c_f, A_f, b_f)
        gap   = compute_gap(c_f, self.x_hat_np, xo, self.var_types)
        gp    = compute_gap_pct(c_f, self.x_hat_np, xo, self.var_types)
        opt   = is_optimal(self.x_hat_np, xo, c_f, A_f, b_f, self.var_types)
        a_err = self._A_recovery_err()

        return {
            'c': c_f, 'b': b_f, 'A_hat': A_f, 'A_true': self.A_true,
            'b0': self.b0_np, 'x_opt': xo,
            'gap': gap, 'gap_pct': gp, 'optimal': opt,
            'A_recovery_mae': a_err,
            'n_missing': self.n_missing,
            'missing_frac': self.n_missing / (self.M * self.N),
            'obj_xhat': _eval_obj(c_f, self.x_hat_np, self.var_types),
            'obj_xopt': _eval_obj(c_f, xo, self.var_types) if xo is not None else float('nan'),
            'time': elapsed, 'best_gap': self.best_gap,
            'history': self.history,
            'recovers_c': True, 'recovers_b': True, 'recovers_A': True,
            'failure_reason': None,
        }
