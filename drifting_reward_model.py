"""DriftingRewardModel: a B-Pref/PEBBLE scripted teacher whose weighting over
evaluative FEATURE DIMENSIONS drifts as a function of the agent's achieved
behaviour (Stage F of the drifted-grader study).

Design (minimal, faithful to B-Pref):
  * Override get_label ONLY. It replaces the per-timestep scalar env reward
    r_t with the teacher's drifted reward  g_t = w_t . phi(s_t, a_t),  then calls
    the PARENT get_label with g_t in place of r_t. Every downstream stage
    (skip / equal / teacher_gamma discounting / Bradley-Terry / mistake) runs
    BYTE-IDENTICALLY, so all B-Pref irrationalities compose unchanged.
  * phi(s,a) is supplied by `feature_fn` (maps the last axis obs+act -> d
    non-negative evaluative features). For DMC/Metaworld supply hand-specified
    features (see features.py): forward velocity, control cost, height, ...
  * w_t lives on the d-simplex and is advanced by drift_step(), called once per
    FEEDBACK ROUND from train_PEBBLE (log BEFORE the call, per the plan).
  * The achieved feature profile m (EMA of realised phi over the policy's
    rollouts) is accumulated in add_data / add_data_batch.

Drift models: NONE | SAT (satiation, ordering-changing, primary) | EXO (fixed
exogenous schedule) | REPLAY (open-loop replay of a recorded w-trajectory).
SCALE (order-preserving) is not supported here (it needs a nonlinearity on the
segment SUM, not the per-timestep scalar) -- use NONE as the order-preserving
control at scale, or add a segment-level hook.

Landmine guard (plan Section 3.7): with teacher_eps_equal > 0 the parent emits
label == -1 (a tie sentinel) which only train_soft_reward handles; train_reward
would treat -1 as a class index. We assert against that misconfiguration.
"""
from __future__ import annotations

import numpy as np

from reward_model import RewardModel


class DriftingRewardModel(RewardModel):
    def __init__(self, *args, feature_fn, feature_dim,
                 drift="SAT", drift_lambda=0.2, drift_alpha=0.5, drift_kappa=4.0,
                 drift_seed=0, w0=None, w_traj=None, drift_T=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert feature_fn is not None and feature_dim is not None
        self.feature_fn = feature_fn
        self.d = int(feature_dim)
        self.drift = drift.upper()
        self.lam = float(drift_lambda)
        self.alpha = float(drift_alpha)
        self.kappa = float(drift_kappa)

        rng = np.random.default_rng(drift_seed)
        self.w0 = (np.asarray(w0, float) if w0 is not None
                   else rng.dirichlet(np.ones(self.d)))
        self.w = self.w0.copy()
        self.drift_t = 0
        self.w_hist = [self.w.copy()]

        # achieved feature-profile EMA + per-dim max (for m-tilde normalisation)
        self.m = np.zeros(self.d)
        self.per_dim_max = np.full(self.d, 1e-6)
        self._phi_sum = np.zeros(self.d)
        self._phi_count = 0

        # exogenous / replay schedules
        self._w_end = rng.dirichlet(np.ones(self.d))
        self.drift_T = drift_T
        self.w_traj = ([np.asarray(w, float) for w in w_traj]
                       if w_traj is not None else None)

        # landmine guard
        if self.teacher_eps_equal > 0:
            self._require_soft_reward = True
        else:
            self._require_soft_reward = False

        # ranking-validity export: this round's comparison design captured in
        # get_label, flushed per round. Store the two segments' summed features
        # SEPARATELY (s1, s2) -- a NONLINEAR reward needs f(s1)-f(s2), not
        # f(s1-s2); linear conditions just use dphi = s1 - s2.
        self._exp_s1 = []
        self._exp_s2 = []
        self._exp_lbl = []

    # ---- features ------------------------------------------------------
    def _phi(self, sa):
        """sa: [..., ds+da] -> [..., d] non-negative features."""
        phi = np.asarray(self.feature_fn(sa), dtype=np.float32)
        return np.maximum(phi, 0.0)      # non-negative evaluative dimensions

    def _drifted_perstep(self, sa_t):
        """sa_t: [B, seg, ds+da] -> g_t: [B, seg, 1] = w_t . phi per timestep."""
        phi = self._phi(sa_t)            # [B, seg, d]
        g = phi @ self.w                 # [B, seg]
        return g[..., None].astype(np.float32)

    # ---- the ONLY behavioural override ---------------------------------
    def get_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2):
        g1 = self._drifted_perstep(sa_t_1)
        g2 = self._drifted_perstep(sa_t_2)
        # parent runs skip/equal/gamma/BT/mistake byte-identically on g_t
        out = super().get_label(sa_t_1, sa_t_2, g1, g2)
        fsa1, fsa2, _, _, labels = out
        # capture the segment-summed feature difference + label (ranking export)
        if fsa1 is not None and len(labels) > 0:
            s1 = self._phi(fsa1).sum(axis=1).astype(np.float32)   # [B,d] Sum_t phi(seg1)
            s2 = self._phi(fsa2).sum(axis=1).astype(np.float32)   # [B,d] Sum_t phi(seg2)
            self._exp_s1.append(s1)
            self._exp_s2.append(s2)
            self._exp_lbl.append(np.asarray(labels).reshape(-1).astype(np.int8))
        return out

    def pop_round_export(self):
        """Flush this round's comparison design: (s1[N,d], s2[N,d], label[N]) where
        s1,s2 are the per-segment summed features. label (B-Pref): 1 => seg2
        preferred, 0 => seg1, -1 => tie. Linear conditions use dphi = s1 - s2."""
        empt = np.zeros((0, self.d), np.float32)
        s1 = np.concatenate(self._exp_s1, 0) if self._exp_s1 else empt
        s2 = np.concatenate(self._exp_s2, 0) if self._exp_s2 else empt
        lbl = (np.concatenate(self._exp_lbl, 0) if self._exp_lbl
               else np.zeros((0,), np.int8))
        self._exp_s1, self._exp_s2, self._exp_lbl = [], [], []
        return s1, s2, lbl

    # ---- achieved-profile accumulation ---------------------------------
    def _accumulate(self, sa_rows):
        phi = self._phi(sa_rows)                     # [N, d]
        phi = np.atleast_2d(phi)
        self.per_dim_max = np.maximum(self.per_dim_max, phi.max(0))
        self._phi_sum += phi.sum(0)
        self._phi_count += phi.shape[0]

    def add_data(self, obs, act, rew, done):
        sa = np.concatenate([np.ravel(obs), np.ravel(act)])[None, :]
        self._accumulate(sa)
        super().add_data(obs, act, rew, done)

    def add_data_batch(self, obses, rewards):
        # obses[i]: [T_i, ds+da] trajectories
        for tr in obses:
            self._accumulate(np.asarray(tr))
        super().add_data_batch(obses, rewards)

    def refresh_profile(self):
        """EMA this feedback round's achieved feature profile into m. Idempotent
        within a round (after reset, count==0 so a second call is a no-op)."""
        if self._phi_count > 0:
            round_mean = self._phi_sum / self._phi_count
            self.m = (1 - self.alpha) * self.m + self.alpha * round_mean
            self._phi_sum[:] = 0.0
            self._phi_count = 0

    # ---- drift (call once per feedback round, AFTER logging w_t) --------
    def drift_step(self, env_step=None):
        self.refresh_profile()
        self.drift_t += 1

        if self.drift == "SAT":
            mt = np.clip(self.m / np.maximum(self.per_dim_max, 1e-8), 0.0, 1.0)
            w_new = self.w * np.exp(-self.lam * mt)
            self.w = w_new / max(w_new.sum(), 1e-300)
        elif self.drift == "EXO":
            T = self.drift_T or 100
            f = min(self.drift_t / max(T - 1, 1), 1.0)
            self.w = (1 - f) * self.w0 + f * self._w_end
        elif self.drift == "REPLAY":
            if self.w_traj is not None:
                self.w = self.w_traj[min(self.drift_t, len(self.w_traj) - 1)].copy()
        # NONE: unchanged
        self.w_hist.append(self.w.copy())
        return self.w

    # ---- descriptive metrics for logging -------------------------------
    def drift_metrics(self):
        # J_init = achieved return under the INITIAL teacher w0 (the tabular J_init
        # analog: falls as the agent chases the drifting teacher away from w0);
        # J_current = achieved return under the CURRENT teacher w_t (stays high
        # under good tracking). Uses the current achieved-profile EMA m; call
        # refresh_profile() first for the freshest value.
        return dict(
            drift_t=self.drift_t,
            w_dist_from_w0=float(np.linalg.norm(self.w - self.w0)),
            w_entropy=float(-np.sum(self.w[self.w > 1e-12]
                                    * np.log(self.w[self.w > 1e-12]))),
            w_argmax=int(self.w.argmax()),
            J_init=float(self.w0 @ self.m),
            J_current=float(self.w @ self.m),
            w=self.w.tolist(),
        )
