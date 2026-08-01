"""Feature maps phi(s,a) -> R^d (non-negative evaluative dimensions) for the
DriftingRewardModel. Each returns a `feature_fn(sa)` that maps the last axis
(obs+act, length ds+da) to d non-negative features, vectorised over leading axes.

Two options:
  make_random_projection_features : TURNKEY. phi = softplus(P . [s,a]), fixed
      random P. Works for ANY task without knowing the obs layout -- the drift
      reweights d abstract feature-directions. Use for a first scale test.
  make_selected_features : hand-specified. Pick interpretable obs dims (e.g.
      forward velocity, torso height) + control cost ||a||^2. Adjust the indices
      to YOUR env's observation layout (dmc2gym / Metaworld flatten differently).

Parity note: at d=1 with feature_fn returning a single feature equal to the env
reward per step, w=[1] and lam=0 reduce the teacher EXACTLY to B-Pref's (same
downstream code path). See test_drift_smoke.py.
"""
from __future__ import annotations

import numpy as np


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def make_random_projection_features(ds, da, d=6, seed=0, scale=1.0):
    """phi(sa) = softplus(scale * sa @ P^T), P fixed random (d x (ds+da)).
    Non-negative, d-dimensional, task-agnostic."""
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((d, ds + da)) / np.sqrt(ds + da)

    def feature_fn(sa):
        sa = np.asarray(sa, dtype=np.float32)
        return _softplus(scale * (sa @ P.T))

    feature_fn.d = d
    feature_fn.P = P
    return feature_fn


def make_selected_features(ds, da, obs_indices, control_cost=True,
                           clip_nonneg=True):
    """Hand-specified features: relu(obs[obs_indices]) plus (optionally) the
    control cost ||a||^2. d = len(obs_indices) + (1 if control_cost).

    obs_indices: list of observation dimensions to expose as evaluative features.
      *** Set these to YOUR task's layout. *** e.g. for a walker where obs[8] is
      forward velocity and obs[0] is torso height: obs_indices=[8, 0].
    """
    obs_indices = list(obs_indices)
    d = len(obs_indices) + (1 if control_cost else 0)

    def feature_fn(sa):
        sa = np.asarray(sa, dtype=np.float32)
        obs = sa[..., :ds]
        act = sa[..., ds:ds + da]
        feats = [obs[..., i] for i in obs_indices]
        if control_cost:
            feats.append(np.sum(act ** 2, axis=-1))
        phi = np.stack(feats, axis=-1)
        return np.maximum(phi, 0.0) if clip_nonneg else phi

    feature_fn.d = d
    return feature_fn


# ---- documented examples (ADJUST indices to your obs layout) ------------
# DMC walker (dmc2gym flat obs ~ 24 dims). Illustrative indices only:
#   walker_features = make_selected_features(ds, da, obs_indices=[0, 8, 14],
#                                            control_cost=True)   # height, vel, ...
# DMC cheetah (~17 dims):
#   cheetah_features = make_selected_features(ds, da, obs_indices=[8, 9, 10],
#                                             control_cost=True)  # velocities, ...
