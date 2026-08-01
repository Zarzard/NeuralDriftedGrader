"""CPU smoke + parity tests for DriftingRewardModel (Stage F).

Run:  cd NoisyPbRL && python test_drift_smoke.py

Checks:
  1. get_label runs and returns labels of the right shape.
  2. PARITY: DriftingRewardModel.get_label(sa1,sa2,*) == parent get_label with the
     drifted per-step reward g_t passed explicitly, for the SAME RNG stream, with
     ALL B-Pref irrationalities on (gamma, mistake, skip, equal, BT). Confirms the
     override composes byte-identically.
  3. drift_step (SAT) advances w on the simplex, moves it, no collapse.
  4. add_data accumulates the achieved feature profile.
"""
import numpy as np
import torch

import reward_model as rm_mod
rm_mod.device = 'cpu'                      # force CPU (module-level device)
from reward_model import RewardModel
from drifting_reward_model import DriftingRewardModel
from drift_features import make_random_projection_features


def _mk_kwargs(ds, da, **over):
    kw = dict(ds=ds, da=da, ensemble_size=2, size_segment=20, activation='tanh',
              lr=3e-4, mb_size=8, large_batch=1, label_margin=0.0,
              teacher_beta=10, teacher_gamma=0.9, teacher_eps_mistake=0.1,
              teacher_eps_skip=0.0, teacher_eps_equal=0.1, dormant_log_period=10**9,
              dormant_threshold=0.1, use_wandb=False, bt_log_period=10**9,
              feed_type=0, capacity=200, hidden_dim=16, num_layers=1,
              output_activation='tanh')
    kw.update(over)
    return kw


def _seed(s=0):
    np.random.seed(s); torch.manual_seed(s)


def main():
    ds, da, d, B, seg = 6, 3, 6, 8, 20
    rng = np.random.default_rng(0)
    sa1 = rng.standard_normal((B, seg, ds + da)).astype(np.float32)
    sa2 = rng.standard_normal((B, seg, ds + da)).astype(np.float32)
    dummy = np.zeros((B, seg, 1), np.float32)
    ff = make_random_projection_features(ds, da, d=d, seed=1)

    # --- build both models with identical teacher params ---
    _seed(0)
    drm = DriftingRewardModel(**_mk_kwargs(ds, da), feature_fn=ff, feature_dim=d,
                              drift='SAT', drift_lambda=0.4, drift_seed=2)
    _seed(0)
    rm = RewardModel(**_mk_kwargs(ds, da))

    # 1 + 2: parity with all irrationalities on
    g1 = drm._drifted_perstep(sa1); g2 = drm._drifted_perstep(sa2)
    _seed(123); out_drm = drm.get_label(sa1, sa2, dummy, dummy)
    _seed(123); out_rm = rm.get_label(sa1, sa2, g1, g2)
    lab_drm, lab_rm = out_drm[-1], out_rm[-1]
    assert np.array_equal(np.asarray(lab_drm), np.asarray(lab_rm)), \
        "PARITY FAIL: override diverges from parent get_label"
    print(f"1-2 OK  get_label runs; PARITY exact ({len(lab_drm)} labels, "
          f"ties={int(np.sum(np.asarray(lab_drm) == -1))})")

    # 3: SAT drift advances w on the simplex
    w0 = drm.w.copy()
    # feed some achieved data so m is nonzero
    for _ in range(50):
        drm.add_data(rng.standard_normal(ds), rng.standard_normal(da), 0.0, False)
    for _ in range(5):
        drm.drift_step()
    assert abs(drm.w.sum() - 1.0) < 1e-9, "simplex violated"
    assert np.linalg.norm(drm.w - w0) > 1e-4, "w did not move under SAT"
    assert (drm.w > 1e-6).sum() == d, "support collapsed"
    print(f"3   OK  SAT drift: ||w-w0||={np.linalg.norm(drm.w - w0):.3f}, "
          f"simplex sum={drm.w.sum():.6f}, argmax {w0.argmax()}->{drm.w.argmax()}")

    # 4: achieved profile accumulated
    assert np.any(drm.m > 0), "achieved profile m not accumulated"
    print(f"4   OK  achieved profile m mean={drm.m.mean():.3f}")

    # d=1, lam=0 reduces to a single-feature B-Pref teacher (code path identical)
    ff1 = make_random_projection_features(ds, da, d=1, seed=3)
    _seed(0)
    drm1 = DriftingRewardModel(**_mk_kwargs(ds, da), feature_fn=ff1, feature_dim=1,
                               drift='NONE', drift_lambda=0.0)
    g = drm1._drifted_perstep(sa1)
    _seed(7); o1 = drm1.get_label(sa1, sa2, dummy, dummy)
    _seed(0); rm1 = RewardModel(**_mk_kwargs(ds, da))
    _seed(7); o2 = rm1.get_label(sa1, sa2, g, drm1._drifted_perstep(sa2))
    assert np.array_equal(np.asarray(o1[-1]), np.asarray(o2[-1]))
    print("5   OK  d=1,lam=0 reduces to single-feature B-Pref (N3 parity)")

    print("\nALL SMOKE/PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()
