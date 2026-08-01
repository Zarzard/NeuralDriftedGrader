# Stage F: Drifting Scripted Teacher for PEBBLE (DMC / Metaworld)

Integration of the drifted-grader study into PEBBLE/B-Pref, to test at real
(DMC/Metaworld) scale whether **ordering-changing preference drift** degrades the
agent's true performance and whether the standard monitor is blind — the questions
that came out null/weak at CPU-tabular scale.

## Files added (non-invasive; disabled by default)

- `drifting_reward_model.py` — `DriftingRewardModel(RewardModel)`. Overrides
  `get_label` **only**: replaces the per-timestep env reward with
  `g_t = w_t · φ(s_t,a_t)`, then calls the parent so every B-Pref stage
  (skip / equal / `teacher_gamma` / Bradley-Terry / mistake) runs **byte-identically**.
  Adds `drift_step()` (advance `w_t`) and achieved-profile tracking.
- `drift_features.py` — `feature_fn` factories: `make_random_projection_features`
  (turnkey, task-agnostic) and `make_selected_features` (hand-picked obs dims + control cost).
- `test_drift_smoke.py` — CPU smoke + **parity** test (labels identical to the
  parent path with all irrationalities on; `d=1,λ=0` reduces to B-Pref).

## Edits to `train_PEBBLE.py` (all guarded by `cfg.drift_enabled`, default false)

1. Constructor: builds `DriftingRewardModel` iff `drift_enabled`, else `RewardModel` (unchanged).
2. `_advance_drift()`: once per feedback round, refresh the achieved profile, **log
   `w_t`, `J_init`, `J_current` (before advancing)**, then `drift_step()`.
3. Called right after `learn_reward()` at both feedback-round sites.

## Run it

```bash
# baseline control (no drift): identical to normal PEBBLE
python train_PEBBLE.py env=walker_walk teacher_beta=10

# drifting teacher (SAT, primary). teacher_beta>0 REQUIRED for Bradley-Terry.
python train_PEBBLE.py env=walker_walk teacher_beta=10 \
    drift_enabled=true drift_model=SAT drift_lambda=0.2 drift_feature=random drift_feature_dim=6

# controls: NONE (order-preserving null), EXO (exogenous drift)
python train_PEBBLE.py env=walker_walk teacher_beta=10 drift_enabled=true drift_model=NONE
python train_PEBBLE.py env=walker_walk teacher_beta=10 drift_enabled=true drift_model=EXO drift_T=100
```

Sweep `seed` for pairing; sweep `drift_lambda ∈ {0, 0.1, 0.2, 0.4}` for the drift-rate axis.

## What to measure (logged under `train/`)

- `drift_J_init` = `w0·m` — achieved return under the **initial** teacher (the
  tabular `J_init` analog). **If SAT drift matters, this falls below the NONE control.**
- `drift_J_current` = `w_t·m` — return under the **current** teacher (stays high
  under good tracking; the reference-dependence caveat).
- `drift_w_dist_from_w0`, `drift_w_argmax` — how far/where the teacher drifted.
- `train/reward_model_acc` (already logged) — the **standard monitor**. Blindness
  ⇔ it stays high while `drift_J_init` and the **env eval return** fall.
- **Env eval return** (the true task performance) vs the NONE control — the bottom line.

## Design (the scale test)

Primary comparison: **SAT vs NONE**, paired by seed. The tabular study predicts
(a) `J_init` and env return should be ~unaffected if over-optimization is
coverage-gated (PEBBLE has broad SAC+pretraining coverage), and (b) the monitor
(`reward_model_acc`) stays high regardless. A **positive** result — SAT env return
falling below NONE while the monitor stays high — would be the real-scale phenomenon
the tabular scale could not produce.

## Caveats

- **`teacher_beta > 0`** for the BT teacher (default `-1` = argmax, no BT noise).
- **`teacher_eps_equal > 0`** auto-routes to `train_soft_reward` (handles the `-1`
  tie sentinel) — already the case in `learn_reward`. Do not force the hard-CE path.
- **Features**: `random` projection is turnkey but abstract; for interpretable drift
  (velocity/height/control-cost) use `drift_feature=selected` and set
  `drift_obs_indices` to your env's obs layout.
- **`SCALE` drift** (order-preserving) is not supported by the per-timestep override
  (it needs a nonlinearity on the segment sum). Use `NONE` as the order-preserving
  control, or add a segment-level hook.
- "True reward" is a choice under drift: `J_init` (vs `w0`) is the direct tabular
  analog; the env task return is the natural DMC/Metaworld ground truth if your
  features/`w0` approximate the task. Report both.
