#!/usr/bin/env bash
# Stage F (Metaworld) first batch: NONE (static synthetic-feature teacher) vs SAT
# (drifting teacher), matched by seed. Both use drift_enabled=true so the ONLY
# difference is whether w_t drifts -> clean isolation of the drift effect.
# Usage: bash run_stageF_batch.sh <LAM> <STEPS>
set -u
cd /home/zifan/NoisyPbRL
PY=/home/zifan/miniconda3/envs/bpref/bin/python
LAM=${1:-1.0}
STEPS=${2:-500000}
SEEDS=(12345 23451)
COMMON="env=metaworld_button-press-v2 gpu=0 drift_enabled=true drift_feature=random \
drift_feature_dim=6 drift_lambda=${LAM} drift_seed=0 \
agent.params.actor_lr=0.0003 agent.params.critic_lr=0.0003 gradient_update=1 activation=tanh \
num_seed_steps=1000 num_unsup_steps=9000 num_train_steps=${STEPS} agent.params.batch_size=512 \
double_q_critic.params.hidden_dim=256 double_q_critic.params.hidden_depth=3 \
diag_gaussian_actor.params.hidden_dim=256 diag_gaussian_actor.params.hidden_depth=3 \
reward_update=10 num_interact=5000 max_feedback=10000 reward_batch=50 feed_type=1 \
teacher_beta=-1 teacher_gamma=1 teacher_eps_mistake=0 teacher_eps_skip=0 teacher_eps_equal=0"

launch () {  # $1=drift_model  $2=seed  $3=gpu
  local dm=$1 seed=$2 gpu=$3
  local out=exp/stageFrank/${dm}_seed${seed}
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MUJOCO_GL=egl \
    $PY train_PEBBLE.py $COMMON seed=${seed} drift_model=${dm} \
    hydra.run.dir=/home/zifan/NoisyPbRL/${out} > ${out}/run.log 2>&1 &
  echo "launched ${dm} seed=${seed} gpu=${gpu} pid=$!"
}

echo "Stage F batch: NONE vs SAT, lam=${LAM}, steps=${STEPS}, seeds=${SEEDS[*]}"
# GPU 0 -> NONE cells, GPU 1 -> SAT cells (2 concurrent per GPU)
launch NONE ${SEEDS[0]} 0
launch NONE ${SEEDS[1]} 0
launch SAT  ${SEEDS[0]} 1
launch SAT  ${SEEDS[1]} 1
wait
echo "=== ALL STAGE F RUNS DONE ==="
for dm in NONE SAT; do for s in "${SEEDS[@]}"; do
  d=exp/stageFrank/${dm}_seed${s}
  echo "--- ${dm} seed${s} ---"
  tail -1 "$d/drift_log.jsonl" 2>/dev/null
  tail -1 "$d/eval.csv" 2>/dev/null
done; done
