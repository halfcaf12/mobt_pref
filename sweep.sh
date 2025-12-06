#!/bin/bash

set -e

# Use dedicated output folder
LOGDIR="logs"
PLOTDIR="plots"

mkdir -p $LOGDIR
mkdir -p $PLOTDIR

export PYTHONPATH=./src

ENVS=("A_single_bt" "B_two_selves" "C_cloning")
POLICIES=("random" "max_ent" "mix_d_opt")

# Number of seeds per env/policy
NSEEDS=20

echo "Starting sweep..."
echo "Logs in       : $LOGDIR"
echo "Plots in      : $PLOTDIR"
echo "Seeds per run : $NSEEDS"
echo "---------------------------------------"

for ENV in "${ENVS[@]}"; do
  for POL in "${POLICIES[@]}"; do

    echo "=== ENV=$ENV  POLICY=$POL ==="

    for SEED in $(seq 0 $((NSEEDS-1))); do

      echo "Running: env=$ENV  policy=$POL  seed=$SEED"

      python src/experiments/run_sweep.py \
        --env $ENV \
        --policy $POL \
        --seed $SEED \
        --T_total 10000 \
        --batch_size 100 \
        --checkpoint_every 500 \
        --warmup_random 1000 \
        --T_test 5000 \
        --output_dir $LOGDIR

    done
  done
done

echo "---------------------------------------"
echo "Sweep completed."
echo "Now generating plots..."

python src/experiments/analyze_results.py \
  --logs_dir $LOGDIR \
  --output_dir $PLOTDIR

echo "All plots saved in: $PLOTDIR"
echo "Done."
