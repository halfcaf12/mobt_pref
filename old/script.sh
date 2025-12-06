#!/bin/bash

conda activate mobt_pref
export PYTHONPATH=./src

for env in A_single_bt B_two_selves C_cloning; do
  for policy in random max_ent mix_d_opt; do
    for seed in $(seq 0 9); do
      python src/experiments/run_sweep.py \
        --env $env \
        --policy $policy \
        --seed $seed \
        --T_total 10000 \
        --batch_size 200 \
        --checkpoint_every 1000 \
        --warmup_random 1000 \
        --T_test 5000 \
        --output_dir logs
    done
  done
done
