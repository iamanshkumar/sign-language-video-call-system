#!/bin/zsh
# E4: 5 seeds, two lanes in parallel (4 CPU threads each). Usage: zsh reports/e4/run_e4.sh  (from model/)
run() {  # $1 = seed
  local suf=""; [[ $1 != 42 ]] && suf="_s$1"
  PYTHONPATH=src .venv/bin/python scripts/s4_02_run_experiment.py --store dev100_hp --model bilstm \
    --feature-config hands_pose --window 30 --max-epochs 100 --seed $1 --augment temporal_spatial \
    --drop-pose-landmarks 23-32 --no-test-eval --tag "e100_augtemp_spatial_upperpose${suf}" \
    --notes "E4: E2 + spatial augmentation (rotation +-5 deg, hand scale 0.9-1.1, p 0.5); otherwise identical to E2 seed $1; no test inference" \
    > "reports/e4/logs/e100_augtemp_spatial_upperpose${suf}.log" 2>&1
  echo "seed $1 exit $?"
}
( run 42; run 2; run 4 ) &
( run 1; run 3 ) &
wait
