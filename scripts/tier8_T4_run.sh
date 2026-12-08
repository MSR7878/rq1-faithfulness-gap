#!/bin/bash
# RQ1 Tier 8 T4: GEA strata (CPU) and the R2 hiding test (GPU 1), 4 workers. Usage: bash scripts/tier8_T4_run.sh
cd ~/rq1-faithfulness-gap
P=$HOME/.conda/envs/rq1/bin/python; D=runs/rq1_tier8/T4; mkdir -p $D/logs
echo "start $(date '+%F %T')" > $D/STARTED
$P -m src.analysis.tier8_T4 jobs > $D/jobs.txt
run_one() { c=$1; u=$2; if CUDA_VISIBLE_DEVICES=1 $P -m src.analysis.tier8_T4 $c --unit $u > $D/logs/${c}_$u.log 2>&1; then echo "ok $c $u"; else echo "FAILED $c $u"; fi; }
export -f run_one; export P D
xargs -P 4 -L 1 bash -c 'run_one "$0" "$1"' < $D/jobs.txt > $D/jobs_status.txt
echo "finished $(date '+%F %T'); jobs $(wc -l < $D/jobs.txt); failed $(grep -c FAILED $D/jobs_status.txt)" > $D/FINISHED
