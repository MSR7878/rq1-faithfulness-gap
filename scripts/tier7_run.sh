#!/bin/bash
# RQ1 Tier 7: Part A check, then all forward-pass jobs (8 workers, GPU 1). Usage: CUDA_VISIBLE_DEVICES=1 bash scripts/tier7_run.sh
cd ~/rq1-faithfulness-gap
P=$HOME/.conda/envs/rq1/bin/python; D=runs/rq1_tier7; mkdir -p $D/logs
echo "start $(date '+%F %T')" > $D/STARTED
$P -m src.analysis.tier7 check > $D/logs/check.log 2>&1 || { echo "Part A check crashed $(date '+%F %T')" > $D/CHECK_CRASHED; exit 1; }
$P -m src.analysis.tier7 jobs > $D/jobs.txt
run_one() { c=$1; u=$2; if $P -m src.analysis.tier7 $c --unit $u > runs/rq1_tier7/logs/${c}_$u.log 2>&1; then echo "ok $c $u"; else echo "FAILED $c $u"; fi; }
export -f run_one; export P
cat $D/jobs.txt | xargs -P 8 -L 1 bash -c 'run_one "$0" "$1"' > $D/jobs_status.txt
echo "finished $(date '+%F %T'); jobs $(wc -l < $D/jobs.txt); failed $(grep -c FAILED $D/jobs_status.txt)" > $D/FINISHED
