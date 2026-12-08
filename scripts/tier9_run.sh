#!/bin/bash
# RQ1 Tier 9 (runs/rq1_tier9/PLAN.md): T1 and T2 (stored scores / data only) and T3 (WOMBAT peel and repeat). CPU only.
# Usage: bash scripts/tier9_run.sh
cd ~/rq1-faithfulness-gap
P=$HOME/.conda/envs/rq1/bin/python; D=runs/rq1_tier9; mkdir -p $D/logs
echo "start $(date '+%F %T')" > $D/STARTED
{ $P -m src.analysis.tier9 jobs | sed 's/^/tier9 /'; $P -m src.analysis.tier9_wombat jobs | sed 's/^/tier9_wombat /'; } > $D/jobs.txt 2> $D/logs/jobs.log
run_one() {
  tag=$(echo "$*" | tr ' ' '_' | tr -d '-')
  if $P -m src.analysis.$@ > $D/logs/$tag.log 2>&1; then echo "ok $tag"; else echo "FAILED $tag"; fi
}
export -f run_one; export P D
CUDA_VISIBLE_DEVICES="" xargs -P 22 -L 1 bash -c 'run_one "$@"' _ < $D/jobs.txt > $D/jobs_status.txt
echo "finished $(date '+%F %T'); jobs $(wc -l < $D/jobs.txt); failed $(grep -c FAILED $D/jobs_status.txt)" > $D/FINISHED
