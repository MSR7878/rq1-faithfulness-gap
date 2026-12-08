#!/bin/bash
# RQ1 Tier 8 T1-T3 (WOMBAT): batched-forward check, then all jobs. CPU jobs see no GPU; GNNShap jobs use GPU 1 only.
# Usage: bash scripts/tier8_run.sh
cd ~/rq1-faithfulness-gap
P=$HOME/.conda/envs/rq1/bin/python; D=runs/rq1_tier8; mkdir -p $D/logs
echo "start $(date '+%F %T')" > $D/STARTED
CUDA_VISIBLE_DEVICES="" $P -m src.analysis.tier8_wombat check > $D/logs/check.log 2>&1 || { echo "batch check failed $(date '+%F %T')" > $D/CHECK_FAILED; exit 1; }
$P -m src.analysis.tier8_wombat jobs > $D/logs/jobs.log 2>&1
run_one() {
  it=$1; p=$2; r=$3; m=$4; s=$5; n=$6; tag=${it}_P${p}_${r}_${m}_s${s}
  if [ "$it" = copies ]; then cmd="copies --pattern $p"; else cmd="run --item $it --pattern $p --readout $r --method $m --shard $s --nshard $n"; fi
  if $P -m src.analysis.tier8_wombat $cmd > $D/logs/$tag.log 2>&1; then echo "ok $tag"; else echo "FAILED $tag"; fi
}
export -f run_one; export P D
# GNNShap's CUDA extension: the same build environment as Tier 5 (runs/rq1_tier5/patches.md); nothing installed
(export PATH=/opt/anaconda/pkgs/ninja-1.10.2-hff7bd54_1/bin:$PATH CC=gcc-9 CXX=g++-9 TORCH_CUDA_ARCH_LIST=7.0; CUDA_VISIBLE_DEVICES=1 xargs -P 3 -L 1 bash -c 'run_one "$0" "$1" "$2" "$3" "$4" "$5"' < $D/jobs_gpu.txt > $D/jobs_status_gpu.txt) &
CUDA_VISIBLE_DEVICES="" xargs -P 22 -L 1 bash -c 'run_one "$0" "$1" "$2" "$3" "$4" "$5"' < $D/jobs_cpu.txt > $D/jobs_status_cpu.txt
wait
echo "finished $(date '+%F %T'); jobs $(cat $D/jobs_cpu.txt $D/jobs_gpu.txt | wc -l); failed $(cat $D/jobs_status_cpu.txt $D/jobs_status_gpu.txt | grep -c FAILED)" > $D/FINISHED
