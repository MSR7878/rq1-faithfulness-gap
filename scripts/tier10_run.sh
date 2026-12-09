#!/usr/bin/env bash
# RQ1 Tier 10 (runs/rq1_tier10/PLAN.md): build the five planted-halogen variants, train 25 D-MPNNs, run the seven
# explainers, then score S2 / S3 / S4. GPU 1 only (GPU 0 stays free). Resumable: every stage skips finished work.
#   bash scripts/tier10_run.sh [stage]      stage in: build train sets expl fid score all (default all)
set -u
cd ~/rq1-faithfulness-gap
P=$HOME/.conda/envs/rq1/bin/python
D=runs/rq1_tier10
GPU_W=${GPU_W:-8}; CPU_W=${CPU_W:-10}; TRAIN_W=${TRAIN_W:-3}
WHAT=${1:-all}
mkdir -p $D/logs $D/S1
TRAIN_ARGS="--depth 3 --epochs 25 --batch-size 512 --hidden 256"
# 18 workers x torch's default thread count oversubscribes the 28 CPUs (load 300, GPU idle); cap every worker.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-2}

note() { echo "[$(date '+%F %T')] $*" | tee -a $D/logs/stages.log; }

run_t10() {   # one "<cmd> --unit U ..." job line
  tag=$(echo "$*" | sed 's/[^a-zA-Z0-9]\+/_/g')
  if CUDA_VISIBLE_DEVICES=$CVD $P -m src.analysis.tier10 $@ > $D/logs/$tag.log 2>&1; then echo "ok $tag"; else echo "FAILED $tag"; fi
}
train_one() {  # q s
  q=$1; s=$2; u="t10_p${q}_s${s}"; ck="$D/S1/ckpt_${u}.pt"
  if [ -f "$ck" ]; then echo "ok train_${u} (exists)"; return; fi
  if CUDA_VISIBLE_DEVICES=1 $P -u -m src.train.train --dataset bxaic_t10_p${q} --save "$ck" --seed $s --device cuda \
       $TRAIN_ARGS > $D/logs/train_${u}.log 2>&1; then echo "ok train_${u}"; else echo "FAILED train_${u}"; fi
}
export -f run_t10 train_one; export P D TRAIN_ARGS

stage_build() {
  note "build: planted variants"
  if [ -f data/bxaic/t10/planted.pt ]; then note "build: data/bxaic/t10/planted.pt exists -- skip"; return 0; fi
  CUDA_VISIBLE_DEVICES="" $P -u -m src.data.bxaic_shortcut build > $D/logs/build.log 2>&1 || { note "build FAILED"; return 1; }
  note "build done"
}
stage_train() {
  note "train: 25 units, $TRAIN_W workers, GPU 1"
  for q in 0 25 50 75 100; do for s in 0 1 2 3 4; do echo "$q $s"; done; done \
    | xargs -P $TRAIN_W -L 1 bash -c 'train_one $0 $1' > $D/jobs_status_train.txt
  note "train done; failed $(grep -c FAILED $D/jobs_status_train.txt)"
}
stage_sets() {
  note "sets + fills"
  for s in 0 1 2 3 4; do CVD="" run_t10 sets --seed $s; done > $D/jobs_status_sets.txt
  CVD="" $P -m src.analysis.tier10 jobs >> $D/logs/stages.log 2>&1
  for u in $($P -c "from src.analysis.tier10 import units; print(' '.join(units()))"); do CVD="" run_t10 fills --unit $u; done \
    >> $D/jobs_status_sets.txt
  note "sets done; failed $(grep -c FAILED $D/jobs_status_sets.txt)"
}
stage_expl() {
  note "explainers: GPU queue ($GPU_W workers) + GNNExplainer on CPU ($CPU_W workers)"
  CVD="" $P -m src.analysis.tier10 jobs >> $D/logs/stages.log 2>&1
  ( CVD="" xargs -P $CPU_W -L 1 bash -c 'run_t10 $@' _ < $D/jobs_cpu.txt > $D/jobs_status_cpu.txt ) &
  cpu_pid=$!
  # GNNShap's CUDA extension needs Tier 5's build environment (runs/rq1_tier5/patches.md); nothing is installed.
  # One GNNShap unit runs alone first so the extension compiles once, then the queue starts.
  export PATH=/opt/anaconda/pkgs/ninja-1.10.2-hff7bd54_1/bin:$PATH CC=gcc-9 CXX=g++-9 TORCH_CUDA_ARCH_LIST=7.0
  note "GNNShap: compiling the CUDA extension on one unit"
  CVD=1 run_t10 expl --unit t10_p0_s0 --method gnnshap > $D/jobs_status_gpu_warmup.txt
  CVD=1 xargs -P $GPU_W -L 1 bash -c 'run_t10 $@' _ < $D/jobs_gpu.txt > $D/jobs_status_gpu.txt
  wait $cpu_pid
  note "explainers done; failed $(cat $D/jobs_status_gpu.txt $D/jobs_status_cpu.txt | grep -c FAILED)"
}
stage_fid() {
  note "Fid (GPU 1, 4 workers)"
  CVD=1 xargs -P 4 -L 1 bash -c 'run_t10 $@' _ < $D/jobs_fid.txt > $D/jobs_status_fid.txt
  note "fid done; failed $(grep -c FAILED $D/jobs_status_fid.txt)"
}
stage_score() {
  note "GEA + S4 (CPU, $CPU_W workers)"
  CVD="" xargs -P $CPU_W -L 1 bash -c 'run_t10 $@' _ < $D/jobs_post.txt > $D/jobs_status_post.txt
  note "score done; failed $(grep -c FAILED $D/jobs_status_post.txt)"
}
export -f stage_build stage_train stage_sets stage_expl stage_fid stage_score

echo "start $(date '+%F %T') stage=$WHAT" > $D/STARTED
case $WHAT in
  build) stage_build ;;
  train) stage_train ;;
  sets)  stage_sets ;;
  expl)  stage_expl ;;
  fid)   stage_fid ;;
  score) stage_score ;;
  all)   stage_build && stage_train && stage_sets && stage_expl && stage_fid && stage_score ;;
  *) echo "unknown stage $WHAT"; exit 2 ;;
esac
echo "finished $(date '+%F %T') stage=$WHAT; failed $(cat $D/jobs_status_*.txt 2>/dev/null | grep -c FAILED)" > $D/FINISHED
