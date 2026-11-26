#!/usr/bin/env bash
# Sensitivity analysis: CSI shifted by +4 frames (0.4 s), lag estimated on fold-4 training subjects (align.py).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="C:/Users/howie/.conda/envs/CSI2PointCloud/python.exe"
LOG="$HERE/results/run_lag.log"
cd "$HERE/rfread"
for FOLD in ${FOLDS:-4}; do
  for SEED in 0 1 2; do
    for OBJ in ce supcon random; do
      echo "[$(date +%T)] train csiL4 $OBJ fold $FOLD seed $SEED" >> "$LOG"
      "$PY" train.py --mod csi --lag 4 --obj $OBJ --seed $SEED --fold $FOLD > "$HERE/results/train_csiL4_${OBJ}_f${FOLD}_s${SEED}.log" 2>&1 \
        || echo "FAILED train csiL4 $OBJ $FOLD $SEED" >> "$LOG"
      tail -1 "$HERE/results/train_csiL4_${OBJ}_f${FOLD}_s${SEED}.log" >> "$LOG"
    done
  done
  NAMES=$(for S in 0 1 2; do for O in ce supcon random; do echo -n "csiL4_${O}_f${FOLD}_s${S} "; done; done)
  "$PY" probe.py $NAMES >> "$LOG" 2>&1 || echo "FAILED probe lag $FOLD" >> "$LOG"
  echo "[$(date +%T)] LAG_FOLD_DONE $FOLD" >> "$LOG"
done
echo "[$(date +%T)] LAG_ALL_DONE" >> "$LOG"
