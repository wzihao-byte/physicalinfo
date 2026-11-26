#!/usr/bin/env bash
# Second, parallel training driver: only train + probe + summarize for the folds in $FOLDS.
# Safe alongside run_all.sh: train.py skips finished runs and runs locked by the other driver.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="C:/Users/howie/.conda/envs/CSI2PointCloud/python.exe"
LOG="$HERE/results/run_folds.log"
cd "$HERE/rfread"
for FOLD in ${FOLDS:-3 2}; do
  for SEED in 0 1 2; do
    for MOD in csi mm; do
      for OBJ in ce supcon random; do
        echo "[$(date +%T)] train $MOD $OBJ fold $FOLD seed $SEED" >> "$LOG"
        "$PY" train.py --mod $MOD --obj $OBJ --seed $SEED --fold $FOLD > "$HERE/results/train2_${MOD}_${OBJ}_f${FOLD}_s${SEED}.log" 2>&1 \
          || echo "FAILED train $MOD $OBJ $FOLD $SEED" >> "$LOG"
        tail -1 "$HERE/results/train2_${MOD}_${OBJ}_f${FOLD}_s${SEED}.log" >> "$LOG"
      done
    done
  done
  echo "[$(date +%T)] probing fold $FOLD" >> "$LOG"
  "$PY" probe.py >> "$LOG" 2>&1 || echo "FAILED probe $FOLD" >> "$LOG"
  "$PY" summarize.py > /dev/null 2>> "$LOG" || echo "FAILED summarize $FOLD" >> "$LOG"
  echo "[$(date +%T)] FOLD_DONE $FOLD (driver 2)" >> "$LOG"
done
echo "[$(date +%T)] DRIVER2_DONE" >> "$LOG"
