#!/usr/bin/env bash
# Layer-1 experiment driver. Fold 4 (= official MM-Fi cross_subject_split) first, then folds 0-3.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="C:/Users/howie/.conda/envs/CSI2PointCloud/python.exe"
CACHE=/d/datasets/mmfi/readout_cache
LOG="$HERE/results/run_all.log"
cd "$HERE/rfread"
echo "[$(date +%T)] waiting for cache" >> "$LOG"
until [ -f $CACHE/E01/done.flag ] && [ -f $CACHE/E02/done.flag ] && [ -f $CACHE/E03/done.flag ] && [ -f $CACHE/E04/done.flag ]; do sleep 20; done
echo "[$(date +%T)] cache ready" >> "$LOG"
"$PY" features.py >> "$LOG" 2>&1 || echo "FAILED features" >> "$LOG"
"$PY" align.py >> "$LOG" 2>&1 || echo "FAILED align" >> "$LOG"
for FOLD in ${FOLDS:-4 0 1 2 3}; do
  for SEED in 0 1 2; do
    for MOD in csi mm; do
      for OBJ in ce supcon random; do
        echo "[$(date +%T)] train $MOD $OBJ fold $FOLD seed $SEED" >> "$LOG"
        "$PY" train.py --mod $MOD --obj $OBJ --seed $SEED --fold $FOLD > "$HERE/results/train_${MOD}_${OBJ}_f${FOLD}_s${SEED}.log" 2>&1 \
          || echo "FAILED train $MOD $OBJ $FOLD $SEED" >> "$LOG"
        tail -1 "$HERE/results/train_${MOD}_${OBJ}_f${FOLD}_s${SEED}.log" >> "$LOG"
      done
    done
  done
  echo "[$(date +%T)] probing fold $FOLD" >> "$LOG"
  "$PY" probe.py >> "$LOG" 2>&1 || echo "FAILED probe $FOLD" >> "$LOG"
  "$PY" summarize.py > /dev/null 2>> "$LOG" || echo "FAILED summarize $FOLD" >> "$LOG"
  echo "[$(date +%T)] FOLD_DONE $FOLD" >> "$LOG"
done
echo "[$(date +%T)] ALL_DONE" >> "$LOG"
