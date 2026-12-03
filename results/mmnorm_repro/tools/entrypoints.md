# 本机运行入口

这些脚本放在 `D:\rf_repro\tools`，此处保存副本。

## build_env.bat

```bat
@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29 >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
set "CUDA_HOME=%CUDA_PATH%"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set DISTUTILS_USE_SDK=1
%*
```

## mm.bat

```bat
@echo off
REM usage: mm.bat <cwd> <script.py> args...   (runs inside MSVC+CUDA env with monitoring)
call D:\rf_repro\tools\build_env.bat D:\conda_envs\mmnorm\python.exe -u D:\rf_repro\tools\run_monitored.py %*
```

## pipeline.sh

```bash
#!/bin/bash
# usage: pipeline.sh <name> <id> <los y/n> <subset> <ext> [seed]
# Stage1: official ImageProcessor via run_subset.py; stage2: sdf.py; stage3: isosurface_optimization.py (seeded).
# Code root: $MM_ROOT (default: float32-phase variant mmNorm_fast).
name=$1; id=$2; los=$3; subset=$4; ext=$5; seed=${6:-0}
MM_ROOT=${MM_ROOT:-D:/rf_repro/code/mmNorm_fast}
export MMNORM_SRC="$MM_ROOT/src"
DP=$(cygpath -w "$MM_ROOT/src/data_processing")
R=$(cygpath -w /c/Users/howie/Desktop/physicalinfo/results/mmnorm_repro)
MM=$(cygpath -w /d/rf_repro/tools/mm.bat)
L=/d/rf_repro/runs/logs/${name}_${los}${ext}
echo "[$(date +%H:%M:%S)] start $name $los $subset $ext root=$MM_ROOT"
cmd //c "$MM $DP $R\run_subset.py --name $name --id $id --is_los $los --subset $subset --ext $ext" > ${L}_s1.log 2>&1 || { echo "S1 FAIL $ext"; exit 1; }
cmd //c "$MM $DP sdf.py --name $name --id $id --is_los $los --ext $ext --overwrite_existing y" > ${L}_s2.log 2>&1 || { echo "S2 FAIL $ext"; exit 1; }
cmd //c "$MM $DP $R\run_seeded.py $seed isosurface_optimization.py --name $name --id $id --is_los $los --ext $ext --overwrite_existing y" > ${L}_s3.log 2>&1 || { echo "S3 FAIL $ext"; exit 1; }
echo "[$(date +%H:%M:%S)] PIPELINE DONE $name $los $subset $ext"
```

## queue2.sh（第一轮队列，stripLR 未跑完即停止）

```bash
#!/bin/bash
P=/d/rf_repro/tools/pipeline.sh
$P spoon 031 y full _fast 0
$P chips_can 001 y full _full 0
$P chips_can 001 y box:-0.07:0.0796:-1:1:17574 _stripL 0
$P chips_can 001 y box:0.0796:0.2282:-1:1:17574 _stripC 0
$P chips_can 001 y box:0.2282:0.378:-1:1:17574 _stripR 0
$P chips_can 001 y decim:2:2 _decim22 0
$P chips_can 001 y box:0.0424:0.2654:0.0853:0.3924 _boxC 0
$P chips_can 001 y box:-0.07:0.0796:-1:1:17574+box:0.0796:0.2282:-1:1:17574 _stripLC 0
$P chips_can 001 y box:-0.07:0.0796:-1:1:17574+box:0.2282:0.378:-1:1:17574 _stripLR 0
$P chips_can 001 n full _full 0
B=/d/rf_repro/data/mmnorm_sample/sample_data/031_spoon/robot_collected/180_180_180/exp2/los/processed/radars/77_ghz/sdf
for s in 1 2 3; do
  cp $B/sdf_fast.npz $B/sdf_fast_seed$s.npz
  cmd //c "D:\rf_repro\tools\mm.bat D:\rf_repro\code\mmNorm_fast\src\data_processing C:\Users\howie\Desktop\physicalinfo\results\mmnorm_repro\run_seeded.py $s isosurface_optimization.py --name spoon --id 031 --is_los y --ext _fast_seed$s --overwrite_existing y" > /d/rf_repro/runs/logs/spoon_y_fast_seed${s}_s3.log 2>&1
  echo "[$(date +%H:%M:%S)] PIPELINE DONE seed $s"
done
$P spoon 031 n full _fast 0
echo "QUEUE2 DONE $(date)"
```

## queue3.sh（等权合并、全孔径加权检查、NLOS、第 3 阶段种子）

```bash
#!/bin/bash
# Round-1 follow-up queue: union runs with uniform SAR group weighting, full-aperture weighting check, NLOS, stage-3 seeds.
P=/d/rf_repro/tools/pipeline.sh
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:512
export MMNORM_UNIFORM_GROUPS=1
$P chips_can 001 y box:-0.07:0.0796:-1:1:17574+box:0.0796:0.2282:-1:1:17574 _stripLC_u 0
$P chips_can 001 y box:-0.07:0.0796:-1:1:17574+box:0.2282:0.378:-1:1:17574 _stripLR_u 0
$P chips_can 001 y full _full_u 0
unset MMNORM_UNIFORM_GROUPS
$P chips_can 001 n full _full 0
B=/d/rf_repro/data/mmnorm_sample/sample_data/031_spoon/robot_collected/180_180_180/exp2/los/processed/radars/77_ghz/sdf
for s in 1 2 3; do
  cp $B/sdf_fast.npz $B/sdf_fast_seed$s.npz
  cmd //c "D:\rf_repro\tools\mm.bat D:\rf_repro\code\mmNorm_fast\src\data_processing C:\Users\howie\Desktop\physicalinfo\results\mmnorm_repro\run_seeded.py $s isosurface_optimization.py --name spoon --id 031 --is_los y --ext _fast_seed$s --overwrite_existing y" > /d/rf_repro/runs/logs/spoon_y_fast_seed${s}_s3.log 2>&1
  echo "[$(date +%H:%M:%S)] PIPELINE DONE seed $s"
done
echo "QUEUE3 DONE $(date)"
```
