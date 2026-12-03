# mmNorm / MITO 复现环境与工程记录

## 本机位置

| 内容 | 路径 |
| --- | --- |
| 官方代码 | `D:\rf_repro\code\mmNorm`（`db0db5e`）、`D:\rf_repro\code\MITO_Codebase`（`e3d9936`） |
| float32 相位变体 | `D:\rf_repro\code\mmNorm_fast`（只改 `pi` 的类型，见下） |
| mmNorm 样例（spoon，Dropbox，11.7 GB zip，解压 14.4 GB） | `D:\rf_repro\data\mmnorm_sample\sample_data` |
| MITO 原始样例（chips can，Hugging Face，只取 77 GHz 与小文件，7.7 GB） | `D:\rf_repro\data\mito_raw_sample` |
| MITO 处理后数据子集（spoon 网格、相机掩膜、处理后图像） | `D:\rf_repro\data\mito_processed_subset` |
| 缓存、日志、图、监控记录 | `D:\rf_repro\runs`（`monitor.jsonl` 每次运行一行：墙钟、峰值内存、显存增量） |
| 论文全文与文本 | `D:\rf_repro\papers` |

两份样例通过目录联接挂到 `mmNorm\sample_data`。所有 pickle 在加载前用 `pickletools` 扫描，只引用 numpy 的数组重建类型。

## 软件

Conda 环境 `D:\conda_envs\mmnorm`：Python 3.10、numpy 1.24.3、torch 2.3.1+cu121、pycuda 2024.1（本机用 MSVC 14.29 与 CUDA 12.3 编译）、open3d 0.18、scikit-image 0.24、cc3d、trimesh 3.22.3。`ray_tracing` 扩展用 `TORCH_CUDA_ARCH_LIST=7.5` 原地编译。GPU 为 Quadro RTX 5000（16 GB，sm_75），内存 136 GB。

运行入口 `D:\rf_repro\tools\mm.bat <cwd> <script> args…`，先载入 MSVC 和 CUDA 环境，再由 `run_monitored.py` 记录资源。三阶段流水线见 `D:\rf_repro\tools\pipeline.sh`。

## 对官方代码的改动

| 位置 | 改动 | 原因 |
| --- | --- | --- |
| 四个 CUDA 源（含 Python 内嵌字符串） | 加 `typedef unsigned int uint;` | `uint` 来自 glibc，Windows 上 nvcc 报未定义 |
| 同上 | `const double pi` 改为 `__device__ const double pi` | MSVC 作宿主编译器时，设备代码不能使用宿主 `const double` |

数值类型与原代码相同。完整补丁见文末。

## 读代码时发现的工程问题

这些问题属于工程实现，不构成方法的科学局限。

- **mmNorm 未发布评价代码**。论文的 F 值、位置误差、真值对齐（深度图或 ICP 网格）都要自行实现。真值选法会大幅改变得分，详见报告。
- **第 3 阶段未设种子**：50 个损失天线由未设种子的 `torch.randperm` 抽取。spoon LOS 上种子 0–3 的结果完全相同，多分量物体尚未检验。`overwrite_existing=n` 分支引用未定义变量并调用保存函数，被 `try/except` 吞掉，所以总是重算。
- **等值面搜索的固定截断**：`tau_grid[15:]` 丢弃第一个分量的前 15 个候选。分量数 ≥ 3 时步长变为 2λ，候选不足 15 个，网格被截空，`argmin` 报错退出（本轮隔行抽稀时触发）。
- **第 3 阶段显存增长**：迭代中显存逐步上升，接近 16 GB 后每步从约 2.5 s 变为 30 s 以上。
- **SAR 归一化分组**：插值成像把测量按 32,768 次一组送入 GPU，每组除以自身测量数后再相加。spoon 的 57,090 次测量分成 32,768 与 24,322 两组，后一组每次测量权重高约 35%。作者发布的图像与这种加权一致（见报告）。子孔径实验改变分组，因此也改变权重。
- **内存**：第 1 阶段把全部 ADC 读成 complex128，spoon LOS 峰值常驻内存 43.5 GB。
- **MITO `robot_imager.py`**：读取未定义的 `args.angles`（已运行确认 `AttributeError`）；向 `GenericLoader` 传入不存在的 `mult_files` 参数；24 GHz 空场分支用 `int(obj_name) > '0210'` 比较整数和字符串。mmNorm 第 1 阶段自带 SAR，本轮不依赖这个入口。
- **扫描几何**：116 行，行距 3.87 mm（约 λ），行内间距 1.14 mm。4 个接收天线沿 x 相隔 λ/2，虚拟相位中心在 x 上构成 λ/4 等距网格，这就是论文所说的约 λ/4 采样。隔行抽取会在 x 上留下周期 2λ 的空缺。

## 补丁全文

```diff
diff --git a/src/data_processing/cuda/imaging_gpu.cu b/src/data_processing/cuda/imaging_gpu.cu
index 6c5a8a5..0e98ff2 100644
--- a/src/data_processing/cuda/imaging_gpu.cu
+++ b/src/data_processing/cuda/imaging_gpu.cu
@@ -1,7 +1,8 @@
 #include <cuda_runtime.h>
+typedef unsigned int uint; // [repro patch] uint is a glibc typedef; MSVC/nvcc on Windows lacks it

 #define SPEED_LIGHT 2.99792458e8
-const double pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;
+__device__ const double pi = /* [repro patch] host const double not usable in device code with MSVC host compiler */ 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;

 // For multiplying two complex numbers. Two functions for the real and imaginary results
 #define mult_r(a,b,c,d)(a*c-b*d)
diff --git a/src/data_processing/cuda/py_image_gpu.py b/src/data_processing/cuda/py_image_gpu.py
index b58a294..da90b48 100644
--- a/src/data_processing/cuda/py_image_gpu.py
+++ b/src/data_processing/cuda/py_image_gpu.py
@@ -55,9 +55,10 @@ class GPUThread(threading.Thread):
         try:
             mod = SourceModule("""
 #include <cuda_runtime.h>
+typedef unsigned int uint; // [repro patch] uint is a glibc typedef; MSVC/nvcc on Windows lacks it

 #define SPEED_LIGHT 2.99792458e8
-const double pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;
+__device__ const double pi = /* [repro patch] host const double not usable in device code with MSVC host compiler */ 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;

 // For multiplying two complex numbers. Two functions for the real and imaginary results
 #define mult_r(a,b,c,d)(a*c-b*d)
diff --git a/src/data_processing/cuda/py_sn_est_gpu.py b/src/data_processing/cuda/py_sn_est_gpu.py
index 90f61f3..7dc5952 100644
--- a/src/data_processing/cuda/py_sn_est_gpu.py
+++ b/src/data_processing/cuda/py_sn_est_gpu.py
@@ -63,11 +63,12 @@ class GPUThread(threading.Thread):
             mod = SourceModule("""
             // This file computes surface estimates on the GPU. This contains the bulk of the mmWave surface normal estimation process (e.g., Eq. 6 in the mmNorm paper)
 #include <cuda_runtime.h>
+typedef unsigned int uint; // [repro patch] uint is a glibc typedef; MSVC/nvcc on Windows lacks it



 #define SPEED_LIGHT 2.99792458e8
-const double pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;
+__device__ const double pi = /* [repro patch] host const double not usable in device code with MSVC host compiler */ 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;

 #define mult_r(a,b,c,d)(a*c-b*d)
 #define mult_i(a,b,c,d)(a*d+b*c)
diff --git a/src/data_processing/cuda/surface_normal_est.cu b/src/data_processing/cuda/surface_normal_est.cu
index feda8e6..ca35368 100644
--- a/src/data_processing/cuda/surface_normal_est.cu
+++ b/src/data_processing/cuda/surface_normal_est.cu
@@ -1,10 +1,11 @@
 // This file computes surface estimates on the GPU. This contains the bulk of the mmWave surface normal estimation process (e.g., Eq. 6 in the mmNorm paper)
 #include <cuda_runtime.h>
+typedef unsigned int uint; // [repro patch] uint is a glibc typedef; MSVC/nvcc on Windows lacks it



 #define SPEED_LIGHT 2.99792458e8
-const double pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;
+__device__ const double pi = /* [repro patch] host const double not usable in device code with MSVC host compiler */ 3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679;

 #define mult_r(a,b,c,d)(a*c-b*d)
 #define mult_i(a,b,c,d)(a*d+b*c)
```
