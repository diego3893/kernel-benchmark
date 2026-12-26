# CUTLASS GEMM 基准

使用CUTLASS v3.9.2的 `cutlass_profiler` 测量物理1号NVIDIA A100 80GB PCIe，编译目标 `sm_80` ，工具链为CUDA 12.6。 [对应源码](https://github.com/NVIDIA/cutlass/tree/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e) · [Profiler说明](https://github.com/NVIDIA/cutlass/blob/v3.9.2/media/docs/cpp/profiler.md)

## 复现

在Linux主机上准备CUDA 12.6、CMake、Ninja、Python 3以及已获准使用的A100。将CUTLASS和FlagGems分别检出到工作区的 `sources/cutlass` 和 `sources/FlagGems` ，使用本仓库记录的提交。共享构建和运行脚本在上一级 `CUDA/A100_80GB/` 。

```bash
cd CUDA/A100_80GB
export BENCH_WORKSPACE=/absolute/path/to/workspace
bash build_cutlass.sh
DEVICE_INDEX=1 bash run.sh reproduction cutlass gemm
python3 summarize.py CUTLASS/gemm/results/reproduction
```

将 `gemm` 换为 `batched_gemm` 可运行批量用例。 `DEVICE_INDEX` 设为实际分配的A100物理卡号。 `summarize.py` 可在已有运行目录的副本上离线执行。
