# CUTLASS GEMM 基准

使用CUTLASS v3.9.2的 `cutlass_profiler` 测量物理1号NVIDIA A100 80GB PCIe，编译目标 `sm_80` ，工具链为CUDA 12.6。 [对应源码](https://github.com/NVIDIA/cutlass/tree/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e) · [Profiler说明](https://github.com/NVIDIA/cutlass/blob/v3.9.2/media/docs/cpp/profiler.md)

| 算子目录 | 正式标签 | 测量变量 |
| --- | ---: | --- |
| [gemm](gemm/results/official.json) | 42 | 8种 `M/N/K` 形状，FP32 SIMT、FP16和BF16 Tensor Core，代表形状对照3种tile |
| [batched_gemm](batched_gemm/results/official.json) | 18 | 3种形状，FP16、BF16，批量数2、8、32 |

A为行主序，B为列主序，C和D为列主序FP32。累加类型为FP32， `alpha=1` 、 `beta=0` 。每个用例的尺寸、对齐、tile和确切内核名见各算子目录的 `cases.json` 。

每批预热50次，使用CUDA Graph计时100次，复用同一个工作区。300批均通过 `reference_device` 校验。cuBLAS参考路径在本轮未执行，本轮未采集独立的cuBLAS延迟。正式目录保留Profiler CSV、原始日志、设备快照与监控。两类算子源自同一轮串行测量， `benchmark-pids.json` 记录整轮Profiler进程，用于区分其他GPU负载。

## 复现

在Linux主机上准备CUDA 12.6、CMake、Ninja、Python 3以及已获准使用的A100。将CUTLASS和FlagGems分别检出到工作区的 `sources/cutlass` 和 `sources/FlagGems` ，使用本仓库记录的提交。共享构建和运行脚本在上一级 `cuda/A100/` 。

```bash
cd cuda/A100
export BENCH_WORKSPACE=/absolute/path/to/workspace
bash build_cutlass.sh
DEVICE_INDEX=1 bash run.sh reproduction cutlass gemm
python3 summarize.py CUTLASS/gemm/results/reproduction
```

将 `gemm` 换为 `batched_gemm` 可运行批量用例。 `DEVICE_INDEX` 设为实际分配的A100物理卡号。 `summarize.py` 可在已有运行目录的副本上离线执行。 [原始诊断归档](diagnostics-a100-gemm-20261207.tar.gz)
