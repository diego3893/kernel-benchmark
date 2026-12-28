# MLU-OPS 1.8.1

MLU580-X4上的77个算子、930个用例均通过正确性检查。37个算子移植了官方BANG C内核，23个混合使用官方内核和本地实现，另17个因上游对应路径依赖CNNL、未找到公开计算内核，仍保留自实现。 参见 [迁移清单](BANGC_PORTS.md) 和 [official01实测归档及历史对比](results/archive/official01/README.md) 。

在仓库根目录运行 `bash run_mlu_active.sh --run-id official02 --devices 0 1 2 3` 可测试全部77个算子。环境和计时细节见 [运行说明](../../../README.md) 。

每个算子目录保留 `cases.json` 、本地实现 `mlu_/kernel.mlu` 、官方入口 `official_/kernel.cpp` 和参考实现 `torch_/ref.py` 。调度器根据 [通用适配器清单](local_ports.json) 和各算子的 `cases.yaml` 识别两类测试，首次运行无需历史结果。

## 上游构建和GTest



实测服务器使用Ubuntu 22.04.4、MLU驱动6.5.47、CNToolkit 4.7.2、CNNL 2.1.829及 `mtp_613` 构建目标。运行已有的GTest只依赖兼容的Cambricon运行环境以及Bash、Python 3、Git、 `cnmon` 和 `cncc` 。厂商SDK、驱动和上游构建产物由测试机提供。

通过 `BENCH_WORKSPACE` 指定存放Neuware环境、MLU-OPS源码和构建产物的外部工作区。脚本默认读取该工作区的 `env.sh` ，使用 `mlu-ops-v1.8.1` 源码和 `.checks/mlu-ops-v1.8.1-configure` 构建。以下命令从统一仓库根目录开始。

```bash
cd Cambricon/MLU580-X4/MLU-ops-v1.8.1
export BENCH_WORKSPACE="$HOME/benchmark-workspace"
DEVICES='4 5 6 7' REQUIRE_IDLE=1 TRACE_KERNELS=0 RUN_ID=reproduction bash run.sh
```

在另一台Linux主机上，先准备Cambricon驱动、可用的CNToolkit/CNNL和构建依赖，包括CMake、GCC、 `pkg-config` 、fmt、Eigen3、Protobuf及LibXML2的开发文件。用 `BENCH_ENV` 指定自己的环境文件，向脚本提供 `NEUWARE_HOME` 和适当的 `PATH` 、 `LD_LIBRARY_PATH` ，并确保CNNL头文件和库对CMake可见。本次用户态工具目录也可通过 `BENCH_SYSROOT` 、 `BENCH_FMT_DIR` 和 `CAMBRICON_GCC_TOOLCHAIN` 提供。 `MLUOPS_SOURCE` 、 `MLUOPS_BUILD` 可覆盖两个默认路径。

```bash
export BENCH_WORKSPACE=/absolute/path/to/mlu-workspace
export BENCH_ENV=/absolute/path/to/mlu-env.sh
bash build_upstream.sh
DEVICES='0 1 2 3' REQUIRE_IDLE=1 TRACE_KERNELS=0 RUN_ID=reproduction bash run.sh
```

用 `DEVICES` 指定当前空闲且可用的物理卡。 `BATCHES` 、 `REPEAT` 和 `WARMUP_REPEAT` 可用于短跑，改动后会保存在该次运行的 `protocol.txt` 。需要单独采集内核调度日志时，对所选卡分别运行 `TRACE_CARD=4 REQUIRE_IDLE=1 bash trace_dispatch.sh results/reproduction` ，再用 `python3 summarize.py results/reproduction` 汇总。通常直接使用已归档的用例。需要独立核对时可用 `python3 generate_cases.py new-cases` 生成一份，再对照 `cases/` 。
