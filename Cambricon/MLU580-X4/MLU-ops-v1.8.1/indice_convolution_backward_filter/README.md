# indice_convolution_backward_filter混合算子基准

2026-12-18完成独立BANG C自实现的修改与设备验收。使用物理2号MLU580-X4，12组FP32用例、官方与自实现共24条标签、120条计时批次。官方GTest复用此前同卡同清单已验收的12条标签、60条批次，本轮未重测GTest。

## 目录与结果入口

```text
indice_convolution_backward_filter/
├── cases.yaml              # 用例和计时协议
├── torch_/ref.py           # PyTorch数学参考
├── official_/kernel.cpp    # 官方API，单独编译official.so
├── official_/adapter.py    # 官方DPS入口
├── mlu_/kernel.mlu         # 角色选择并包含共享BANG C内核
├── mlu_/adapter.py         # 自实现DPS入口
├── test.py                # 正确性、性能、追踪、导出与验收
├── migration.json         # 当前已验收数据索引
└── results/
    ├── mixed-isolated-20261218-v2/ # 当前正式数据
    ├── mixed-isolated-20261218/    # 排版统一前已通过的试测
    ├── mixed-20261218-v2/          # 旧CNNL矩阵代理版本
    └── mixed-20261218-gtest/       # 官方GTest和CNPerf证据
```

从 [migration.json](migration.json) 读取当前结果， [acceptance.json](results/mixed-isolated-20261218-v2/acceptance.json) 为验收报告。旧 `cases.json` 、 `results/official.json` 和库级历史索引保留。

| 文件 | 用途 |
| --- | --- |
| `labels.jsonl` | 每case、每实现的延迟标签、误差和实际内核 |
| `observations.jsonl` | 5批原始计时，各100次调用 |
| `definitions/` 、 `solutions/` | 数学定义、独立实现源包、依赖与编译命令 |
| `workloads.jsonl` 、 `blob/` | 具体配置和不可变safetensors输入 |
| `traces.jsonl` | Definition、Solution、Workload和Evaluation关联 |
| `dispatch.chrome.json` | 独立设备活动追踪 |
| `custom-isolation.json` 、 `build.json` | ELF隔离证据、构建和源码指纹 |
| `device-monitor.jsonl` 、 `artifacts.sha256.json` | 运行进程监控和原始文件哈希 |

## 自实现的计算路径

 `mlu_/adapter.py` → `sparse_custom_runtime.py` → `custom.so` → 自写BANG C内核。公共计算源码为上级 `sparse_custom.h` ，每个算子通过 `ZCX_ROLE` 选择不同的矩阵整理和结果回写方式。自实现不调用MLU-OPS或CNNL算子API，没有官方回退。

每个偏移先执行 `zcx_sparse_gather` 将索引对应数据整理为两份矩阵，再执行 `zcx_sparse_matmul` ，最后通过 `zcx_sparse_scatter` 写回或累加；开始时由 `zcx_sparse_zero` 清零输出。矩阵内核自己分块和打包数据，使用NRAM存左矩阵及累加结果、WRAM存右矩阵，调用编译器矩阵指令原语 `__bang_matmul` 完成乘法，使用 `__bang_add` 累加K分块。tile固定为M=16、N=64、K=64，末块补零并只写有效元素。

官方对照通过 `official_/adapter.py` → `sparse_official_runtime.py` → `official.so` → 对应MLU-OPS API。官方源码与句柄初始化位于单独的 `sparse_official.h` 。自实现ELF直接依赖只有 `libcnrt.so` 和 `libc.so.6` ，无MLU-OPS/CNNL符号或传递依赖。旧 `sparse_native.h` 仅保留历史共库版本复现，当前构建不包含它。

全部标签有实际内核名称；自实现标签只允许 `zcx_sparse_*` 内核，并要求自己的矩阵乘与gather/scatter同时存在。这里依据代码和实际计算阶段验证矩阵加向量语义，未采集AIC/AIV利用率PMU，不能据此报告硬件单元利用率。

## 验收范围与限制

性能清单沿用12组FP32用例：N=8–256、CI=8或16、CO=16，单偏移恒等索引。官方与自实现共用完全相同的保存输入；CPU PyTorch提供正确性答案，同卡PyTorch提供参考延迟。支持连续FP32张量、int32索引、inverse=0、sub_m=0；每偏移有效pair为正且两侧索引分别唯一。 `counts` 为主机元数据，DPS签名为 `run(a, b, pairs, counts, output)` 。

另在独立进程检查三个自实现DPS入口，共48项：原36组，以及每算子4组双偏移、非恒等索引、部分有效pair、带符号输入和尾部尺寸。额外规格为(N, CI, CO)=(7, 3, 5)、(17, 17, 65)、(67, 65, 17)、(129, 8, 16)，覆盖跨M/N/K tile边界；额外样例只用于正确性，不计入性能标签。该进程阻止ctypes打开官方算子库，并确认未导入官方加载器。 [自实现审计](../results/mixed-isolated-adapter-audit-20261218.json) · [审计脚本](../results/mixed-isolated-adapter-audit-20261218.py)

官方DPS入口另外完成原36组设备检查。 [官方入口审计](../results/mixed-isolated-official-adapter-audit-20261218.json) 。PyTorch/torch_mlu仍用于张量、设备上下文、事件和参考计算，不宣称整个Python进程无框架依赖。

## 计时与标签

50次预热、5批各100次调用，MLU Graph捕获10次调用后每批重放10轮，设备事件计时。输入准备、主机到设备复制、输出分配、句柄及工作区建立、正确性检查在计时外；内核内部的gather、打包、矩阵乘和scatter全部计入。缓存不主动刷新，FP32的atol/rtol为0.003。正式计时与追踪分轮执行，测试前检查板卡空闲，运行时监控外部进程。

 `device_latency_us` 为5批均值的中位数； `device_mean_latency_us` 为5批均值的平均值，Trace的 `latency_ms` 为后者除1000。官方GTest独立保存，使用其自己的生成器和CNRT notifier，不与直接API标签合并。

| case | 官方API中位数（µs） | 自实现中位数（µs） |
| --- | ---: | ---: |
| prediction_indice_convolution_backward_filter_00_cc6de713 | 8.9400 | 111.9600 |
| prediction_indice_convolution_backward_filter_01_d93b0846 | 9.0200 | 139.1200 |
| prediction_indice_convolution_backward_filter_02_c7628750 | 9.3800 | 148.1400 |
| prediction_indice_convolution_backward_filter_03_9d9ea1ec | 9.3600 | 189.5300 |
| prediction_indice_convolution_backward_filter_04_0cdef6cf | 9.4000 | 227.6500 |
| prediction_indice_convolution_backward_filter_05_90229e49 | 9.4500 | 295.4300 |
| prediction_indice_convolution_backward_filter_06_2dddb72b | 9.5500 | 386.7300 |
| prediction_indice_convolution_backward_filter_07_cf277688 | 9.5100 | 513.3000 |
| prediction_indice_convolution_backward_filter_08_f709861e | 9.7900 | 714.9400 |
| prediction_indice_convolution_backward_filter_09_43029a2d | 9.7000 | 944.0300 |
| prediction_indice_convolution_backward_filter_10_8df1ae5b | 10.1500 | 1386.3100 |
| prediction_indice_convolution_backward_filter_11_54d51961 | 10.0500 | 1812.8500 |

当前自实现比官方慢。它使用固定tile、标量索引整理和数据打包，尚未进行流水、向量搬运或形状调优；这些标签代表当前具体实现，不能作为该算子或MLU580的性能上限。

## 复现

在仓库根目录运行，使用现有CNToolkit、MLU-OPS v1.8.1官方构建及torch_mlu环境。自实现编译仅链接CNRT；完整双实现评测仍需要官方库。

```bash
BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark" bash Cambricon/MLU580-X4/MLU-ops-v1.8.1/run_migration.sh indice_convolution_backward_filter 2 your-new-run

python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_filter/test.py --verify \
  Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_filter/results/mixed-isolated-20261218-v2
```

YAML指向兼容GTest的Prototxt并锁定SHA-256。 `--official-gtest-index` 仅复用清单和物理卡完全相同的已验收GTest轮。组织参考FlashInfer Trace，执行由本仓库MLU扩展完成，不宣称由上游CUDA执行器运行。
