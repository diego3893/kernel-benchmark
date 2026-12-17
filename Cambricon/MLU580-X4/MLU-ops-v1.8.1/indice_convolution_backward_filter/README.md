# indice_convolution_backward_filter混合算子基准

2026-12-18完成MLU580-X4迁移与验收。使用物理2号卡，12组原始用例、官方API与自实现共24条标签、120条批次；官方GTest另有12条标签和60条批次。

## 格式与文件

```text
indice_convolution_backward_filter/
├── cases.yaml            # 用例及协议
├── torch_/ref.py         # 稀疏卷积PyTorch数学参考
├── official_/adapter.py  # 官方MLU-OPS DPS入口
├── mlu_/kernel.mlu       # 独立实现入口
├── mlu_/adapter.py       # 自实现DPS入口
├── test.py               # 计时、导出与验收
├── migration.json        # 新格式正式索引
└── results/
    ├── mixed-20261218-v2/     # 正式新格式数据
    ├── mixed-20261218-gtest/  # 官方GTest及CNPerf证据
    └── mixed-20261218/        # 首轮监控拒绝记录
```

新格式从 [migration.json](migration.json) 读取，验收报告为 [acceptance.json](results/mixed-20261218-v2/acceptance.json) 。旧 `cases.json` 、旧 `results/official.json` 及库级历史总索引保留原选择。

| 文件 | 内容 |
| --- | --- |
| `labels.jsonl` | 每case、每实现的延迟、误差及实际内核 |
| `observations.jsonl` | 5批原始设备均值，每批100次 |
| `definitions/` 、 `solutions/` | 数学定义、实现入口、源码与依赖 |
| `workloads.jsonl` 、 `blob/` | 具体形状及所有输入的safetensors |
| `traces.jsonl` | Definition、Workload、Solution、Evaluation关联 |
| `dispatch.chrome.json` | 与计时分离的设备活动追踪 |
| `device-monitor.jsonl` | 直接API测试期间的CNMon及进程归属 |
| `artifacts.sha256.json` | 输入、追踪和结果哈希 |

## 混合计算与实现边界

按照本项目C为矩阵计算、V为向量计算的定义，本算子包含矩阵乘法及索引整理。官方源码位置为 `kernels/sparse_conv/indice_convolution_backward_filter` 。原始追踪同时出现 `MLUMatMul*` 与GatherNd/ScatterNd等向量阶段；自实现出现 `zcx_sparse_gather` 、 `MLUMatMul*` 、 `zcx_sparse_scatter` 。全部24条标签均检查两类活动存在。此处验证计算阶段，不是AIC/AIV硬件利用率的PMU测量。

自实现是独立BANG C gather/scatter/zero加CNNL FP32 MatMul的组合，TF32关闭；没有调用MLU-OPS算子完成自实现路径，也不宣称手写了矩阵乘法内核。共享代码在上级 `sparse_native.h` 和 `sparse_migration.py` 。初始版本以可解释、可复现为目标，未优化GDRAM标量访问，当前比官方API慢。

本轮性能清单使用既有12组FP32用例，N=8–256，CI=8或16，CO=16，单卷积偏移且恒等索引。覆盖范围有限，不代表全部稀疏卷积场景。额外设备入口审计覆盖N=7、17、33，双偏移、非恒等置换、部分有效索引、跨偏移累加及带符号输入，三算子合计90项检查通过；这些额外正确性检查不计入72条性能标签。 [入口审计](../results/mixed-adapter-audit-20261218.json)

目前仅支持FP32连续张量、inverse=0、sub_m=0、每偏移存在正数量有效pair，且同一偏移内两侧索引各自唯一。 `counts` 为主机元数据，入口签名为 `run(a, b, pairs, counts, output)` ；counts使用Python整数列表或CPU int64张量。

## 计时与正确性

每例官方API与自实现共享完全相同的保存输入。CPU PyTorch参考提供正确性答案，参考耗时在同卡MLU上测量。50次预热、5批各100次、MLU Graph捕获10次并重放10轮，设备事件计时；分配、输入准备和正确性检查在计时外，句柄、描述符、矩阵算法选择及工作区预先建立。缓存不主动刷新。FP32统一atol/rtol=0.003，记录实际最大绝对与相对误差。

 `device_latency_us` 为5批均值的中位数，Trace的 `latency_ms` 为5批均值的平均值除1000。 `reference_latency_ms` 使用同卡PyTorch参考均值， `speedup_factor` 为参考耗时除实现耗时。所有原始批次保留。

官方GTest以同形状、同精度及输入分布独立校验，仍使用其原生成器和CNRT notifier，因此不将GTest标签与直接API标签合并。GTest和CNPerf有空闲卡门禁；直接API阶段另有持续进程监控，无外部进程污染。

## 实测标签

| case | 官方API中位数（µs） | 自实现中位数（µs） |
| --- | ---: | ---: |
| prediction_indice_convolution_backward_filter_00_cc6de713 | 8.9800 | 63.2300 |
| prediction_indice_convolution_backward_filter_01_d93b0846 | 9.0900 | 68.7200 |
| prediction_indice_convolution_backward_filter_02_c7628750 | 9.3400 | 71.2600 |
| prediction_indice_convolution_backward_filter_03_9d9ea1ec | 9.4700 | 80.3300 |
| prediction_indice_convolution_backward_filter_04_0cdef6cf | 9.4800 | 88.7500 |
| prediction_indice_convolution_backward_filter_05_90229e49 | 9.5000 | 104.0000 |
| prediction_indice_convolution_backward_filter_06_2dddb72b | 9.5800 | 124.1900 |
| prediction_indice_convolution_backward_filter_07_cf277688 | 9.5500 | 149.8200 |
| prediction_indice_convolution_backward_filter_08_f709861e | 9.7900 | 195.3100 |
| prediction_indice_convolution_backward_filter_09_43029a2d | 9.7200 | 246.9100 |
| prediction_indice_convolution_backward_filter_10_8df1ae5b | 10.1200 | 337.4000 |
| prediction_indice_convolution_backward_filter_11_54d51961 | 10.0500 | 436.4200 |

## 运行与离线验收

在仓库根目录运行，使用已有CNToolkit/CNNL、MLU-OPS v1.8.1构建和torch_mlu环境。与abs、sqrt一样使用工作区 `.venv-flaggems` 和 `tools/trace-python` 中的safetensors。

```bash
BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark" bash Cambricon/MLU580-X4/MLU-ops-v1.8.1/run_migration.sh indice_convolution_backward_filter 2 your-new-run

python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_filter/test.py --verify \
  Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_filter/results/mixed-20261218-v2
```

YAML清单指向兼容GTest的Prototxt并锁定SHA-256，测试时复制到不可变快照。修改输入需同时生成匹配的Prototxt和指纹。 `--official-gtest-index` 仅复用清单和物理卡完全相同的已验收GTest轮。首次尝试在GTest结束后因CNMon/进程表快照竞争误判刚退出的子进程，程序拒绝发布；正式v2在独立GTest结束且卡空闲后启动直接API监控，保留失败记录。

组织方式参考FlashInfer Trace，使用MLU扩展执行器，未宣称由上游FlashInfer CUDA执行器运行。
