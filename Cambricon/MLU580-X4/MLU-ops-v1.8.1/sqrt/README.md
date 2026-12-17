# sqrt逐算子基准

2026-12-17已完成迁移与设备验收，物理1号MLU580-X4测量。覆盖16组原始用例、FP32和FP16，两份实现共32条新格式标签；官方GTest另有16条验证标签。abs、sqrt均为向量算子，本次不计入3个AIC+AIV混合算子的目标。

## 目录与读取

```text
sqrt/
├── cases.yaml             # 迁移后的用例与评测参数
├── torch_/ref.py          # PyTorch参考，支持DPS输出
├── official_/adapter.py   # 官方MLU-OPS API入口
├── mlu_/kernel.mlu        # 独立BANG C向量实现
├── mlu_/adapter.py        # 自实现DPS入口
├── test.py                # 测试、导出及离线验收入口
├── migration.json         # 本算子新格式正式数据索引
├── cases.json             # 旧格式用例，保留用于历史结果
└── results/
    ├── migration-20261217-v2/     # 新格式正式结果
    ├── migration-20261217-gtest/  # 官方GTest及CNPerf证据
    └── migration-20261217/        # 首轮追踪解析失败的诊断记录
```

从 [migration.json](migration.json) 读取新格式结果； [acceptance.json](results/migration-20261217-v2/acceptance.json) 是完整验收报告。旧 `results/official.json` 仍指向12月7日的正式数据，库级 `results/current.json` 保留原数据集选择。

| 文件 | 内容 |
| --- | --- |
| [labels.jsonl](results/migration-20261217-v2/labels.jsonl) | 每个case、每个实现一条标签，含设备耗时、误差、内核名称 |
| [traces.jsonl](results/migration-20261217-v2/traces.jsonl) | Definition、Solution、Workload与Evaluation关联记录 |
| [workloads.jsonl](results/migration-20261217-v2/workloads.jsonl) | 具体N与输入safetensors引用；路径相对于该运行目录 |
| [observations.jsonl](results/migration-20261217-v2/observations.jsonl) | 每批原始设备计时与对应参考实现计时 |
| [dispatch.chrome.json](results/migration-20261217-v2/dispatch.chrome.json) | 独立追踪轮的CPU标记和真实设备内核事件 |
| [protocol.json](results/migration-20261217-v2/protocol.json) 、 [environment.json](results/migration-20261217-v2/environment.json) | 计时口径、物理卡、工具链与运行库 |
| [artifacts.sha256.json](results/migration-20261217-v2/artifacts.sha256.json) | 输入、追踪及结果原始文件哈希 |

## 计算与计时口径

每组用例先以相同CPU输入验证官方API和自实现，再在设备端测量。输入及输出精度、布局相同，输入张量保存为safetensors。参考实现的正确性基准在CPU计算，参考延迟则在同一张MLU上以PyTorch DPS接口测得。

两份实现和PyTorch参考均预热50次，图捕获10次调用，每批重放10次，共100次，测5批。MLU事件记录设备侧延迟，输入生成、显式复制、输出分配与正确性检查位于计时范围外。官方句柄和描述符预先创建；sqrt官方路径选择高精度计算。缓存复用，不主动清空。

标签的 `device_latency_us` 保留5个批次均值的中位数； `device_mean_latency_us` 是5个均值的平均值。FlashInfer式Trace的 `latency_ms` 使用平均值并换算为毫秒， `reference_latency_ms` 是同卡PyTorch参考平均耗时， `speedup_factor` 为二者之比。两种统计量分别记录，不能混为同一列。

官方GTest使用同一组规模、精度与输入分布进行独立验证，使用原CNRT notifier计时和独立CNPerf逐case追踪。GTest随机生成器与PyTorch生成器不同，因此GTest耗时单独保存；直接API与自实现的对照使用完全相同的safetensors输入。

运行前验证板卡空闲，运行时持续记录CNMon和进程父子关系，目标卡出现外部进程则拒绝验收。此次新格式全程监控无外部进程。追踪阶段与计时阶段分开，实际内核从活动事件读取。FP32使用atol/rtol=1e-5，FP16使用2e-3；官方GTest另沿用其DIFF1/DIFF2阈值。

## 实测结果

| case | N | dtype | 官方API（µs） | 自实现（µs） |
| --- | ---: | --- | ---: | ---: |
| sqrt_fp32_n257 | 257 | fp32 | 2.5100 | 9.9400 |
| sqrt_fp32_n4096 | 4096 | fp32 | 2.6000 | 9.9400 |
| sqrt_fp32_n16384 | 16384 | fp32 | 2.9800 | 10.2700 |
| sqrt_fp32_n65536 | 65536 | fp32 | 3.4200 | 11.3000 |
| sqrt_fp32_n262144 | 262144 | fp32 | 5.2700 | 15.5900 |
| sqrt_fp32_n1048576 | 1048576 | fp32 | 11.3300 | 32.5500 |
| sqrt_fp32_n1048579 | 1048579 | fp32 | 11.5100 | 32.4800 |
| sqrt_fp32_n4194304 | 4194304 | fp32 | 31.6900 | 94.4300 |
| sqrt_fp16_n257 | 257 | fp16 | 2.3900 | 9.8600 |
| sqrt_fp16_n4096 | 4096 | fp16 | 2.5700 | 9.8900 |
| sqrt_fp16_n16384 | 16384 | fp16 | 2.8700 | 10.3300 |
| sqrt_fp16_n65536 | 65536 | fp16 | 3.3400 | 11.2000 |
| sqrt_fp16_n262144 | 262144 | fp16 | 4.8000 | 15.0200 |
| sqrt_fp16_n1048576 | 1048576 | fp16 | 9.5100 | 29.9600 |
| sqrt_fp16_n1048579 | 1048579 | fp16 | 9.6100 | 29.9100 |
| sqrt_fp16_n4194304 | 4194304 | fp16 | 24.5900 | 82.6100 |

表中每个值是对应case的5批中位数。自实现是用于构建预测样本的初始向量版本，采用固定128个Block任务及4096元素分块，尚未做流水优化，当前耗时高于官方实现。所有结果均通过CPU参考、完整批次和内核追踪检查。

## 复现与验收

在仓库根目录运行，脚本自动加载工作区环境。需要已有MLU-OPS v1.8.1源码及构建、CNToolkit、CNPerf，以及含torch、torch_mlu、PyYAML、safetensors的Python环境。现有服务器使用 `.venv-flaggems/bin/python` ，safetensors安装在工作区 `tools/trace-python` 中；可用 `BENCH_MIGRATION_PYTHON` 更换解释器。

```bash
BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark" bash Cambricon/MLU580-X4/MLU-ops-v1.8.1/run_migration.sh sqrt 1 your-new-run

# 已有归档的离线验收：Python标准库即可，无需板卡
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/sqrt/test.py --verify \
  Cambricon/MLU580-X4/MLU-ops-v1.8.1/sqrt/results/migration-20261217-v2
```

 `cases.yaml` 是新入口的用例来源。官方GTest的兼容Prototxt及清单由该YAML生成到工作区临时构建目录，再复制到不可变运行快照，不修改历史 `cases.json` 。 `--official-gtest-index` 可复用用例、卡号完全相同的已验收GTest轮，本次v2复用了首轮已完成的GTest。

数据组织参考 [FlashInfer Trace规范](https://bench.flashinfer.ai/docs/flashinfer-trace)。MLU使用本仓库的BANG C构建和执行扩展，Solution提供签名为 `run(x, output)` 的DPS适配器及源码。上游FlashInfer CUDA执行器不直接支持MLU，本次没有宣称通过上游执行器测试。

首轮因同名CPU与GPU标记被同时匹配而拒绝发布，修复后只使用CPU `user_annotation` 关联设备事件。诊断保留，首轮输入通过 `input-aliases.json` 引用v2同哈希输入，避免重复存储。
