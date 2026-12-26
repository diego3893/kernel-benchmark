# 算子性能预测基准

## MLU迁移算子并行采集

[Active测试数据](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/archive/active01/README.md) 覆盖77个算子和930个用例。每个算子的自实现内核和启动代码都在自己的 `mlu_/kernel.mlu` 中。

本次整理将导出符号统一为 `bench_` 前缀。请重新构建动态库并使用新的运行编号。可用 `MLUOPS_SOURCE` 指定上游源码目录，用 `BENCH_SYSROOT` 指定交叉编译所需的系统根目录。历史测试记录中的工作区路径和符号名已统一，旧版构建指纹仅对应当时的源码和二进制文件。

在已有寒武纪开发环境的服务器上，从本仓库根目录运行。默认工作区是仓库父目录，包含 `env.sh` 、上游源码及构建目录。可用 `BENCH_WORKSPACE` 更改。已有MLU-OPS 1.8.1库时直接启动，如需先编译上游库则加 `--build` 。每个算子的官方及自实现动态库在分配卡后分别构建。

```bash
bash run_mlu_active.sh --run-id active01
bash run_mlu_active.sh --run-id active01 --resume
```

第一行启动全量任务。中断或出现失败后才使用第二行，已完整通过的算子会跳过，其余算子整体重跑。若修改了已通过算子的代码或计时环境，应换新编号。启动器调用 `benchmark.py --platform mlu580-x4 --format active` ，直接调用Python入口前须加载环境，使父进程能执行cnmon。

- 默认扫描物理0至7号卡。可用 `--devices 4 5 6 7` 限定范围，或用 `--operator mluops/abs` 选择算子，可重复。通过 `--dry-run` 只打印任务计划。
- 每张卡同时运行一个算子，同一算子的两种实现顺序执行。调度依据是cnmon显示利用率和显存使用均为零、无关联进程。机器上的协作脚本通过文件锁互斥。长时间无卡可用时默认等待1800秒，可用 `--idle-timeout` 调整。
- 每组配置先与CPU参考比较。已验收套件沿用原容差，新增套件默认浮点绝对与相对容差均为1e-4，半精度为0.003，整数精确匹配。此处不重新运行上游GTest。
- 预热50次，保留5批各100次图重放的Event均值及其中位数。再用PyTorch MLU Profiler独立采集32次非重放、逐次同步调用。仅合并每次调用内设备Kernel区间，排除空隙及独立拷贝事件。主标签 `device_latency_us` 等于 `kernel_active_p50_us` 。同时保存P95、均值、极值、原始样本，以及每次调用的Kernel起点相对标记的微秒数、时长和名称。不开启PMU。
- 结果位于 `Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/active/<run-id>/` 。查看 `summary.json` 中的失败列表和 `labels.jsonl` 汇总，单算子目录含 `worker.log` 、状态、构建信息和分项记录。仅完整通过的算子进入总表。失败或超时返回非零状态。历史索引保持独立。

仓库保存开源算子的设备侧延迟、用例和原始记录。各套基准的 `results/official.json` 指向正式标签与逐批数据。

| 平台 | 实现与算子 | 已归档延迟记录 |
| --- | --- | ---: |
| NVIDIA A100 80GB PCIe | [CUTLASS](CUDA/A100_80GB/CUTLASS/README.md) GEMM、Batched GEMM | 60 |
| NVIDIA A100 80GB PCIe | [FlagGems](CUDA/A100_80GB/FlagGems/README.md) `mm` 、 `bmm` | 34 |
| NVIDIA A100 40GB PCIe | [CUTLASS Batched GEMM](CUDA/A100_40GB/CUTLASS/batched_gemm/README.md) b2、b32 | 2 |
| 寒武纪 MLU580-X4 | [MLU-OPS 1.8.1](Cambricon/MLU580-X4/MLU-ops-v1.8.1/README.md) 77个算子、930组配置 | 1092 |
| 寒武纪 MLU580-X4 | [FlagGems](Cambricon/MLU580-X4/FlagGems/README.md) `mm` 、 `bmm` | 34 |

A100 80GB正式数据来自物理1号卡，A100 40GB数据来自物理0号卡。MLU-OPS使用物理4–7号卡，MLU FlagGems的 `mm` 和 `bmm` 分别使用物理4号卡和5号卡。仓库共1222条延迟记录。MLU-OPS的1092条标签均已包含实际内核追踪，新增876条已于2026-12-14完成CNPerf补采并通过完整性检查。A100 40GB的每条记录由两轮共10批计时汇总，其他各取5批，每批100次。设备侧延迟单位为µs，CUDA列名为 `latency_us` ，MLU列名为 `device_latency_us` 。

A100 40GB目录同时保存Batched GEMM的六份Nsight Compute报告和计数器汇总。 [A100 40GB正式数据索引](CUDA/A100_40GB/CUTLASS/batched_gemm/results/official.json)

MLU FlagGems的 `bmm` 因Triton参数兼容性使用上游提交 `b684fbc7` ，A100的 `bmm` 使用 `2f40eaf6` 。两边的用例清单相同。 [版本差异与复现说明](Cambricon/MLU580-X4/FlagGems/README.md)

MLU-OPS的当前总索引列出77个算子的用例、标签和逐批记录。首批4项有54组配置，在4张卡上分别测得216条标签。新增73项各有12组配置，由4张卡并行分担，合计876条标签。新增数据经过正确性校验，正式标签使用 `labels.with-traces.csv` ，保留原计时值并补齐实际内核名称。原始计时表、逐case的CNPerf报告及证据哈希均已归档，FFT使用Python直接DFT生成的参考值。初始样例、失败轮和补测日志也已归档。 [MLU-OPS当前总索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/current.json)

## 批量运行

2026-12-18已完成abs、sqrt及三个稀疏卷积混合算子的独立自实现修正。三个混合算子使用自写BANG C gather、矩阵分块与scatter，矩阵计算采用 `__bang_matmul` 指令原语；自实现独立编译、独立加载，无MLU-OPS/CNNL算子调用。三卡并行复测36组、72条标签、360条批次通过，另有48项自实现与36项官方DPS检查。旧CNNL矩阵代理版本保留历史，不再作为当前结果。 [迁移总索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/migration-current.json)

abs、sqrt隔离修正版已在0、1号卡并行复测：31组用例、62条标签、310条批次；另外31组自实现DPS入口检查通过。官方GTest复用12月17日同卡已验收数据。这些新格式记录不并入上表历史1222条。 [abs说明与验收](Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/README.md) · [sqrt说明与验收](Cambricon/MLU580-X4/MLU-ops-v1.8.1/sqrt/README.md)

新格式通过 `--format flashinfer` 选择，当前支持abs、sqrt和三个稀疏卷积混合算子，共67组、134条当前标签、670条批次。多卡并行分担算子；只有YAML和实现源码指纹均未变化且已验收时才跳过， `--all` 可重跑。MLU执行由本仓库扩展完成，参考FlashInfer Trace组织数据。

```bash
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --operator mluops/abs --operator mluops/sqrt --dry-run
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --workspace "$HOME/benchmark-workspace" --devices 0 1 \
  --operator mluops/abs --operator mluops/sqrt --all
```

在对应的Linux服务器上使用Python 3.9或以上版本。 `--workspace` 指向上游源码、构建目录和环境脚本所在的工作区，卡号是服务器上的物理卡号。

```bash
# 先看待测清单
python3 benchmark.py --platform a100-80gb --dry-run
python3 benchmark.py --platform mlu580-x4 --dry-run

# 在各自的服务器上运行
python3 benchmark.py --platform a100-80gb --devices 1 --workspace ~/cuda-workspace
python3 benchmark.py --platform mlu580-x4 --devices 0 1 2 3 4 5 6 7 --workspace ~/benchmark-workspace
```

- 默认运行有用例清单、且当前清单缺少完整结果的算子。新增或修改用例后会重跑该算子的整份清单，保证新一轮结果使用同一协议。 `--all` 包括已完成算子， `--operator mluops/abs` 可单独选一个算子。这两个选项可一起使用。
- `a100-40gb` 也支持批量计时，其新运行取10批。历史40GB结果的两轮交替计时及Nsight Compute采样仍由该目录原有脚本复现。
- MLU指定多张卡时，默认把待测算子分给各卡并行跑。每张卡同时只测一个算子，测完就领取下一个。每个算子的全部用例在分配到的卡上完成，卡号写入标签和运行索引。需要复现首轮逐卡重复测量时，加 `--replicate-mlu` ，并用 `--all` 重跑已完成算子。
- 新运行的MLU-OPS统一采用“计时→独立CNPerf逐case追踪→完整验收→发布本轮索引”。计时阶段关闭GTest CNPAPI追踪，启动前检查CNPerf是否可用。追踪使用原卡、原输入快照和相同构建，正式标签指向 `labels.with-traces.csv` ，原 `labels.csv` 及逐批计时保留。计时和追踪均检查板卡空闲；追踪失败时保留记录，不发布不完整索引。
- 首次构建或更换内核集合时可加 `--build` 。CUDA的上游源码、FlagGems环境和MLU的CNToolkit/CNNL仍按各目录的复现说明准备。MLU FlagGems默认读取工作区的 `env-flaggems.sh` ， `bmm` 默认使用 `FlagGems-legacy-bmm` ，分别可用 `BENCH_FLAGGEMS_ENV` 和 `BENCH_FLAGGEMS_BMM` 指定其他路径。
- 每个算子的 `results/<run-id>/` 保存该轮用例快照、逐批数据、标签和汇总。跑完校验后生成本轮 `index.json` ，首次成功的算子也会生成 `results/official.json` 。已有正式索引继续指向原结果。单个算子运行失败会保留日志并继续其他算子，整批以非零状态退出。

若某轮计时已完成、只有内核追踪失败，可在仓库根目录执行下列命令恢复，无需重新计时。将目录名和卡号换为失败轮的实际值；卡号必须覆盖该轮原物理卡。程序自动加载工作区的 `env.sh` ，也可用 `BENCH_ENV` 指定环境脚本。已完成且哈希匹配的证据会复用。

```bash
python3 benchmark.py --platform mlu580-x4 --trace-only \
  --trace-run Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/results/your-run-id \
  --workspace "$HOME/benchmark-workspace" --devices 4
```

恢复成功后更新该轮 `index.json` 。已有正式索引仅在指向同一运行时同步更新，其他历史正式轮及总索引 `results/current.json` 保持原选择。加 `--trace-probe` 可先探测一个case，探测不发布索引。不带 `--trace-run` 的 `--trace-only` 沿用总索引补采模式。

## MLU-OPS按算子读取

每个算子目录有自己的 `cases.json` 和正式索引。此前216条标签已按算子拆分，逐批表的 `raw_xml` 可从所属运行目录追溯到原始GTest XML。

| 算子 | 标签 / 批次 | 逐算子入口 |
| --- | ---: | --- |
| `abs` | 60 / 300 | [正式索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/results/official.json) |
| `sqrt` | 64 / 320 | [正式索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/sqrt/results/official.json) |
| `nms_rotated` | 48 / 240 | [正式索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/nms_rotated/results/official.json) |
| `ms_deform_attn_forward` | 44 / 220 | [正式索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/ms_deform_attn_forward/results/official.json) |

接入其他MLU-OPS GTest算子时，在同一库目录创建 `<算子>/cases.json` ，沿用现有字段，并填写 `api` 和 `source_dir` 。把Prototxt放入共享的 `cases/<算子>/test_case/` ，确保 `case_id` 与文件名一致，再使用 `--build` 将该算子编入GTest。CUDA和FlagGems的现有测量器接收已支持算子的新增用例，新增调用接口时需要对应的测量实现。
