# 算子性能预测基准

## MLU-OPS v1.8.1迁移进度

MLU580-X4上的77个算子、930个用例均通过正确性检查。37个算子移植了官方BANG C内核，23个混合使用官方内核和本地实现，另17个因上游对应路径依赖CNNL、未找到公开计算内核，仍保留自实现。 详见 [逐算子迁移清单](Cambricon/MLU580-X4/MLU-ops-v1.8.1/BANGC_PORTS.md) 。

[当前归档official01](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/archive/official01/README.md) 保留本轮官方库与本地实现的实测结果。自实现基线对应标签 `self-implemented-migration` 和 [历史归档active02](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/archive/active02/README.md) 。

| 迁移状态 | 算子数 | 用例数 | 相对历史官方的绝对偏差中位数 | 相对同轮官方的绝对偏差中位数 | 与历史官方偏差≤10%的用例 |
|---|---:|---:|---:|---:|---:|
| 官方内核移植 | 37 | 450 | 3.04% | 1.36% | 332 |
| 混合移植 | 23 | 276 | 59.73% | 60.16% | 43 |
| 保留自实现 | 17 | 204 | 1710.30% | 1698.83% | 2 |
| 合计 | 77 | 930 | 17.41% | 16.02% | 377 |

按用例比较Kernel Active Time的P50，绝对偏差为 `abs(本地耗时 / 官方耗时 - 1) × 100%` 。采用官方代码的60个算子共726个用例，相对历史官方的绝对偏差中位数为9.01%。混合移植仍需优化清零、转置等本地步骤。

## MLU迁移算子并行采集

可用 `MLUOPS_SOURCE` 指定上游源码目录，用 `BENCH_SYSROOT` 指定交叉编译所需的系统根目录。

在已有寒武纪开发环境的服务器上，从本仓库根目录运行。默认工作区是仓库父目录，包含 `env.sh` 、上游源码及构建目录。可用 `BENCH_WORKSPACE` 更改。已有MLU-OPS 1.8.1库时直接启动，如需先编译上游库则加 `--build` 。每个算子的官方及自实现动态库在分配卡后分别构建。

```bash
bash run_mlu_active.sh --run-id official02 --devices 0 1 2 3
bash run_mlu_active.sh --run-id official02 --devices 0 1 2 3 --resume
```

第一行在0至3号卡上启动全量任务。中断或出现失败后才使用第二行，已完整通过的算子会跳过，其余算子整体重跑。若修改了已通过算子的代码或计时环境，应换新编号。启动器调用 `benchmark.py --platform mlu580-x4 --format active` ，直接调用Python入口前须加载环境，使父进程能执行cnmon。

- 默认扫描物理0至7号卡。可用 `--devices 4 5 6 7` 限定范围，或用 `--operator mluops/abs` 选择算子，可重复。通过 `--dry-run` 只打印任务计划。
- 每张卡同时运行一个算子，同一算子的两种实现顺序执行。调度依据是cnmon显示利用率和显存使用均为零、无关联进程。机器上的协作脚本通过文件锁互斥。长时间无卡可用时默认等待1800秒，可用 `--idle-timeout` 调整。
- 每组配置先与CPU参考比较。已验收套件沿用原容差，新增套件默认浮点绝对与相对容差均为1e-4，半精度为0.003，整数精确匹配。此处不重新运行上游GTest。
- 预热50次，保留5批各100次图重放的Event均值及其中位数。再用PyTorch MLU Profiler独立采集32次非重放、逐次同步调用。仅合并每次调用内设备Kernel区间，排除空隙及独立拷贝事件。主标签 `device_latency_us` 等于 `kernel_active_p50_us` 。同时保存P95、均值、极值、原始样本，以及每次调用的Kernel起点相对标记的微秒数、时长和名称。不开启PMU。
- 结果位于 `Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/active/<run-id>/` 。查看 `summary.json` 中的失败列表和 `labels.jsonl` 汇总，单算子目录含 `worker.log` 、状态、构建信息和分项记录。仅完整通过的算子进入总表。失败或超时返回非零状态。


## 其他复现入口

使用 `python3 benchmark.py --help` 查看参数。以下命令只列出待测任务。

```bash
python3 benchmark.py --platform mlu580-x4 --format flashinfer --dry-run
python3 benchmark.py --platform mlu580-x4 --dry-run
python3 benchmark.py --platform a100-80gb --dry-run
```

- [MLU-OPS上游构建和GTest](Cambricon/MLU580-X4/MLU-ops-v1.8.1/README.md)
- [MLU FlagGems](Cambricon/MLU580-X4/FlagGems/README.md)
- [A100 80GB CUTLASS](CUDA/A100_80GB/CUTLASS/README.md) 和 [FlagGems](CUDA/A100_80GB/FlagGems/README.md)
- [A100 40GB Batched GEMM](CUDA/A100_40GB/CUTLASS/batched_gemm/README.md)
