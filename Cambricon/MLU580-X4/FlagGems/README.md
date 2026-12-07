# FlagGems MLU580-X4 矩阵乘基准

2026-12-07在寒武纪MLU580-X4上采集34条设备侧延迟标签和170批原始计时。每个用例的输出均通过PyTorch MLU参考校验，并单独追踪到实际执行的FlagGems内核。

| 算子 | 物理卡 | 正式标签 | 实际内核 | 延迟范围（µs） |
| --- | ---: | ---: | --- | ---: |
| [mm](mm/results/official.json) | 4 | 16 | `mm_kernel` | 2.660–179.580 |
| [bmm](bmm/results/official.json) | 5 | 18 | `bmm_kernel` | 3.230–30.170 |

## 本次 bmm 的版本差异

A100的 `mm` 和 `bmm` 以及MLU的 `mm` 都使用FlagGems提交 `2f40eaf6` 。该提交的寒武纪 `bmm` 在启动内核时传入 `task_type="block"` ，本机Triton `3.2.0+mlu1.7.2` 在JIT阶段报参数无法识别。因此，MLU的18条 `bmm` 延迟全部来自兼容的上游提交 `b684fbc7` 。直接运行该版本的寒武纪内核，未修改上游代码。 [mm源码](https://github.com/flagos-ai/FlagGems/blob/2f40eaf6f323327cf53b94f30f3a6c343149dcfa/src/flag_gems/runtime/backend/_cambricon/ops/mm.py) · [bmm源码](https://github.com/flagos-ai/FlagGems/blob/b684fbc78add740db16dd414cad75dd2d2105ae3/src/flag_gems/runtime/backend/_cambricon/ops/bmm.py) · [引入该参数的上游变更](https://github.com/flagos-ai/FlagGems/commit/2023ce18817232bcd7044cf363a933942559ff2a)

两平台的 `bmm` 按相同的用例ID、形状、批量、精度和布局对照，两边使用的后端和源码提交均不同。正式索引与每条标签的 `flaggems_commit` 字段均记录完整提交哈希。 [A100 FlagGems基准](../../../cuda/A100/FlagGems/README.md)

## 用例和计时

- 用例清单与A100 FlagGems逐字节一致，覆盖FP16、BF16，A为行主序、B为列主序、输出为行主序。 `mm` 测8种 `M/N/K` ， `bmm` 测3种 `M/N/K` 和批量2、8、32。MLU用例在CPU上以固定种子生成输入，A100用例使用CUDA随机数生成器。
- 每个用例通过正确性检查后预热50次。MLU Graph捕获10次调用，每批重放10次，用同一流中的两个MLU事件记录100次调用的平均耗时。 `device_latency_us` 为5批均值的中位数。正式记录的计时方法均为 `mlu_graph_events` 。
- 开跑前各卡分别连续3次满足0%利用率、0 MiB显存占用及无计算进程。正式运行期间约每秒采样一次CNMon，4号卡22次、5号卡13次，均未采到其他计算进程。
- `tuned_config` 记录上游自动选择的配置。 `mm` 记录 `BLOCK_M/N/K` 和 `SPLIT_K` ， `bmm` 记录 `TILE_M/N/K` 和 `GROUP_M` 。本次改变用例形状和批量，tile由各算子按上游配置自动选择。
- 五批均值的变异系数中位数为 `mm` 0.41%、 `bmm` 0.45%。FP16 `mm` 的128³用例最高，为7.89%，五批均值范围2.66–3.31 µs。

各正式索引链接标签、逐批JSONL、内核摘要、原始Chrome trace、环境和设备监控。首轮在空闲卡上的有效试跑与最新 `bmm` 的兼容性报错一并归档。 [原始诊断归档](diagnostics/first-pass-and-probe.tar.gz)

## 复现

正式测量环境使用Python 3.10、PyTorch `2.7.1+cpu` 、torch-mlu `1.29.2+torch2.7.1` 、寒武纪Triton `3.2.0+mlu1.7.2` 、Neuware 4.4.3及驱动6.5.47。将匹配的软件包安装到工作区的 `.venv-flaggems` ，在工作区准备两份上游源码并检出对应提交。可以从 [环境脚本示例](env.example.sh) 复制出工作区下的 `env-flaggems.sh` ，按实际安装路径配置。使用用户目录安装的运行时和系统头文件时，分别通过 `MLU_RUNTIME_LIB_DIR` 和 `MLU_SYSROOT` 指定位置。

```bash
export BENCH_WORKSPACE=/absolute/path/to/zcx-kernel-benchmark
export BENCH_FLAGGEMS="$BENCH_WORKSPACE/FlagGems"
bash run.sh replay mm 4
python3 summarize.py mm/results/replay

export BENCH_FLAGGEMS="$BENCH_WORKSPACE/FlagGems-legacy-bmm"
bash run.sh replay bmm 5
python3 summarize.py bmm/results/replay
```

卡号应使用当前空闲的物理卡号。脚本会记录选中的卡、源码提交和算子源码哈希。
