# 算子性能预测基准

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

2026-12-18已新增3个混合算子迁移： [稀疏卷积正向](Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_forward/README.md) 、 [输入梯度反向](Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_data/README.md) 、 [滤波器梯度反向](Cambricon/MLU580-X4/MLU-ops-v1.8.1/indice_convolution_backward_filter/README.md) 。各12组配置，新增72条官方/自实现标签和360条计时批次；实际追踪均包含矩阵及向量阶段。自实现使用独立BANG C向量阶段与CNNL矩阵乘，矩阵核心依赖已明确标注。 [迁移总索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/migration-current.json)

abs、sqrt已迁移到逐算子YAML用例、PyTorch参考、官方DPS入口和独立BANG C实现。新格式另有62条标签及310条计时批次，官方GTest新轮另有31条标签；这些记录不并入上表的历史1222条记录。 [abs迁移与验收](Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/README.md) · [sqrt迁移与验收](Cambricon/MLU580-X4/MLU-ops-v1.8.1/sqrt/README.md)

新格式通过 `--format flashinfer` 选择，当前支持abs、sqrt和上述3个混合算子。多个指定MLU卡并行分担算子，每个算子验证官方和自实现。默认跳过YAML未变化且已验收的结果， `--all` 可重跑。数据组织参考FlashInfer Trace，MLU设备执行由本仓库适配，入口不依赖上游FlashInfer CUDA执行器。

```bash
python3 benchmark.py --platform mlu580-x4 --format flashinfer --dry-run
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --workspace "$HOME/zcx-kernel-benchmark" --devices 0 1 --all
```

在对应的Linux服务器上使用Python 3.9或以上版本。 `--workspace` 指向上游源码、构建目录和环境脚本所在的工作区，卡号是服务器上的物理卡号。

```bash
# 先看待测清单
python3 benchmark.py --platform a100-80gb --dry-run
python3 benchmark.py --platform mlu580-x4 --dry-run

# 在各自的服务器上运行
python3 benchmark.py --platform a100-80gb --devices 1 --workspace ~/zcx-cuda-benchmark
python3 benchmark.py --platform mlu580-x4 --devices 0 1 2 3 4 5 6 7 --workspace ~/zcx-kernel-benchmark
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
  --workspace "$HOME/zcx-kernel-benchmark" --devices 4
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
