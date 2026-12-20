# DCN权重与偏置梯度迁移与设备验收

2026-12-20在MLU580-X4完成12组配置、24条官方/自实现标签、120条计时批次。当前入口为 [migration.json](migration.json) ，验收报告为 [acceptance.json](results/mixed-review-20261220-v2/acceptance.json) 。

## 1 实现与范围

FP32连续NHWC张量；pad=1、stride=1、dilation=1、conv_group=deformable_group=im2col_step=1。权重反向接收mask，写入grad_weight和grad_bias。

PyTorch数学参考位于 `torch_/ref.py` 。官方 `official.so` 调用锁定的MLU-OPS v1.8.1 API，自实现 `custom.so` 为独立BANG C，矩阵阶段使用 `__bang_matmul` ，M16/N64/K64，含分块累加与末块补零。自实现动态库实际仅依赖 `libcnrt.so` 和 `libc.so.6` ，没有MLU-OPS/CNNL符号或传递依赖。PyTorch/torch_mlu仍承担测试框架的张量与事件管理。

两条路径均通过本轮矩阵加向量调度检查。没有采集AIC/AIV利用率PMU，不以计算分类声称硬件利用率。

## 2 测试口径与证据

- 50次预热，5批，每批100次，MLU Graph与设备事件计时；标签取批次均值的中位数，Trace中的延迟取均值。
- 官方与自实现共用同一份保存输入，均与CPU参考核对；参考另在同卡计时。采样、分配和追踪在正式计时窗口外进行。
- 独立官方GTest保存同卡计时、正确性XML和CNPerf证据。本算子核验72份追踪原始文件，持续监控39份样本，外部进程样本为0。
- 独立进程DPS审计见 [审计目录](../results/mixed-review-audit-20261220/) ：官方、自实现各69项，覆盖59组性能配置及10项额外边界正确性样例。自实现审计禁止ctypes打开官方算子库，并检查未导入官方加载器。
- 额外样例包含DCN带符号输入、负偏移与非整块矩阵，以及注意力非方形多层、范围外采样和3/65通道；不计入性能标签。

本轮为正确性与数据完整性验收，初始自实现尚未优化。逐配置延迟比的中位数为自实现/官方=116.46，当前自实现较慢。现有配置不能代表所有shape、dtype或参数组合。

## 3 设备延迟

单位为微秒，完整逐批值见 [labels.jsonl](results/mixed-review-20261220-v2/labels.jsonl) 和 [observations.jsonl](results/mixed-review-20261220-v2/observations.jsonl) 。

| case_id | 官方 | 自实现 |
| --- | ---: | ---: |
| prediction_dcn_backward_weight_00_0c056b24 | 10.300 | 175.400 |
| prediction_dcn_backward_weight_01_9e401f32 | 10.540 | 609.660 |
| prediction_dcn_backward_weight_02_c3b0c8d3 | 10.220 | 308.740 |
| prediction_dcn_backward_weight_03_95d41875 | 10.380 | 1120.090 |
| prediction_dcn_backward_weight_04_25b11a8e | 10.470 | 418.450 |
| prediction_dcn_backward_weight_05_e7fd284e | 10.790 | 1547.960 |
| prediction_dcn_backward_weight_06_99b5d8fc | 11.190 | 619.540 |
| prediction_dcn_backward_weight_07_1bb6a575 | 11.830 | 2284.000 |
| prediction_dcn_backward_weight_08_edee1d83 | 12.260 | 1532.710 |
| prediction_dcn_backward_weight_09_045717a2 | 13.370 | 5533.790 |
| prediction_dcn_backward_weight_10_a67f5067 | 14.730 | 4745.980 |
| prediction_dcn_backward_weight_11_9e014064 | 18.100 | 17723.521 |

## 4 复现与离线验收

在服务器工作区加载环境后，从仓库根目录运行；卡号应替换为当前空闲卡。

```bash
source "$HOME/zcx-kernel-benchmark/env.sh"
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --operator mluops/dcn_backward_weight --workspace "$HOME/zcx-kernel-benchmark" \
  --devices 0 --run-id new-run-id --all
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/dcn_backward_weight/test.py \
  --verify Cambricon/MLU580-X4/MLU-ops-v1.8.1/dcn_backward_weight/results/mixed-review-20261220-v2
```

结果组织参考FlashInfer Trace，执行器为本项目MLU扩展，上游FlashInfer CUDA执行器不直接支持该路径。旧历史结果与首次诊断轮均保留。
