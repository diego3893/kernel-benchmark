# DCN输入与偏移梯度迁移与设备验收

2026-12-20在MLU580-X4完成12组配置、24条官方/自实现标签、120条计时批次。当前入口为 [migration.json](migration.json) ，验收报告为 [acceptance.json](results/mixed-review-20261220-v2/acceptance.json) 。

## 1 实现与范围

FP32连续NHWC张量；pad=1、stride=1、dilation=1、conv_group=deformable_group=im2col_step=1。输入反向为无mask路径，输出grad_input和grad_offset。

PyTorch数学参考位于 `torch_/ref.py` 。官方 `official.so` 调用锁定的MLU-OPS v1.8.1 API，自实现 `custom.so` 为独立BANG C，矩阵阶段使用 `__bang_matmul` ，M16/N64/K64，含分块累加与末块补零。自实现动态库实际仅依赖 `libcnrt.so` 和 `libc.so.6` ，没有MLU-OPS/CNNL符号或传递依赖。PyTorch/torch_mlu仍承担测试框架的张量与事件管理。

两条路径均通过本轮矩阵加向量调度检查。没有采集AIC/AIV利用率PMU，不以计算分类声称硬件利用率。

## 2 测试口径与证据

- 50次预热，5批，每批100次，MLU Graph与设备事件计时；标签取批次均值的中位数，Trace中的延迟取均值。
- 官方与自实现共用同一份保存输入，均与CPU参考核对；参考另在同卡计时。采样、分配和追踪在正式计时窗口外进行。
- 独立官方GTest保存同卡计时、正确性XML和CNPerf证据。本算子核验72份追踪原始文件，持续监控56份样本，外部进程样本为0。
- 独立进程DPS审计见 [审计目录](../results/mixed-review-audit-20261220/) ：官方、自实现各69项，覆盖59组性能配置及10项额外边界正确性样例。自实现审计禁止ctypes打开官方算子库，并检查未导入官方加载器。
- 额外样例包含DCN带符号输入、负偏移与非整块矩阵，以及注意力非方形多层、范围外采样和3/65通道；不计入性能标签。

本轮为正确性与数据完整性验收，初始自实现尚未优化。逐配置延迟比的中位数为自实现/官方=88.89，当前自实现较慢。现有配置不能代表所有shape、dtype或参数组合。

## 3 设备延迟

单位为微秒，完整逐批值见 [labels.jsonl](results/mixed-review-20261220-v2/labels.jsonl) 和 [observations.jsonl](results/mixed-review-20261220-v2/observations.jsonl) 。

| case_id | 官方 | 自实现 |
| --- | ---: | ---: |
| prediction_dcn_backward_data_00_94618d69 | 19.660 | 230.540 |
| prediction_dcn_backward_data_01_35778285 | 29.790 | 1114.760 |
| prediction_dcn_backward_data_02_2ce1dd60 | 18.270 | 367.420 |
| prediction_dcn_backward_data_03_447645ec | 21.240 | 1441.630 |
| prediction_dcn_backward_data_04_2586fa99 | 16.080 | 530.690 |
| prediction_dcn_backward_data_05_1ff1bce3 | 18.140 | 1993.780 |
| prediction_dcn_backward_data_06_b30481d5 | 14.580 | 850.780 |
| prediction_dcn_backward_data_07_514cdd6d | 18.010 | 3629.770 |
| prediction_dcn_backward_data_08_387ae4fb | 14.540 | 1806.300 |
| prediction_dcn_backward_data_09_d0b5a166 | 20.600 | 7033.830 |
| prediction_dcn_backward_data_10_ac5e50c4 | 16.700 | 5235.370 |
| prediction_dcn_backward_data_11_010553b4 | 24.650 | 17063.810 |

## 4 复现与离线验收

在服务器工作区加载环境后，从仓库根目录运行；卡号应替换为当前空闲卡。

```bash
source "$HOME/zcx-kernel-benchmark/env.sh"
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --operator mluops/dcn_backward_data --workspace "$HOME/zcx-kernel-benchmark" \
  --devices 0 --run-id new-run-id --all
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/dcn_backward_data/test.py \
  --verify Cambricon/MLU580-X4/MLU-ops-v1.8.1/dcn_backward_data/results/mixed-review-20261220-v2
```

结果组织参考FlashInfer Trace，执行器为本项目MLU扩展，上游FlashInfer CUDA执行器不直接支持该路径。旧历史结果与首次诊断轮均保留。
