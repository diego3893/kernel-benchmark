# 算子性能预测基准

仓库保存开源算子的设备侧延迟、用例和原始记录。各套基准的 `results/official.json` 指向正式标签与逐批数据。

| 平台 | 实现与算子 | 正式标签 |
| --- | --- | ---: |
| NVIDIA A100 80GB PCIe | [CUTLASS](CUDA/A100_80GB/CUTLASS/README.md) GEMM、Batched GEMM | 60 |
| NVIDIA A100 80GB PCIe | [FlagGems](CUDA/A100_80GB/FlagGems/README.md) `mm` 、 `bmm` | 34 |
| NVIDIA A100 40GB PCIe | [CUTLASS Batched GEMM](CUDA/A100_40GB/CUTLASS/batched_gemm/README.md) b2、b32 | 2 |
| 寒武纪 MLU580-X4 | [MLU-OPS 1.8.1](Cambricon/MLU580-X4/MLU-ops-v1.8.1/README.md) `abs`、`sqrt`、`nms_rotated`、`ms_deform_attn_forward` | 216 |
| 寒武纪 MLU580-X4 | [FlagGems](Cambricon/MLU580-X4/FlagGems/README.md) `mm` 、 `bmm` | 34 |

A100 80GB正式数据来自物理1号卡，A100 40GB数据来自物理0号卡。MLU-OPS使用物理4–7号卡，MLU FlagGems的 `mm` 和 `bmm` 分别使用物理4号卡和5号卡。仓库共346条正式标签。A100 40GB的每条标签由两轮共10批计时汇总，其他标签各取5批，每批100次。设备侧延迟单位为µs，CUDA列名为 `latency_us` ，MLU列名为 `device_latency_us` 。

A100 40GB目录同时保存Batched GEMM的六份Nsight Compute报告和计数器汇总。 [A100 40GB正式数据索引](CUDA/A100_40GB/CUTLASS/batched_gemm/results/official.json)

MLU FlagGems的 `bmm` 因Triton参数兼容性使用上游提交 `b684fbc7` ，A100的 `bmm` 使用 `2f40eaf6` 。两边的用例清单相同。 [版本差异与复现说明](Cambricon/MLU580-X4/FlagGems/README.md)

MLU-OPS的首轮数据、空闲对照、原始GTest记录和复现说明位于同一目录。 [MLU-OPS正式数据索引](Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/official.json)
