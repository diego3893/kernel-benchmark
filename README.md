# 算子性能预测基准

仓库保存开源算子的设备侧延迟、用例和原始记录。每个算子目录的 `results/official.json` 指向正式标签与逐批数据。

| 平台 | 实现与算子 | 正式标签 |
| --- | --- | ---: |
| NVIDIA A100 80GB PCIe | [CUTLASS](cuda/A100/CUTLASS/README.md) GEMM、Batched GEMM | 60 |
| NVIDIA A100 80GB PCIe | [FlagGems](cuda/A100/FlagGems/README.md) `mm`、`bmm` | 34 |
| 寒武纪 MLU580-X4 | [MLU-OPS](Cambricon/MLU580-X4/MLU-ops/README.md)、[FlagGems](Cambricon/MLU580-X4/FlagGems/README.md) | 目录预留 |

A100正式数据来自物理1号卡。每个用例采集五批，每批100次。预测标签 `latency_us` 为五个批次平均设备侧延迟的中位数，单位为µs。94条正式标签均通过正确性检查。

此前的寒武纪 MLU-OPS 实测数据可在原仓库查看。 [MLU-ops-benchmark](https://github.com/diego3893/MLU-ops-benchmark)
