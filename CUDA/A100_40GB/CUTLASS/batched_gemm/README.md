# CUTLASS Batched GEMM 基准

2026年12月11日在 **NVIDIA A100-PCIE-40GB** 物理0号卡上测试。使用CUTLASS v3.9.2、CUDA 12.6和Nsight Compute 2025.1.0。两组均为FP16输入、FP32累加及输出，形状64×128×128，CTA tile为128×128×32。共2条正式延迟标签、20批计时和6份硬件计数器报告。 [测试配置](cases.json) · [正式数据索引](results/official.json)

| 配置 | 设备侧延迟中位数（µs） | 有效吞吐（TFLOP/s） | 全卡平均SM活跃度 |
| --- | ---: | ---: | ---: |
| b2 | 8.351 | 0.502 | 1.44% |
| b32 | 8.504 | 7.891 | 22.79% |

每批预热50次，以CUDA Graph计时100次。每条标签取两轮共10批单次平均耗时的中位数。20批均通过 `reference_device` 验证。Nsight Compute另采每种配置3份报告。

## 数据入口

- [正式延迟标签](results/a100-40gb-batched-gemm-20261211/labels.csv) · [逐批计时](results/a100-40gb-batched-gemm-20261211/observations.csv)。
- [第一轮原始计时](results/a100-40gb-batched-gemm-20261211/timing/) · [第二轮原始计时](results/a100-40gb-batched-gemm-20261211/timing-confirm/)。
- [计数器汇总](results/a100-40gb-batched-gemm-20261211/profile/summary.json) · [Nsight Compute报告、CSV和日志](results/a100-40gb-batched-gemm-20261211/profile/)。
- [设备信息](results/a100-40gb-batched-gemm-20261211/device.csv) · [原始文件SHA-256清单](SHA256SUMS)。

## 复现

在本目录离线校验服务器原始文件，并从逐批记录重建正式标签。

```bash
sha256sum -c SHA256SUMS
python3 scripts/summarize-timing.py results/a100-40gb-batched-gemm-20261211
```

在Linux上复跑GPU实验时，将 `scripts/` 中的脚本和 `cases.json` 复制到同一个空目录。脚本按实测环境使用 `/usr/local/cuda-12.6` 编译，调用 `/usr/local/cuda-12.8/bin/ncu` 采集计数器，并使用物理0号A100 40GB。设备编号和安装路径不同的环境可在副本中设置对应值。

```bash
bash build.sh >build.log 2>&1
bash capture.sh all >capture.log 2>&1
printf '%s\n' "$?" >capture.exit
bash confirm-timing.sh >confirm.log 2>&1
python3 summarize-capture.py
```
