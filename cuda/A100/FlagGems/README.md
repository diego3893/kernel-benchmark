# FlagGems CUDA 矩阵乘基准

在物理1号NVIDIA A100 80GB PCIe上测量FlagGems的CUDA后端。使用PyTorch 2.9.0、CUDA 12.8和Triton 3.5.0的运行环境。 [对应源码](https://github.com/flagos-ai/FlagGems/tree/2f40eaf6f323327cf53b94f30f3a6c343149dcfa)

| 算子目录 | 正式标签 | 实际内核 |
| --- | ---: | --- |
| [mm](mm/results/official.json) | 16 | `mm_kernel_general` |
| [bmm](bmm/results/official.json) | 18 | `bmm_kernel` |

使用FP16和BF16。A为行主序，B为列主序，输出为行主序且与输入精度一致。 `mm` 测8种 `M/N/K` ， `bmm` 测3种形状和批量数2、8、32。逐个用例用相同输入与PyTorch CUDA输出对照。预热50次后，用CUDA事件计时，每批100次调用，取5批中位数。170批均通过正确性检查。内核追踪独立于计时。 [原始 CUDA trace](dispatch-a100-gemm-20261207.chrome.json)

## 复现

在工作区 `sources/FlagGems` 检出上述提交，在 `sources/cutlass` 检出CUTLASS v3.9.2供脚本记录版本。准备支持GPU的Docker及 `pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel` 镜像，并按 [依赖列表](requirements.txt) 将附加Python包安装到工作区 `tools/flaggems-python/` ，匹配镜像中的Python 3.11。

```bash
cd cuda/A100
export BENCH_WORKSPACE=/absolute/path/to/workspace
DEVICE_INDEX=1 bash run.sh reproduction flaggems mm
python3 summarize.py FlagGems/mm/results/reproduction
```

将 `mm` 换为 `bmm` 可运行批量用例。 `DEVICE_INDEX` 设为实际分配的A100物理卡号。各算子目录保留用例、原始计时JSONL、调度摘要和设备监控。 [原始诊断归档](diagnostics-a100-gemm-20261207.tar.gz)
