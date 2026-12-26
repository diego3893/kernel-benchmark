# FlagGems CUDA 矩阵乘基准

在物理1号NVIDIA A100 80GB PCIe上测量FlagGems的CUDA后端。使用PyTorch 2.9.0、CUDA 12.8和Triton 3.5.0的运行环境。 [对应源码](https://github.com/flagos-ai/FlagGems/tree/2f40eaf6f323327cf53b94f30f3a6c343149dcfa)

## 复现

在工作区 `sources/FlagGems` 检出上述提交，在 `sources/cutlass` 检出CUTLASS v3.9.2供脚本记录版本。准备支持GPU的Docker及 `pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel` 镜像，并按 [依赖列表](requirements.txt) 将附加Python包安装到工作区 `tools/flaggems-python/` ，匹配镜像中的Python 3.11。

```bash
cd CUDA/A100_80GB
export BENCH_WORKSPACE=/absolute/path/to/workspace
DEVICE_INDEX=1 bash run.sh reproduction flaggems mm
python3 summarize.py FlagGems/mm/results/reproduction
```

将 `mm` 换为 `bmm` 可运行批量用例。 `DEVICE_INDEX` 设为实际分配的A100物理卡号。
