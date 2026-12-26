# FlagGems MLU580-X4 矩阵乘基准

mm和bmm分别使用 `2f40eaf6f323327cf53b94f30f3a6c343149dcfa` 和 `b684fbc78add740db16dd414cad75dd2d2105ae3` 。

## 复现

正式测量环境使用Python 3.10、PyTorch `2.7.1+cpu` 、torch-mlu `1.29.2+torch2.7.1` 、寒武纪Triton `3.2.0+mlu1.7.2` 、Neuware 4.4.3及驱动6.5.47。将匹配的软件包安装到工作区的 `.venv-flaggems` ，在工作区准备两份上游源码并检出对应提交。可以从 [环境脚本示例](env.example.sh) 复制出工作区下的 `env-flaggems.sh` ，按实际安装路径配置。使用用户目录安装的运行时和系统头文件时，分别通过 `MLU_RUNTIME_LIB_DIR` 和 `MLU_SYSROOT` 指定位置。

```bash
export BENCH_WORKSPACE=/absolute/path/to/benchmark-workspace
export BENCH_FLAGGEMS="$BENCH_WORKSPACE/FlagGems"
bash run.sh replay mm 4
python3 summarize.py mm/results/replay

export BENCH_FLAGGEMS="$BENCH_WORKSPACE/FlagGems-legacy-bmm"
bash run.sh replay bmm 5
python3 summarize.py bmm/results/replay
```

卡号应使用当前空闲的物理卡号。脚本会记录选中的卡、源码提交和算子源码哈希。
