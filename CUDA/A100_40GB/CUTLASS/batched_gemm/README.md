# CUTLASS Batched GEMM 基准

## 复现

在Linux上复跑GPU实验时，将 `scripts/` 中的脚本和 `cases.json` 复制到同一个空目录。脚本按实测环境使用 `/usr/local/cuda-12.6` 编译，调用 `/usr/local/cuda-12.8/bin/ncu` 采集计数器，并使用物理0号A100 40GB。设备编号和安装路径不同的环境可在副本中设置对应值。

```bash
bash build.sh >build.log 2>&1
bash capture.sh all >capture.log 2>&1
printf '%s\n' "$?" >capture.exit
bash confirm-timing.sh >confirm.log 2>&1
python3 summarize-capture.py
```
