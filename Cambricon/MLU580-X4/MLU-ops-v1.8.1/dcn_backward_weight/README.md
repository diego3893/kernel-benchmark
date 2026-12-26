# dcn_backward_weight

FP32连续NHWC张量；pad=1、stride=1、dilation=1、conv_group=deformable_group=im2col_step=1。权重反向接收mask，写入grad_weight和grad_bias。

PyTorch数学参考位于 `torch_/ref.py` 。官方 `official.so` 调用锁定的MLU-OPS v1.8.1 API，自实现 `custom.so` 为独立BANG C，矩阵阶段使用 `__bang_matmul` ，M16/N64/K64，含分块累加与末块补零。自实现动态库实际仅依赖 `libcnrt.so` 和 `libc.so.6` ，没有MLU-OPS/CNNL符号或传递依赖。PyTorch/torch_mlu仍承担测试框架的张量与事件管理。

两条路径均通过本轮矩阵加向量调度检查。没有采集AIC/AIV利用率PMU，不以计算分类声称硬件利用率。



在仓库根目录执行单算子测试。

```bash
bash run_mlu_active.sh --run-id dcn_backward_weight-check --operator mluops/dcn_backward_weight
```
