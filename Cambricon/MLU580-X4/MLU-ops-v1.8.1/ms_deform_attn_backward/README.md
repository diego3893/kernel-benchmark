# ms_deform_attn_backward

FP32连续ARRAY张量；spatial_shapes和level_start_index为设备INT32，im2col_step=1。前向输入为value、空间元数据、sampling_loc、attn_weight；反向另接收grad_output并写入三个梯度输出。

PyTorch数学参考位于 `torch_/ref.py` 。官方 `official.so` 调用锁定的MLU-OPS v1.8.1 API，自实现 `custom.so` 为独立BANG C，矩阵阶段使用 `__bang_matmul` ，M16/N64/K64，含分块累加与末块补零。自实现动态库实际仅依赖 `libcnrt.so` 和 `libc.so.6` ，没有MLU-OPS/CNNL符号或传递依赖。PyTorch/torch_mlu仍承担测试框架的张量与事件管理。

两条路径均通过本轮矩阵加向量调度检查。官方反向检查FastKernel，结合锁定版本源码中的矩阵原语判定计算阶段。没有采集AIC/AIV利用率PMU，不以计算分类声称硬件利用率。



在仓库根目录执行单算子测试。

```bash
bash run_mlu_active.sh --run-id ms_deform_attn_backward-check --operator mluops/ms_deform_attn_backward
```
