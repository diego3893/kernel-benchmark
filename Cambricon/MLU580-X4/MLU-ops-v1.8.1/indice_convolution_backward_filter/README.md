# indice_convolution_backward_filter

 `mlu_/adapter.py` → `sparse_custom_runtime.py` → `custom.so` → 自写BANG C内核。矩阵整理、计算和结果回写均在 `mlu_/kernel.mlu` 中实现。自实现不调用MLU-OPS或CNNL算子API，没有官方回退。

每个偏移先执行 `bench_sparse_gather` 将索引对应数据整理为两份矩阵，再执行 `bench_sparse_matmul` ，最后通过 `bench_sparse_scatter` 写回或累加；开始时由 `bench_sparse_zero` 清零输出。矩阵内核自己分块和打包数据，使用NRAM存左矩阵及累加结果、WRAM存右矩阵，调用编译器矩阵指令原语 `__bang_matmul` 完成乘法，使用 `__bang_add` 累加K分块。tile固定为M=16、N=64、K=64，末块补零并只写有效元素。

官方对照通过 `official_/adapter.py` → `sparse_official_runtime.py` → `official.so` → 对应MLU-OPS API。官方源码与句柄初始化位于单独的 `sparse_official.h` 。自实现ELF直接依赖只有 `libcnrt.so` 和 `libc.so.6` ，无MLU-OPS/CNNL符号或传递依赖。旧 `sparse_native.h` 仅保留历史共库版本复现，当前构建不包含它。

全部标签有实际内核名称；自实现标签只允许 `bench_sparse_*` 内核，并要求自己的矩阵乘与gather/scatter同时存在。这里依据代码和实际计算阶段验证矩阵加向量语义，未采集AIC/AIV利用率PMU，不能据此报告硬件单元利用率。



在仓库根目录执行单算子测试。

```bash
bash run_mlu_active.sh --run-id indice_convolution_backward_filter-check --operator mluops/indice_convolution_backward_filter
```
