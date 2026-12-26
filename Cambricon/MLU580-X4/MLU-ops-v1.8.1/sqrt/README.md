# sqrt

 `mlu_/kernel.mlu` 直接编写BANG C向量计算，通过 `__bang_sqrt` 编译器指令实现计算；不调用MLU-OPS或CNNL算子API。调用链为 `mlu_/adapter.py` → `unary_custom_runtime.py` → `custom.so::bench_custom_launch` → `bench_sqrt_vector` 。适配器采用DPS接口 `run(x, output)` ，没有官方实现回退。

官方对照单独采用 `official_/adapter.py` → `unary_official_runtime.py` → `official.so` → `mluOpSqrt` 。两条路径不共用算子动态库或官方句柄初始化；只有官方库编译时需要MLU-OPS头文件和链接库。公共CNRT流和张量校验不执行算子计算。

导出的custom Solution仅包含自实现源码、专用加载器和公共流工具，依赖声明只有CNToolkit；官方Solution单独保存官方源码和MLU-OPS依赖。 `build.json` 保存各自编译命令、源码指纹和动态库哈希。旧 `migration_native.h` 仅为历史共库版本复现保留，当前构建不包含它。



在仓库根目录执行单算子测试。

```bash
bash run_mlu_active.sh --run-id sqrt-check --operator mluops/sqrt
```
