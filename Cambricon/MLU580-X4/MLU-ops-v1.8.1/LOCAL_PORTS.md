# 通用适配器

[清单](local_ports.json) 覆盖67个算子和804组配置。[逐项源码](LOCAL_PORT_PROGRESS.md) 列出了三种入口。

## 入口

每个算子沿用原目录的 `cases.json` 和对应的prototxt。官方路径为 `official_/kernel.cpp` ，自实现路径为 `mlu_/kernel.mlu` ，参考实现为 `torch_/ref.py` 。两个适配器均采用 `run(*inputs, *outputs, case_id=...)` ，输出张量由调用者分配。logspace不传占位输入。多输出顺序与用例一致。

在已配置的MLU工作区，构建入口为 `python case_migration.py div --workspace "$BENCH_WORKSPACE"` 。构建沿用旧工程的编译参数和依赖检查。运行时仅暴露一张卡，并保持相同的 `BENCH_WORKSPACE` 。以下为后续对接示例，本次没有执行。

```python
from case_migration import prepare

case_id = "prediction_div_00_033f9653"
reference = prepare("div", case_id, "reference")
official = prepare("div", case_id, "official")
custom = prepare("div", case_id, "custom")
```

返回值是绑定好输入的无参函数。首次调用会创建描述符、工作区或加载动态库，后续计时前应先预热。设备输出缓冲区按调用复用。该入口不生成性能标签，不更新验收状态。

## 覆盖范围

- 只处理当前清单中各算子的归档形状、类型和参数。输入必须连续，输出不与其他张量重叠。参数按用例编号选择。显式输入值优先，均匀分布按原范围及种子用PyTorch生成，不保证和GTest的随机序列一致。
- lgamma采用正数区间的级数近似，限本批输入范围0.125至0.875。log固定以10为底。logspace支持底数2或10。div仅处理同形状输入。
- bbox_overlaps为非对齐的两两比较。掩码转换使用单图。CARAFE为单组，位置敏感池化采用与分组大小一致的方形池化窗口。时间移位的两个接口都按传入的有符号位移执行。
- MoE前向保留原dispatch中未命中的槽位，官方路径在提交前复制初值。后续比较应注明复制的计时范围。
- 部分自实现采用标量循环或按通道累加，优先表达计算逻辑。真实性能和数值误差待设备验证。

## 第二轮实现范围

- 普通ROI Align采用平均池化。各算子在自己的内核文件中实现双线性插值或凸四边形裁剪。NMS按归档规模最多处理1024个框，以返回的有效数量界定结果。
- 候选框生成仅覆盖单图、30个候选位置和固定阈值抑制。YOLO解码覆盖未启用IoU感知的归档配置。稀疏索引对采用单批次、3×3×3子流形卷积，步长、膨胀率和填充均为1。
- 动态体素前向是均值归约，反向是最大值归约，来自两套不同用例。同步批归一化统计汇集只返回均值与逆标准差。官方路径为可变的运行统计量准备副本。
- AdamW和互信息官方路径会复制待原地更新的输入。后续计时需区分初始化与目标算子。FFT自实现为一维实数输入的直接DFT，复杂度为O(N²)，仅作为频谱计算基线。
- 此处只提供构建、输入准备和调用入口，未生成新的延迟、Kernel Active Time或验收记录。
