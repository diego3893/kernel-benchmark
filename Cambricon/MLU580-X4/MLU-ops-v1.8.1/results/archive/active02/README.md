# MLU580-X4 算子测试归档 active02

77个算子、930个用例全部通过。每个用例各有一条官方实现和自实现记录，共1860条。按 `operator` 和 `case_id` 配对，按 `solution` 区分实现。所有延迟以微秒计。

## 数据文件

- [latency.csv](latency.csv) 提供可直接分析的延迟、数据类型、物理卡号和正确性结果。
- [labels.jsonl](labels.jsonl) 保留服务器原始汇总，包括张量形状、误差、Event批次均值、Active样本及每次调用的内核名称和时间区间。
- [plan.json](plan.json) 和 [summary.json](summary.json) 分别记录测试参数和最终结果。
- [operators.json](operators.json) 汇总各算子的最终状态和运行环境，已移除进程号。

## 计时与校验

每种实现预热50次，Event计时分5批，每批100次调用。另用Profiler采集32次独立同步调用，逐次合并内核执行区间，重叠部分只计一次。主指标 `device_latency_us` 等于 `kernel_active_p50_us` 。本轮未采集PMU。

归档时已核对全部用例与实现配对，复算59,520次调用的内核区间并集、Active P50和P95、Event P50。服务器与归档的 `labels.jsonl` 文件SHA-256均为 `d5d06124bdf3e4528f556410be021eb191a9e594ad0d40a0b725a28b987be99f` 。

## 运行环境与续跑

使用物理卡0至7，PyTorch 2.7.1+cpu和torch_mlu 1.29.2+torch2.7.1。首轮代码为 `6ebd446b` ，续跑时使用 `418c9091` 修复中断记录的读取。两版之间仅调度器及测试文件发生变化。续跑沿用76个已完成算子的结果，重新采集了 `nms_rotated` 的24条记录。
