# MLU580-X4 上的 MLU-OPS v1.8.1 测试归档

本次运行覆盖77个算子、930个用例。每个用例的 `official` 和 `custom` 实现均通过数值校验，共1860条记录。按 `operator` 和 `case_id` 配对比较两种实现。

## 数据文件

- [latency.csv](latency.csv) 提供逐条延迟、数据类型、物理卡号和校验状态。
- [labels.jsonl](labels.jsonl) 保留原始汇总记录，包括张量形状、误差、Event批次均值、各次调用的内核名称、时间区间和Active样本。
- [plan.json](plan.json) 和 [summary.json](summary.json) 分别记录运行参数和最终通过情况。
- [operators.json](operators.json) 汇总每个算子的最终状态及运行环境，已去除进程号。

## 计时与版本

主指标 `device_latency_us` 等于 `kernel_active_p50_us` 。对32次独立同步调用，分别计算该次调用内所有内核执行区间的并集长度，再取中位数。重叠部分只计一次。辅助指标 `event_p50_us` 取5批Event均值的中位数，每批100次调用。单位均为微秒，未采集PMU。

该批次在物理卡0至7上分配任务，使用PyTorch 2.7.1+cpu和torch_mlu 1.29.2+torch2.7.1。运行通过断点续跑完成，首轮通过71个算子，随后补齐5个，最后补齐 `rotated_feature_align_forward` 。归档时服务器代码为 `c735bd5481537248a028264b76da9c49feaf24b3` ，前两轮通过的算子沿用原测量结果。

## 完整性

已按各算子的 `cases.json` 核对全部用例和实现，并复算59,520个Active样本、Active P50和P95以及Event P50。原始 `labels.jsonl` 的SHA-256为 `97b1519df35eb68242f92db6ca7046495be7b293bff4984de75011ed917082cc` 。

公开版已统一内核符号前缀，保留全部测量数值。上方校验值对应改名前的文件，当前文件的SHA-256为 `401514f754a6952842b40c2c1efa5440d323ea4a3a538134a8874d9c92e0000f` 。
