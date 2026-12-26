# MLU-OPS 1.8.1 性能预测基准

新增的本地源码见 [迁移说明](LOCAL_PORTS.md) 和 [未验收清单](local_ports.json) 。本批尚未编译或测试，不计入下方验收统计。

2026-12-20新增DCN前向、输入反向、权重反向及可变形注意力前向/反向5项迁移，59组配置、118条官方/自实现标签、590条批次均通过设备和本地离线验收。独立DPS入口官方、自实现各69项通过；自实现动态库仅依赖CNRT与C运行库。注意力官方前向为向量路径。新格式总量现为10项、126组、252条标签、1260批；自实现当前较慢，尚未优化。 [本轮验收摘要](results/mixed-review-audit-20261220/summary.json)

2026-12-18已完成 [abs](abs/README.md) 和 [sqrt](sqrt/README.md) 的自实现隔离修正与设备复测：31组用例、62条官方/自实现标签、310条计时批次。自实现为独立BANG C内核，专用动态库只依赖CNRT与C运行库；官方路径另编译、另加载。当前结果从各算子的 `migration.json` 读取。

2026-12-18三个稀疏卷积混合算子已改为独立BANG C矩阵加向量内核，使用编译器矩阵原语 `__bang_matmul` ，自实现无MLU-OPS/CNNL算子调用。0、1、2号卡并行复测36组配置、72条标签、360条批次通过，另有48项自实现和36项官方DPS入口检查。 [前向](indice_convolution_forward/README.md) · [输入梯度](indice_convolution_backward_data/README.md) · [滤波器梯度](indice_convolution_backward_filter/README.md) 。官方GTest复用同卡原36组证据；旧CNNL组合版本仅保留历史。 [新格式总索引](results/migration-current.json) 当时5项共67组、134条标签、670条批次均已验收，旧1092条标签保持原选择。

已归档77个MLU-OPS算子、930组配置，共1092条设备侧延迟标签和5460条有效批次记录。新增876条已于2026-12-14补齐实际内核追踪，全部1092条通过完整标签检查，总索引的 `protocol_complete` 为true。上游版本锁定为 `v1.8.1` 和提交 `9b0c8565f28ba8313cf0e6895133f3c69c305dd3` 。 [MLU-OPS源码](https://github.com/Cambricon/mlu-ops/tree/v1.8.1) · [当前77算子总索引](results/current.json)

单独读取算子时，直接进入各算子的正式索引。四份逐算子数据来自同一正式空闲轮，可追溯到这里的原始XML。新测量可通过仓库根目录的批量入口按算子运行。 [abs](abs/results/official.json) · [sqrt](sqrt/results/official.json) · [nms_rotated](nms_rotated/results/official.json) · [ms_deform_attn_forward](ms_deform_attn_forward/results/official.json) · [批量入口](../../../README.md#批量运行)

**首批四项正式数据** 来自确认空闲的物理4–7号卡。[延迟标签](results/mlu580-v181-idle-4567-20261207/labels.csv) · [逐批记录](results/mlu580-v181-idle-4567-20261207/observations.csv) · [用例清单](cases/manifest.json) · [空闲核验](results/mlu580-v181-idle-4567-20261207/idle-audit.json)

读取已发布的标签只需要Python 3标准库。从 `Cambricon/MLU580-X4/MLU-ops-v1.8.1/` 运行以下代码。 [正式数据索引](results/official.json)

```python
import csv
import json
from pathlib import Path

results = Path("results")
index = json.loads((results / "official.json").read_text(encoding="utf-8"))
with (results / index["labels"]).open(newline="", encoding="utf-8") as stream:
    labels = list(csv.DictReader(stream))

row = labels[0]
print(len(labels), row["case_id"], row["physical_card"], float(row["device_latency_us"]))
```

## 1 用例矩阵

| 算子 | 精度 | 扫描变量 | 固定条件 | 用例数 |
| --- | --- | --- | --- | ---: |
| `abs` | FP32、FP16 | 元素数，覆盖257到4194304，并加入1048579边界点 | 一维连续张量，输入均匀分布，范围[-2, 2]。FP16最大规格为1048579 | 15 |
| `sqrt` | FP32、FP16 | 与FP32 `abs` 相同的8种规模 | 一维连续张量，正值均匀分布，范围[0.125, 2] | 16 |
| `nms_rotated` | FP32框和分数，INT32输出 | 32、64、128、256、512、1024个候选框，每个数量测互不相交和高重叠两种布局 | 两种布局共用相同框大小、旋转角和唯一降序分数，IoU阈值0.5。高重叠布局每8个框形成一个簇 | 12 |
| `ms_deform_attn_forward` | FP32值、坐标和权重，INT32尺寸和起始索引 | 每层4个采样点时扫查询数1、17、64、128、300、512、1024。查询数128时对照每层1、2、4、8、16个点 | 批量1、8个头、每头32通道，四层空间尺寸依次为32×32、16×16、8×8、4×4。坐标在[0.05, 0.95]内取样，权重未归一化 | 11 |

完整形状、布局、输入分布、固定随机种子和参数见 `cases/manifest.json` 。四个算子均沿用该版本的默认内核调度与切分。GTest没有暴露可独立选择的tile，本批不单独扫描tile。

## 2 计时与正确性

1. 每次只向GTest暴露一张物理卡，按指定卡号依次独立采集。启用 `REQUIRE_IDLE=1` 时，预热和每个计时批次开始前都要求目标卡在 `cnmon` 上显示0%利用率和0 MiB占用。采集期间约每3秒记录各卡负载、显存和进程数所需的原始数据。环境快照还保留卡号、总线号、驱动和实际链接库。
2. 在每张卡先运行一轮50次的预热批次，结果留作校验。正式为5批，每批100次，GTest在每个测例的计时循环前也会先执行一次。每批在独立GTest进程中运行，记录结果时保留批次边界。
3. GTest用CNRT notifier包围MLU算子调用并同步读回， `hardware_time_mlu` 是一批内的设备侧均值，单位为µs。数据分配、输入准备、显式输入复制、输出读回和CPU校验位于计时范围之外。接口耗时单独保留。每次正式调用前，GTest把真实输入复制到固定的计时缓冲区。该协议不主动刷新缓存。
4. 正式标签取5个设备侧均值的中位数。每批对同一测例执行上游CPU基准校验，预热及所有批次均通过且耗时均为正值时才纳入标签。逐元素和注意力用DIFF1、DIFF2，阈值0.003。旋转NMS用DIFF3，阈值0。

v1.8.1根据相对路径读取 `gtest_config/test_list` 。运行脚本在每次采集目录内准备对应路径，保留官方NMS和注意力配置，并让 `abs` 和 `sqrt` 同样使用实际输入。初次探测中，缺少该配置的结果没有纳入数据集。旧探测另有一个FP16 `abs` 4194304元素的设备地址错误，正式矩阵暂不纳入该规格。

## 3 复现

实测服务器使用Ubuntu 22.04.4、MLU驱动6.5.47、CNToolkit 4.7.2、CNNL 2.1.829及 `mtp_613` 构建目标。运行已有的GTest只依赖兼容的Cambricon运行环境以及Bash、Python 3、Git、 `cnmon` 和 `cncc` 。厂商SDK、驱动和上游构建产物由测试机提供。

通过 `BENCH_WORKSPACE` 指定存放Neuware环境、MLU-OPS源码和构建产物的外部工作区。脚本默认读取该工作区的 `env.sh` ，使用 `mlu-ops-v1.8.1` 源码和 `.checks/mlu-ops-v1.8.1-configure` 构建。以下命令从统一仓库根目录开始。

```bash
cd Cambricon/MLU580-X4/MLU-ops-v1.8.1
export BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark"
DEVICES='4 5 6 7' REQUIRE_IDLE=1 TRACE_KERNELS=0 RUN_ID=reproduction bash run.sh
```

在另一台Linux主机上，先准备Cambricon驱动、可用的CNToolkit/CNNL和构建依赖，包括CMake、GCC、 `pkg-config` 、fmt、Eigen3、Protobuf及LibXML2的开发文件。用 `BENCH_ENV` 指定自己的环境文件，向脚本提供 `NEUWARE_HOME` 和适当的 `PATH` 、 `LD_LIBRARY_PATH` ，并确保CNNL头文件和库对CMake可见。本次用户态工具目录也可通过 `BENCH_SYSROOT` 、 `BENCH_FMT_DIR` 和 `CAMBRICON_GCC_TOOLCHAIN` 提供。 `MLUOPS_SOURCE` 、 `MLUOPS_BUILD` 可覆盖两个默认路径。

```bash
export BENCH_WORKSPACE=/absolute/path/to/mlu-workspace
export BENCH_ENV=/absolute/path/to/mlu-env.sh
bash build_upstream.sh
DEVICES='0 1 2 3' REQUIRE_IDLE=1 TRACE_KERNELS=0 RUN_ID=reproduction bash run.sh
```

用 `DEVICES` 指定当前空闲且可用的物理卡。 `BATCHES` 、 `REPEAT` 和 `WARMUP_REPEAT` 可用于短跑，改动后会保存在该次运行的 `protocol.txt` 。需要单独采集内核调度日志时，对所选卡分别运行 `TRACE_CARD=4 REQUIRE_IDLE=1 bash trace_dispatch.sh results/reproduction` ，再用 `python3 summarize.py results/reproduction` 汇总。通常直接使用已归档的用例。需要独立核对时可用 `python3 generate_cases.py new-cases` 生成一份，再对照 `cases/` 。

## 4 文件与字段

| 路径 | 用途 |
| --- | --- |
| `generate_cases.py` 、 `cases/` | 用例生成器、全部实际运行的Prototxt和特征清单 |
| `build_upstream.sh` 、 `run.sh` 、 `summarize.py` | 固定版本的构建入口、分卡执行和XML汇总脚本 |
| `trace_dispatch.sh` | 单独读取算子实现的调度日志，产出执行内核名称和可见的启动信息，采集时间不进入标签 |
| `results/official.json` | 正式数据入口及历史运行目录 |
| `results/mlu580-v181-idle-4567-20261207/labels.csv` | 每行一个用例和一张物理卡， `device_latency_us` 是预测标签 |
| `observations.csv` | 每批次设备和接口均值、计时离散度、工作区和原始XML路径 |
| `excluded.csv` 、 `summary.json` | 排除记录和完整性计数 |
| `card-*/` | 每张卡的GTest XML、原始日志、运行状态、批次前的空闲检查和设备快照 |
| `environment.txt` 、 `ldd.txt` 、 `protocol.txt` | 构建、运行库、设备和测量协议 |
| `card-monitor.log` 、 `idle-audit.json` | 采集期间的设备状态及空闲检查汇总 |
| `results/smoke/` | 四个算子共9个上游示例的正确性检查，来自正式计时配置修正前的初次验证，仅用于查验用例是否通过 |

表中省略前缀的文件位于正式运行目录 `results/mlu580-v181-idle-4567-20261207/` 。

`device_latency_us` 是用于预测的设备侧标签。 `(case_id, physical_card)` 唯一标识一条标签， `features` 是包含用例配置的JSON对象， `batch_means_us` 是五批设备均值组成的JSON数组。逐批表的 `raw_xml` 相对于当次运行目录。 `batch_spread_fraction` 是批次均值最大值减最小值，再除以中位数。

`kernel_trace` 和 `kernel_trace_source` 来自同一卡上单独运行时记录的调度日志，四张卡的原始 `dispatch.log` 、校验 `dispatch.xml` 及解析结果 `dispatch.csv` 与计时原始记录同目录。 `tile` 保持空值。训练集和测试集可按 `case_id` 分组，避免同一输入在不同卡上的测量值分别进入两边。

已有的GTest XML和调度日志可以离线汇总。在运行目录的副本上执行 `python3 summarize.py <运行目录>` ，脚本会重新写出标签、逐批记录、排除表和摘要。

### 4.1 批量准备剩余算子的用例

[prepare_remaining_cases.py](prepare_remaining_cases.py) 可在本地运行。它读取锁定版本的GTest执行器和Protobuf定义，为首批四项之外的73个算子生成各自的 `cases.json` 和共享 `cases/<算子>/test_case/` 下的输入文件。脚本导入102份官方样例，并为没有公开样例的 `adam_w` 、 `indice_convolution_forward` 、 `indice_convolution_backward_filter` 、 `voxel_pooling_forward` 和 `voxelization` 各生成2份基础用例。覆盖范围以GTest执行器为准。 [v1.8.1 GTest源码](https://github.com/Cambricon/mlu-ops/tree/v1.8.1/test/mlu_op_gtest/pb_gtest/src/zoo)

从 benchmark 仓库根目录执行以下命令。已有 v1.8.1 源码时，可直接传入该目录，并确认其 schema 子模块已初始化。

```bash
git -c core.longpaths=true clone --depth 1 --branch v1.8.1 --recurse-submodules \
  https://github.com/Cambricon/mlu-ops.git ../mlu-ops-v1.8.1
python -m pip install grpcio-tools
python Cambricon/MLU580-X4/MLU-ops-v1.8.1/prepare_remaining_cases.py ../mlu-ops-v1.8.1 --dry-run
python Cambricon/MLU580-X4/MLU-ops-v1.8.1/prepare_remaining_cases.py ../mlu-ops-v1.8.1
python benchmark.py --platform mlu580-x4 --dry-run
```

覆盖报告 `case_coverage.json` 按算子记录用例来源和跳过原因。默认跳过 `box_iou_rotated` 的零元素用例，因为它走提前返回路径。已有用例文件内容不同会报错。官方样例和补充用例构成本轮的初始覆盖，性能建模需要的尺寸和参数扫点可继续追加。用例准备会检查Protobuf结构，设备端正确性和计时结果须在MLU机器上验证。

将生成的用例同步到服务器仓库后，使用 `benchmark.py --platform mlu580-x4 --devices <空闲物理卡号> --workspace <服务器工作区> --build` 编译并运行待测算子。

批量入口把待测算子分给指定的卡并行测量，每个算子只分配一张卡。空闲检查按目标卡执行，卡号写入标签，卡池写入 `protocol.txt` 。需要让每个算子在所有指定卡上依次复测时，在批量入口加 `--replicate-mlu` 。

### 4.2 每个剩余算子生成12组预测用例

[generate_prediction_cases.py](generate_prediction_cases.py) 为首批四项以外的73个算子各生成12组配置，共876组。它从锁定版本的官方样例及已有的补充样例构造输入，具体变化规则集中在 [prediction_case_profiles.py](prediction_case_profiles.py) 。

- 逐元素计算主要扫描元素数以及FP32/FP16，稀疏卷积和点云类扫描点数、通道数或查询数。
- 池化、ROI、注意力、归一化及卷积类按关联维度共同调整输入和输出。NMS、proposal、优化器等也包含阈值、重叠、采样或权重衰减参数的变化。各算子扫描的范围以规则文件为准。
- 每个算子的当前清单变为12组预测配置，旧清单按内容哈希备份到 `case_manifest_history/<算子>/` 。旧轮的结果目录仍保存当时的用例快照。首批四项的清单由原生成器维护。
- 每条清单记录张量形状、dtype、布局、算子参数、模板来源和Prototxt哈希。生成器检查Protobuf字段、正维度、显式数据长度及配置去重，默认限制单个张量最多16M个元素。正确性及实际硬件支持由GTest在设备上验证。

在仓库根目录运行。源码目录和依赖准备方法沿用上一节，服务器已有的 `.case-generator-deps` 也可以继续使用。

```bash
export PYTHONPATH="$HOME/zcx-kernel-benchmark/.case-generator-deps${PYTHONPATH:+:$PYTHONPATH}"
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/generate_prediction_cases.py \
  "$HOME/zcx-kernel-benchmark/mlu-ops-v1.8.1" --dry-run
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/generate_prediction_cases.py \
  "$HOME/zcx-kernel-benchmark/mlu-ops-v1.8.1"
python3 benchmark.py --platform mlu580-x4 --dry-run
python3 benchmark.py --platform mlu580-x4 \
  --workspace "$HOME/zcx-kernel-benchmark" --devices 0 1 2 3 4 5 6 7
```

需要限定生成范围时，加 `--operator <算子名>` ，可重复指定。指定 `--output <目录>` 可在独立目录检查生成结果。生成器保留上游的精度配置格式，采用 `evaluation_criterion` 的样例继续使用该格式，采用 `test_param` 的样例须包含完整的精度函数和阈值。生成器可重复运行，已一致的清单直接复用，原子替换前会保留旧清单。请在设备测试结束后更新输入清单。

大部分算子由GTest计算CPU参考结果。FFT的v1.8.1执行器未实现 `cpuCompute()` ，生成器使用Python双精度直接DFT计算RFFT参考结果，再舍入为FP32。输入和参考输出显式写入Prototxt，通过GTest的 `device: GPU` 字段启用存储参考值模式。此模式的参考来源记录为 `reference_backend` ，可在没有CUDA设备的寒武纪服务器上使用。FFT沿用上游实部和虚部的精度阈值。

测试入口继续使用 `benchmark.py` ，指定的卡同时分担不同算子，每个算子的12组配置在分配到的卡上完成。修改清单后会自动重新测该算子；上述73项已编入GTest的情况下可以复用现有构建。结果保存在 `<算子>/results/<run-id>/` ，该轮 `index.json` 指向新的标签和批次记录。批量运行生成轮次索引，归档核验后将各算子的 `results/official.json` 更新到选定的完整轮。

## 5 正式结果与历史归档

2026-12-07在物理4–7号MLU580-X4上完成54个用例，共216条标签和1080条批次记录。全部通过正确性校验，标签均关联内核名。四张卡合计通过24次空闲检查。200组监控采样中，正在测试的卡最多观察到1个进程，显存峰值为160 MiB。

| 算子 | 标签数 | 正式标签范围（µs） | 首轮批次相对极差中位数 | 空闲卡批次相对极差中位数 |
| --- | ---: | ---: | ---: | ---: |
| `abs` | 60 | 1.13–29.89 | 20.1314% | 0.4409% |
| `sqrt` | 64 | 1.25–30.98 | 28.2165% | 0.8830% |
| `nms_rotated` | 48 | 635.00–59465.07 | 0.0406% | 0.0009% |
| `ms_deform_attn_forward` | 44 | 66.77–4660.63 | 16.9967% | 0.0522% |

正式数据中仍有9条逐元素算子标签的批次相对极差超过10%，均保留具体的批次值。首轮和正式轮使用同型号的不同物理卡。

- `results/mlu580-v181-20261207/` 保存首轮0–3号卡的原标签、原始XML、日志和环境快照。首轮JumpServer曾在3号卡第4批中断， `recovery.sh` 保留了前三批及中断日志，并重新预热后补齐了最后两批。
- `results/mlu580-v181-idle-20261207/` 保存0号卡因其他负载出现而中止的两批及占用记录。此轮未形成完整标签。
- `results/mlu580-v181-idle-card2-20261207/` 保存2号卡的四用例空闲对照。

## 6 失败规格与空闲卡对照

FP16 `abs` 的4194304元素规格在修正输入保留配置后，改用空闲的物理3号卡进行单次正确性检查，仍在 `cnrtQueueSync` 收到 `CN_INVOKE_ERROR_OUT_OF_RANGE_ADDRESS` 。这个规格没有有效计时标签，现有数据也不足以将故障定位到内核或驱动。将工作负载拆成多个成功尺寸只能作为分块实现另行测量。

首轮采集期间，0–2号卡的设备快照显示约21 GiB显存已被占用，0号卡在开跑快照中的利用率为46%。原本空闲的3号卡上， `abs` 、 `sqrt` 和注意力的批次相对极差中位数分别为0.56%、0.83%、0.08%。随后在空闲的同一张2号卡上，用相同输入和计时设置短跑四个测例。监控样本中该卡总显存占用为0–128 MiB。

| 2号卡测例 | 原批次相对极差 | 空闲短跑相对极差 |
| --- | ---: | ---: |
| `abs_fp32_n262144` | 94.12% | 0.25% |
| `sqrt_fp16_n4194304` | 68.46% | 0.21% |
| `ms_deform_attn_forward_q128_p2` | 131.98% | 0.08% |
| `nms_rotated_n32_clustered` | 0.24% | 0.01% |

设备占用与波动升高同步出现。短跑用例数和执行顺序与整套采集不同，也缺少原跑期间的连续进程及频率数据，因此无法将全部波动归因到单一因素。空闲对照的原始数据存于 `results/mlu580-v181-idle-card2-20261207/` ，原216条标签保留原始测量值。

## 7 2026-12-14预测用例与归档

本轮在物理4–7号卡上并行分配算子，每张卡同时运行一个算子。每个算子的12组用例在同一张卡上完成，先预热50次，再做5批设备侧计时，每批100次。每条标签取5个批次均值的中位数。首批四项继续使用2026-12-07的正式结果。

| 数据组 | 算子数 | 配置数 | 有效标签 | 有效批次 |
| --- | ---: | ---: | ---: | ---: |
| 首批四项，4张卡分别复测 | 4 | 54 | 216 | 1080 |
| 新增算子，每项12组、每组测一张卡 | 73 | 876 | 876 | 4380 |
| 当前归档合计 | 77 | 930 | 1092 | 5460 |

新增876条标签的批次相对极差中位数为0.5533%，最大为9.8361%，超过10%的标签为0条。876份正式用例快照均与当前输入的SHA-256一致，并已离线重放73个算子的原始GTest XML，复核标签及逐批表。

本轮876条正式标签位于各运行目录的 `labels.with-traces.csv` ，其中 `kernel_trace` 为实际算子内核及启动次数，来源为 `cnperf_activity` 。总索引和各算子正式索引均指向此表。原 `labels.csv` 作为补采前计时记录保留，其内核字段为空，不作为当前正式标签入口。每条记录的 `api` 、 `source_dir` 和上游提交记录实现位置。FFT的12组用例使用Python双精度直接DFT生成参考输出，再舍入为FP32，参考来源写入用例的 `reference_backend` 。生成清单的 `validation` 表示生成时的校验状态，设备测试结论读取正式标签的 `correctness` 。

### 7.0 与12月7日口径对照及补采

两轮均使用空闲卡检查、50次预热、5批且每批100次的设备计时、5个批次均值的中位数及GTest正确性校验。12月7日在独立轮中逐条验证实际内核调度日志。本轮最初使用GTest的 `--enable_cnpapi` ，退出状态为0，但XML的 `kernel_names_mlu` 实际为 `{}` ，原验收遗漏了非空检查。2026-12-14已通过独立CNPerf轮逐条补齐实际内核证据，完整性要求与12月7日一致。采集工具由调度日志变为CNPerf设备事件；并行安排也有区别，首批四项逐卡重复测量，本轮每个算子分配一张卡，不同算子跨卡并行。FFT使用存储DFT参考输出。这些差异保留在元数据中。

当前批量入口已将实际内核追踪纳入MLU-OPS的完成判定及新索引发布条件。运行本库的 `python3 audit_label_protocol.py` 可以独立检查归档，缺少内核追踪时以非零状态退出。本轮已完成以下补采步骤，后续遇到相同问题可复用此流程。

1. 使用既有运行的用例快照、实际输入、原卡号和相同构建产物，单独做一次追踪，先选一个用例验证能获得非空的实际内核名称。
2. 有完整调度日志的源码算子可沿用 `trace_dispatch.sh` ，并核对每个case的覆盖率。该脚本的现有解析规则主要适配首批四项。FFT和CNNL内部调用需要使用能捕获实际设备启动的运行时追踪工具，工具输出必须能关联到具体case。
3. 为全部876条记录补齐逐case、逐卡的追踪证据，重新汇总时只补内核字段，校验原5批均值及延迟标签与补采前一致。
4. 所有case通过追踪覆盖检查后，再更新轮次索引、各算子正式索引及总索引。计时验证与内核身份验证分别留存原始记录。

归档检查覆盖876份逐case证据的原始文件哈希、用例及构建指纹、正确性XML和时间线内核事件，并逐字段核对补采前后标签。除内核名称及来源外，原延迟、5批均值和其他标签字段均保持一致。原始计时表、逐批表和XML均保留。最终审计为1092条标签、0条缺内核追踪、0个未完成算子。

[本次归档核验摘要](results/kernel-backfill-audit-20261214.json) 记录876份证据、5256份原始文件的哈希检查及4380条原始计时批次的复核结果。

#### CNPerf 6.7.1补采入口

补采使用 `benchmark.py --trace-only` ，实现位于 [backfill_kernel_traces.py](backfill_kernel_traces.py) 。先加载原工作区环境，在仓库根目录验证一个case。

```bash
source "$HOME/zcx-kernel-benchmark/env.sh"
python3 benchmark.py --platform mlu580-x4 --trace-only --trace-probe \
  --workspace "$HOME/zcx-kernel-benchmark" --devices 4 5 6 7 \
  --operator mluops/adam_w
```

探测会核对原 `mluop_gtest` 、 `libmluops.so.1` 及用例快照的SHA-256，在原物理卡空闲后，对一个case独立运行 `cnperf-cli record --device_task=kernel --device_task_mode=detail` 。GTest使用 `--perf_repeat=1` ，随后通过 `cnperf-cli timechart` 导出JSON。程序只接受设备kernel事件，拒绝空名单，并核对该case的GTest正确性。探测模式只保存证据。

看到 `PROBE PASSED` 后应检查打印出的实际内核名称。本轮73个新增算子的876个case均已通过CNPerf 6.7.1时间线解析及逐例验收。如果后续时间线中的事件格式不符合解析器预期，程序保存 `timechart-schema.json` 后报错，由实际导出数据适配解析规则。

探测通过后，移除 `--trace-probe` 和 `--operator` 补采所有缺失项。程序按各case记录的原物理卡分组，不同卡并行，同一卡串行。已保存且哈希匹配的证据可复用，失败的尝试会保留。

```bash
python3 benchmark.py --platform mlu580-x4 --trace-only \
  --workspace "$HOME/zcx-kernel-benchmark" --devices 4 5 6 7
```

每个case的报告、导出JSON、执行日志、正确性XML和指纹保存在原运行目录的 `kernel-backfill/card-<卡号>/<case_id>/` 。完整采集后生成 `labels.with-traces.csv` ，只补内核字段，并核对其他字段与原表相同。原计时表及逐批数据保留，更新后的轮次索引、算子索引及总索引指向新表。内核来源标记为 `cnperf_activity` 。补采有物理卡锁及索引发布锁。

例如AdamW采到了真实的 `unionApplyAdamW<__bang_bfloat16>` 启动。时间线同时包含GTest在算子计算前调用的 `MLUBlockKernelFillRam` 。补采脚本将它写入证据的 `harness_kernels` ，实际算子名单保存在 `kernels` ，原始完整设备名单保存在 `all_device_kernels` 。若只采到辅助内核，则拒绝发布。已保存的单case证据按同一规则分类，完整原始名单仍可追溯。

### 7.1 当前数据的读取方式

总索引 `results/current.json` 列出77项选定结果，所有文件路径相对于该索引所在的 `results/` 。读取符合完整标签口径的数据时须检查 `protocol_complete` 。库根目录原有 `results/official.json` 保存首批四项的合并索引。

从本库目录执行以下代码，读取当前正式标签和对应的逐批值。

```python
import csv
import json
from pathlib import Path

index_path = Path("results/current.json")
dataset = json.loads(index_path.read_text())
for operator, entry in dataset["operators"].items():
    if not entry["protocol_complete"]:
        continue
    with (index_path.parent / entry["labels"]).open(newline="") as stream:
        for label in csv.DictReader(stream):
            batch_means = json.loads(label["batch_means_us"])
            print(operator, label["case_id"], label["physical_card"],
                  label["device_latency_us"], batch_means)
```

### 7.2 测试轮次

- `batch-20261214T025639130847Z` 包含73个算子的首次预测用例测试，其中61项得到732条有效标签，12项在预热阶段失败。
- `batch-20261214T031813134063Z` 包含修正用例后的12项补测，全部通过，新增144条有效标签。修复内容包括保留GTest精度配置格式、FFT存储参考值和ROI Pooling反向的有效索引。
- `batch-20261213T091100698311Z` 、 `batch-20261213T125227038872Z` 、 `batch-20261213T130655005517Z` 和 `batch-20261213T131128717216Z` 保存初始样例、逐卡复测、失败及补测记录。各轮的用例快照、标签、批次表、XML、控制台日志和环境快照保存在所属算子的 `results/` 下。

当前 `cases/` 包含现有和历史用例。读取当前用例时，以各算子的 `cases.json` 为准；复现某轮结果时，以该轮 `cases.json` 和Prototxt快照为准。归档中的历史清单位于 `case_manifest_history/` 。
