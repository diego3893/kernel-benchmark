# 给DeepSeek的MLU算子迁移说明

这份说明可以直接交给DeepSeek作为任务上下文。目标是继续把MLU-OPS v1.8.1算子迁移到逐算子benchmark结构，同时保留官方实现和自己编写的BANG C实现，用真实设备延迟建立性能预测数据集。

目标算子、允许使用的卡号、是否执行服务器测试和是否推送，由用户本次另行指定。未获得目标算子时，先阅读仓库，向用户确认范围，不自行启动全部剩余算子的测试。

2026-12-20补充：DCN前向、输入梯度、权重梯度及MSDA前向/反向共5项已完成修复与设备验收，新增59组、118标签、590批。当前合计10项、126组、252标签、1260批；以下基线描述保留编写时状态，最新结果以README和 migration-current.json 为准。

## 1 项目与当前基线

- GitHub：<https://github.com/diego3893/kernel-benchmark>，后续在main开发。
- 本地签出： `D:\AI Infra\workstation\kernel-benchmark` 。需要上传的项目文件放在这个仓库内。
- 服务器工作区： `~/zcx-kernel-benchmark/` ，服务器仓库通常在其下的 `kernel-benchmark/` 。
- 平台：寒武纪MLU580-X4；上游版本固定MLU-OPS v1.8.1。
- 本说明核对的本地提交为 `d598de49` 。实际开始前读取当前HEAD和工作区状态，不覆盖后续改动。
- 截至该提交，已迁移abs、sqrt，以及indice_convolution_forward、indice_convolution_backward_data、indice_convolution_backward_filter。当前共67组配置、134条官方/自实现标签、670条计时批次。
- 历史MLU-OPS数据另有77个算子、930组配置、1092条标签。历史数据覆盖不等于这些算子都已完成新格式迁移。

开始先读仓库的AGENTS.md、README和目标算子的README。如果本地有上层 `PROJECT_CONTEXT.md` ，先读顶部最新状态，旧状态作为历史。不要把历史“混合算子暂缓”理解为当前状态。

## 2 先读哪些示例

以实际代码和当前索引为准：

| 阅读位置 | 重点 |
| --- | --- |
| `Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/` | 最简单的YAML、参考、官方、自实现及测试入口 |
| 同库的 `sqrt/` | 另一份逐元素实现和dtype处理 |
| 同库的 `indice_convolution_forward/` 及两个反向算子 | 多输入、主机元数据、矩阵与向量阶段 |
| `migration.py` 、 `unary_*` | 一元算子的公共评测和独立加载器 |
| `sparse_migration.py` 、 `sparse_custom.h` 、 `sparse_official.h` 、 `sparse_*runtime.py` | 三个稀疏卷积的实际实现与评测 |
| 仓库根的 `benchmark.py` 、库级 `run_migration.sh` | 统一入口、多卡分配及结果跳过逻辑 |
| `tests/test_mlu_migration.py` 、 `tests/test_sparse_migration.py` | 本地回归检查 |

用户提供的原始参考材料是工作区根目录的 `attention.zip` 、 `flashinfer.zip` ，以及 [FlashInfer Trace说明](https://bench.flashinfer.ai/docs/flashinfer-trace)。有这些材料时先阅读其中的真实内核和测试，不根据文件夹名字猜测实现方式。MLU使用本项目扩展执行器，不能宣称上游FlashInfer CUDA执行器已经直接支持本项目。

## 3 最重要的实现要求

必须分别提供以下三条路径：

1. PyTorch参考：描述数学语义，为正确性提供答案，同时可在同卡测参考延迟。
2. 官方路径：明确调用MLU-OPS对应API，作为官方性能对照。
3. 自实现路径：自己编写BANG C设备内核，负责数据搬运、任务划分、计算和结果写回。

自实现不能通过MLU-OPS、CNNL、PyTorch算子或其他现成算子库完成计算，不能失败后静默回退到官方路径。把官方函数包装成 `mlu_/kernel.mlu` 不算自实现。

允许使用CNRT进行内存管理、队列和内核启动，允许使用BANG C编译器原语，例如 `__bang_abs` 、 `__bang_sqrt` 、 `__bang_matmul` 。这些原语是编写设备内核的基础；需要自己安排计算过程。PyTorch/torch_mlu可以作为测试框架提供张量、设备上下文、事件和参考答案，但custom计算路径不得调用它们的算子替代待测内核。

官方和自实现分别编译成 `official.so` 与 `custom.so` ，分别加载。自实现初始化不创建官方算子句柄，不链接MLU-OPS/CNNL。共享张量校验、流桥接可以复用；共享官方/自实现二进制和官方初始化不符合本项目要求。

旧 `migration_native.h` 和 `sparse_native.h` 是历史共库版本，后者还包含CNNL矩阵代理。当前实现不要包含它们。

## 4 每个算子的目录

以下路径相对于 `Cambricon/MLU580-X4/MLU-ops-v1.8.1/` ：

```text
<operator>/
├── cases.yaml              # 唯一的新格式用例配置入口
├── torch_/
│   └── ref.py              # 数学参考
├── official_/
│   ├── kernel.cpp          # 官方API封装
│   └── adapter.py          # 官方DPS入口
├── mlu_/
│   ├── kernel.mlu          # 自实现BANG C设备代码
│   └── adapter.py          # 自实现DPS入口
├── test.py                 # 正确性、性能、追踪、导出、验收
├── migration.json          # 当前已验收轮的指针
├── README.md               # 范围、结果、复现和限制
└── results/
    └── <run-id>/           # 每轮独立、不可覆盖的结果目录
```

公共设备代码可以放同库的共享头文件，但必须随Solution完整导出，custom源包中不能混入官方算子代码。函数、变量及运行目录使用真实算子名，避免从abs复制后遗留名称。

统一采用DPS：输出先分配，入口接收输入和输出，负责将结果写入指定输出。例如一元算子为 `run(x, output)` ，稀疏卷积为 `run(a, b, pairs, counts, output)` 。具体签名必须符合本算子的定义，不能强行把所有算子改成一元接口。

## 5 迁移实施顺序

### 5.1 确认语义和支持范围

读取上游v1.8.1源码、API、GTest和目标算子的历史用例。列清输入输出shape、dtype、layout、标量参数、特殊值、别名限制、workspace和计算阶段。不要根据算子名猜测数学语义。

明确本轮支持范围，例如仅FP32连续输入、特定layout或特定标量参数。不支持的组合明确报错，不能自动转换后冒充原配置，也不能为通过测试更改算子数学语义。

本项目中的C/V/MIX分别指矩阵计算、向量计算和两者结合。它是计算语义分类；没有PMU证据时，不把它写成已经实测的AIC/AIV利用率。

### 5.2 整理cases.yaml

先完整迁移已有有效用例，保留case_id及历史来源。新建初始覆盖可从10–15组有效性能配置起步，但这不是完整覆盖的证明；不能为凑数量复制相同配置。

每个case写清shape、dtype、layout、关键参数、数据分布和种子。覆盖小/中/大规模、非对齐尾部、算法或分支边界；正确性额外覆盖零、负数、极值、非恒等索引、多偏移等适用情况。额外正确性检查与性能标签分别计数。

tile只有在真实实现可以控制时才作为变量。记录实际tile或算法选择，不给不可控的官方API编造tile。多个tile实现必须能由标签区分，不能把多份配置汇总成一条标签。

涉及官方GTest时，生成匹配的Prototxt和清单；如有case_sha256，必须与实际文件一致。历史输入和旧cases.json保留。现有YAML解析器是一元/稀疏卷积专用，其他算子需要按其语义扩展，不是任意改YAML就能运行。

### 5.3 写参考与两套实现

先完成可独立运行的CPU参考，再写官方API封装与自实现。两套实现使用同一份输入和相同精度/layout进行比较。官方句柄、描述符、输出和workspace提前准备。

自实现先验证小尺寸，再扩展至完整用例。矩阵或混合算子必须自己实现矩阵阶段；可使用矩阵指令原语，不能调用CNNL代替。初始实现慢于官方可以如实交付，不要删慢case或替换为官方函数。

适配器函数避免重名遮蔽，例如导入运行时函数时使用 `run as run_native` 。不要只测底层C接口，最后必须直接执行导出的adapter入口。

### 5.4 接入统一入口

新算子需要同时检查并扩展：

- 目标算子的test.py及其公共评测器：输入生成、参考、构建、计时、导出和verify。
- 库级run_migration.sh：目前只有五个已迁移算子的白名单；加入新算子并正确路由。
- benchmark.py：发现目标算子、读取用例、并行分配设备、检查完成状态及实现指纹。
- 结果汇总和库级results/migration-current.json。

可以为语义不同的算子增加专用评测器，再复用计时、监控、哈希等公共机制。不要破坏已迁移五个算子的调用和历史离线验收。

跳过已完成结果时，同时比较YAML和实现源码指纹。实现、适配器、公共设备头文件或实际加载链改变后必须重测，不能仅凭“用例没变”沿用旧标签。

## 6 服务器环境与设备调度

服务器历史环境为CNToolkit 4.7.2、MLU-OPS v1.8.1、torch_mlu。开始时重新核对，不能把这份记录当作服务器永不变化的事实。已有环境可参考：

```bash
cd "$HOME/zcx-kernel-benchmark/kernel-benchmark"
source "$HOME/zcx-kernel-benchmark/env.sh"
export BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark"

command -v cncc
cncc --version
command -v cnmon
command -v cnperf-cli
cnperf-cli --version
```

已有运行环境通常为 `.venv-flaggems/bin/python` ，safetensors等位于工作区 `tools/trace-python` 。官方构建通常在 `.checks/mlu-ops-v1.8.1-configure/` ，设备编译目标为 `mtp_613` 。以实际环境脚本和构建函数为准，不默认需要sudo、系统升级或重新安装全部工具。

每次实际测试前检查目标卡的利用率、显存及计算进程，并做连续采样。利用率瞬时为0%不等于独占空闲。运行中持续记录CNMon和进程归属，发现外部任务则拒绝将该轮发布为正式数据。

用户指定多张空闲卡时，并行分配不同算子或case分片；每张卡同一时刻只运行一个性能采集任务。当前统一入口主要按算子分配卡，多卡清单不表示同一算子自动拆分。需要case分片时实现显式分片与无遗漏合并，不能声称现有脚本已经支持。

不要把同一清单依次在所有卡重复一遍当作并行加速。按算子分配与跨卡重复测量是不同实验设计，后者需要用户明确要求。

## 7 固定测量口径

当前新格式协议如下；算子确有技术限制时记录协议差异，不能静默变更：

| 项目 | 约定 |
| --- | --- |
| 预热 | 每套实现50次，测量前同步 |
| Graph | 捕获10次调用，每批重放10次，共100次调用 |
| 正式计时 | 5批，使用MLU设备事件，记录每批每次调用均值 |
| 计时内 | 待测实现的完整设备计算，包括内核内部搬运、打包和中间计算 |
| 计时外 | 编译、输入生成、主机到设备复制、输出分配、句柄/描述符建立、正确性校验和profiling |
| 缓存 | 复用，不主动刷新 |
| 参考 | CPU参考用于正确性；同卡PyTorch参考延迟另测 |
| 追踪 | 独立于正式计时，采集真实设备活动 |

每批延迟为设备事件区间除100次。 `device_latency_us` 是5批均值的中位数； `device_mean_latency_us` 是5批均值的平均值；Trace中的 `latency_ms` 使用平均值除1000。保留两种统计量的准确名称，不能混为一列。

每个case、每个实现、每个设备和实际实现配置都有自己的标签。不能用整个算子类别的中位数代替每条标签，也不能把不同输入规模的最大最小值解释为同一case的运行波动。

容差按语义和dtype明确设置。现有abs/sqrt为FP32的atol/rtol=1e-5、FP16的2e-3；现有三个稀疏卷积为FP32的0.003。这些数值不是所有新算子的通用容差，不得为掩盖实现错误随意放宽。

需要官方GTest独立验证：其生成器和CNRT notifier标签单独归档，不与共享safetensors输入的官方API/custom标签合并。仅当用例和物理卡等身份条件符合现有验收规则、旧证据仍可校验时复用GTest，并写明本轮未重跑。不能把复用说成新实测。

## 8 内核身份与自实现隔离验收

不能根据代码中的字符串手填kernel_name。现有直接API测试通过torch.profiler的MLU活动采集，官方GTest通过CNPerf采集；从真实设备事件关联到case和solution。

一个算子可启动多个内核，保存完整名称与次数，不只选择“看起来最像主内核”的一个。自实现只允许预期的自有内核；混合算子还应实际出现自己的矩阵和向量阶段。追踪命名规则按目标实现扩展，不能照搬abs或稀疏卷积名字。

至少完成以下检查：

1. 对custom.so执行readelf、nm和ldd，检查直接依赖、动态符号和传递依赖，无MLU-OPS/CNNL等算子库导入，无缺失依赖。基础C/C++运行库允许。
2. 单独启动进程，只加载custom适配器并运行全部目标用例，确认未导入官方加载器；可沿用现有禁止ctypes打开官方算子库的检查。不能据此宣称整个Python进程没有框架依赖。
3. 单独测试官方adapter和自实现adapter的DPS签名、结果、输出复用与适用边界。
4. 导出的custom Solution只包含实际自实现的完整源文件与依赖，官方Solution另存，不把评测器或官方源码一起塞入custom源包。

## 9 必须生成的结果

每轮写入新的results/run-id，不覆盖历史目录。至少保留以下文件或等价的、明确说明的组织：

| 文件 | 内容 |
| --- | --- |
| cases.yaml、config.json | 本轮用例和协议快照 |
| blob/*.safetensors | 实际输入，包含主机元数据 |
| definitions/ | 数学定义、轴、shape、dtype、约束和参考 |
| solutions/ | 实现、DPS入口、完整源码和构建依赖 |
| workloads.jsonl | 具体配置、UUID及输入引用 |
| observations.jsonl | 原始批次、调用数、设备延迟及参考延迟 |
| labels.jsonl | 逐case最终标签、误差、实际内核身份 |
| traces.jsonl | Definition/Solution/Workload/Evaluation关联 |
| dispatch.chrome.json | 原始设备活动追踪 |
| build.json、build.log | 编译命令、上游commit、源码及库指纹 |
| custom-isolation.json | 自实现依赖与符号隔离证据 |
| environment.json、protocol.json | 卡号、硬件、工具版本、精确计时定义 |
| device-monitor.jsonl、空闲检查日志 | 设备独占证据 |
| official-gtest.json及所引用归档 | 官方GTest与CNPerf证据 |
| artifacts.sha256.json | 不可变输入、结果、追踪等文件哈希 |
| acceptance.json | 离线验收报告 |

成功后才更新算子migration.json和库级新格式索引。失败保留日志和failure.json，不写PASSED，不覆盖原正式指针。移动归档后检查全部相对引用，避免GTest索引或blob只在服务器绝对路径上能找到。

## 10 命令与接入边界

下面是现有abs入口的真实用法，用于理解流程：

```bash
cd "$HOME/zcx-kernel-benchmark/kernel-benchmark"

# 查看计划，不使用板卡
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --operator mluops/abs --dry-run

# 0号卡重测abs，脚本仍会先检查空闲
BENCH_WORKSPACE="$HOME/zcx-kernel-benchmark" \
  bash Cambricon/MLU580-X4/MLU-ops-v1.8.1/run_migration.sh \
  abs 0 your-unique-run-id

# 已有结果离线验收，不需要MLU
python3 Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/test.py --verify \
  Cambricon/MLU580-X4/MLU-ops-v1.8.1/abs/results/your-unique-run-id
```

新算子完成第5.4节接入后才能替换上述abs使用。禁止把这些命令宣称为当前已支持所有77项算子的通用迁移器。

同卡并行冲突应由调度避免；多算子可通过统一入口分配卡。例如已迁移的abs与sqrt：

```bash
python3 benchmark.py --platform mlu580-x4 --format flashinfer \
  --workspace "$HOME/zcx-kernel-benchmark" --devices 0 1 \
  --operator mluops/abs --operator mluops/sqrt --all
```

## 11 完成标准与交付

迁移完成需要同时满足：

- 目标算子的参考、官方、自实现和DPS入口齐全，数学语义、支持范围和限制明确。
- 全部目标case正确性通过；特殊值、尾部和关键分支有适用的额外设备检查。
- 全部性能标签有完整5批计时和真实内核身份；混合阶段有实际计算证据。
- custom二进制、初始化与源包不依赖官方算子实现，独立入口检查通过。
- 空闲卡检查和持续监控通过；没有外部任务污染的结果才发布。
- 每case的输入、实现、环境、标签和原始日志可以追溯，哈希和相对引用通过离线验收。
- YAML或实现改变会触发重测；统一入口dry-run和所修改逻辑对应的本地回归通过。
- README写明数据位置、逐case结果、计时口径、硬件、版本、覆盖范围、慢于官方的事实及复现命令。

在仓库根可执行现有回归：

```bash
python3 -m unittest discover -s tests
```

新功能补充真正能发现错误的回归；不要只检验文件存在。只有静态/CPU检查而未获得设备结果时，交付状态写“代码已准备，设备验收未完成”。

提交按代码、实测数据、README与索引分批。只有本次用户授权上传时才推送指定分支，确认push输出或远端HEAD，不能仅凭本地commit宣称GitHub已更新。没有服务器时交付脚本、运行指令和待验收项，不能编造结果。

服务器可能有历史未提交改动，先检查，不执行reset清除。SSH使用用户新提供的凭据，不把token、密码或私钥写进代码、日志或文档；连接和断开遵守本次用户要求。本说明本身不包含可用登录凭据。

最后向用户报告目标算子、实测case/标签/批次数、实际内核、隔离结果、局限、数据入口、提交与推送状态、SSH是否已断开。
