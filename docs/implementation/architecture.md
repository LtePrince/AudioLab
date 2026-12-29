# AudioLab 代码架构

## 1. 范围与数据流

本文描述 [AudioLab 后端](../../)的源码、数据契约和运行入口。用户场景和验收条件见[功能设计](../design/features.md)。

**投影、语料构建、在线制样可以独立运行。** 调整数据划分可复用同一份投影，再构建语料及相应的自回归词表。改变词频阈值只需重建自回归词表。训练和评测读取固定的清单与划分，不会触发索引或投影。

```mermaid
flowchart TD
    A["原始曲库 · info.txt、音频、谱面"] --> B["index_collection · 原始清单"]
    B --> C["read_pgr · PhigrosChart"]
    C --> D["FourKeyProjector"]
    C --> FX["FreeXProjector · 连续坐标"]
    D --> O["单谱 · PGR v3"]
    D --> E["批量 · 四轨 PGR、投影清单和审计"]
    E --> F["CorpusBuilder · 筛选、分组与划分"]
    F --> G["训练语料 · manifest.json + splits.json"]
    G -->|"仅 train"| H["VocabularyBuilder · 冻结词表"]
    G --> I["open_index / read_chart"]
    I --> J["training/data · 样本、采样、组批"]
    H -->|"仅 AR"| J
    K["原录音"] --> L["model/frontend · 波形、Mel 和帧时间"]
    L --> J
    L --> M["Predictor · 推理"]
    J --> N["训练与快照"]
    N --> M
```

## 2. 源码布局

以下路径相对 `src/audiolab/`。仓库根目录的 [script/](../../script/) 负责命令行参数和调用入口，包内代码不导入脚本。

| 模块 | 职责与入口 |
| --- | --- |
| [types/](../../src/audiolab/types/) | 共享类型按用途分包。`charts` 描述谱面，`datasets` 描述数据清单和词表，`models` 描述声学输入与网络输出，`training` 描述样本和监督数据 |
| [utils/](../../src/audiolab/utils/) | `charts` 处理单份谱面，`datasets` 处理曲库、投影清单、语料和词表。`files`、`constants` 和 `log` 提供基础工具 |
| [preprocessing/](../../src/audiolab/preprocessing/) | `indexing/` 扫描、校验和遍历曲库。`projection/` 负责纯算法。`pipeline.py` 组合投影器和写入器，`writers.py` 和 `audit.py` 写产物 |
| [corpus/](../../src/audiolab/corpus/) | `builder.py` 组合投影来源。`filtering.py`、`splitting.py`、`validation.py` 分别管理筛选、划分和发布校验。`augmentation.py` 和 `vocabulary.py` 各有独立入口 |
| [training/data/](../../src/audiolab/training/data/) | `dataset/` 按任务制样，`transforms/` 在线增强，`sampler.py` 规划批次，`collator/` 组批，`loader.py` 装配 PyTorch DataLoader，`inspection.py` 检查语料 |
| [model/frontend/](../../src/audiolab/model/frontend/) | 训练及推理共用的波形解码、Mel 特征、帧时钟和音频组批 |
| [model/](../../src/audiolab/model/) | `tokenizer/` 使用冻结词表，`encoder/` 编码声学输入，`two_stage/` 和 `e2e_ar/` 实现两条路线 |
| [config/](../../src/audiolab/config/) | 模型和训练配方的类型、继承与验证。离线模块各自拥有 `config.py` |
| [training/](../../src/audiolab/training/)、[inference/](../../src/audiolab/inference/)、[evaluation/](../../src/audiolab/evaluation/) | 训练目标与优化、生成策略、评测指标 |
| [cli/](../../src/audiolab/cli/)、[api/](../../src/audiolab/api/)、[runtime/](../../src/audiolab/runtime/) | 命令行、工作台接口、实验管理、快照、预测、任务和导出 |

`preprocessing` 与 `corpus` 通过版本化文件交接，项目内仅依赖各自模块、`types` 和 `utils`，两者均可在不加载 PyTorch 的情况下运行。训练侧通过 `utils` 读取冻结产物。推理入口只依赖模型前端和快照，不加载训练管线。[依赖测试](../../tests/test_boundaries.py) 覆盖静态导入和独立进程实际加载的模块。

## 3. 共享类型和工具

### 3.1 导入入口

`types` 和 `utils` 的根包保持轻量。调用方从职责对应的子包导入，子包在 `__init__.py` 中用 `__all__` 声明公共接口。以曲库索引和谱面转换为例，读取清单、解析单谱、计算文件摘要分别使用以下入口。

```python
from audiolab.types.charts import FourKeyChart, PhigrosChart
from audiolab.types.datasets import RawManifest
from audiolab.utils.charts import read_pgr, write_four_key_pgr
from audiolab.utils.datasets import raw_collection, read_manifest
from audiolab.utils.files import file_hash
```

| 类型入口 | 实现与职责 |
| --- | --- |
| [types/charts](../../src/audiolab/types/charts/) | [source.py](../../src/audiolab/types/charts/source.py) 定义原谱，[four_key.py](../../src/audiolab/types/charts/four_key.py) 定义四轨音符、单谱投影结果和事件转换，[freex.py](../../src/audiolab/types/charts/freex.py) 定义连续坐标谱，[events.py](../../src/audiolab/types/charts/events.py) 定义同步事件和时间缩放 |
| [types/datasets](../../src/audiolab/types/datasets/) | [collection.py](../../src/audiolab/types/datasets/collection.py) 定义曲库清单和曲目文件，[projected.py](../../src/audiolab/types/datasets/projected.py) 定义批量投影清单，[corpus.py](../../src/audiolab/types/datasets/corpus.py) 定义曲目与语料，[vocabulary.py](../../src/audiolab/types/datasets/vocabulary.py) 定义有序事件词表 |
| [types/models](../../src/audiolab/types/models/) | [audio.py](../../src/audiolab/types/models/audio.py) 定义波形、声学特征和音频批次，[outputs.py](../../src/audiolab/types/models/outputs.py) 定义编码器、规划器和编排器的输出。训练与推理共用 |
| [types/training](../../src/audiolab/types/training/) | [samples.py](../../src/audiolab/types/training/samples.py) 定义逐曲样本，[batches.py](../../src/audiolab/types/training/batches.py) 定义各任务的批次、监督目标和损失输出 |

离线阶段只使用 `types.charts` 和 `types.datasets`。需要张量的类型集中在 `types.models` 和 `types.training`。推理可以导入前者，无需加载训练样本、组批代码或损失函数。

| 工具入口 | 实现与职责 |
| --- | --- |
| [utils/charts](../../src/audiolab/utils/charts/) | [pgr/](../../src/audiolab/utils/charts/pgr/) 负责 PGR 时钟、解析和写入。`freex.py` 写单份 FreeX 谱面，`events.py` 编解码事件谱，`alignment.py` 匹配时刻 |
| [utils/datasets](../../src/audiolab/utils/datasets/) | `collection.py` 读写曲库清单并解析曲目元数据，`projected.py` 读写四轨投影清单并写入 FreeX 索引，`corpus.py` 管理语料文件，`vocabulary.py` 读写词表，`paths.py` 解析默认路径 |
| [utils/files](../../src/audiolab/utils/files/) | `storage.py` 校验相对路径、计算文件摘要、检查磁盘余量并原子提交文件。`json_io.py` 负责 JSON 编码、内容指纹和写入。`exclusive=True` 保护已有文件 |
| [utils/constants](../../src/audiolab/utils/constants/) | `chart.py` 定义键型顺序、PGR 编号、每拍 tick 数与四轨中心。`files.py` 定义原始曲库目录名、音频扩展名、上传上限和磁盘预留量。目录解析与写入保护共用 `RAW_CHARTS` |
| [utils/log](../../src/audiolab/utils/log/) | [logger.py](../../src/audiolab/utils/log/logger.py) 提供 `get_logger(__name__)` 和 `configure_logging()`。日志按 `debug`、`info`、`warning`、`error` 四个级别过滤 |

`utils` 本身不初始化设备、模型或随机状态。[runtime/device.py](../../src/audiolab/runtime/device.py) 选择 CPU 或 CUDA 并迁移批次。[runtime/seed.py](../../src/audiolab/runtime/seed.py) 为 Python、NumPy、PyTorch 设置随机种子，保存并恢复随机状态。

### 3.2 谱面对象

[types/charts](../../src/audiolab/types/charts/) 定义谱面的时间和结构约束。对象内部统一使用从音频起点算起的秒数。

| 对象 | 组成 | 消费者 |
| --- | --- | --- |
| `PhigrosChart` | 原格式版本、偏移、各判定线 BPM、文件顺序的 `SourceNote`。音符保留判定线、上下侧、原下标、原始位置和触发时横坐标 | 原曲预览、投影器 |
| `FourKeyChart` | 录音时长、输出 BPM 和排序后的 `Note(time, lane, kind, end)`。轨道为 0 至 3，长按保留结束时刻 | 单谱投影结果、静态 PGR 读写 |
| `FreeXChart` | 录音时长与 `FreeXNote` 序列，保留触发时的连续横坐标、时刻、键型和原判定线索引 | FreeX 导出 |
| `Chart` | 严格递增的 `Event(time, actions)`。同刻动作按轨道和键型规范排序，重复动作保留，长按由开始和释放配对 | 标准数据集、模型预测、评测与运行时导出 |

需要同步事件时显式调用 `FourKeyChart.to_event_chart()`。例如一个 Tap 与一个 Hold 同时开始，随后只有 Hold 结束，四轨谱中有两个音符，事件谱中有两个时刻、三个动作，规划器只取第一个时刻。词表映射发生在事件对象构造之后。

### 3.3 日志

程序入口调用一次 `configure_logging()`，默认从 `info` 开始输出。模块通过 `get_logger(__name__)` 获取 Python 标准日志对象，可以在入口配置之前创建。短名称和脚本名称会自动加上 `audiolab.` 前缀。

```python
from audiolab.utils.log import LogLevel, configure_logging, get_logger

log = get_logger(__name__)

# 自己编写的脚本在入口配置，AudioLab CLI 已经代为配置。
configure_logging(LogLevel.DEBUG)
log.debug("batch=%d frames=%d", 3, 2048)
log.info("Starting epoch %d", 1)
log.warning("Skipping empty batch %d", 3)
log.error("Checkpoint missing for run %s", "trial-01")
```

| 最低级别 | 输出内容 | 适用场景 |
| --- | --- | --- |
| `debug` | DEBUG、INFO、WARNING、ERROR | 排查张量形状、配置与执行路径 |
| `info` | INFO、WARNING、ERROR | 记录训练启动、推理使用的模型等关键步骤 |
| `warning` | WARNING、ERROR | 提示可恢复异常或评测不完整 |
| `error` | ERROR | 记录任务失败。在 `except` 中用 `log.exception(...)` 保留堆栈 |

临时脚本也可使用 `from audiolab.utils import log`，直接调用 `log.debug()`、`log.info()`、`log.warning()`、`log.error()`。传入消息模板与参数可延后字符串格式化。日志包含时间、级别、记录器名称、调用文件和行号。默认写入 `stderr`，可以用 `configure_logging("debug", stream=stream)` 指定文本流，流由调用方管理。

导入模块或获取日志对象时沿用宿主配置。显式配置只管理 `audiolab` 命名空间下的控制台处理器，保留宿主安装的其他处理器，并停止向根日志器传播。重复配置可修改阈值或切换文本流。命令行通过 `with logging_scope(level)` 临时配置日志，在命令结束或抛出异常时恢复调用方的配置。通过其他服务嵌入 FastAPI 时，可以继续使用宿主日志配置。

## 4. 原始清单与 4K 投影

### 4.1 建立来源清单

[index_collection](../../src/audiolab/preprocessing/indexing/scanner.py) 扫描目录并调用[曲库清单和元数据读写](../../src/audiolab/utils/datasets/collection.py)和[资源校验](../../src/audiolab/preprocessing/indexing/validation.py)。工作台预览复用相同的清单和 `info.txt` 读取器。

1. `manifest_path` 检查目标目录、文件名和覆盖策略。`track_folders` 按目录名遍历可见子目录。
2. `local_file` 将文件限制在对应的曲目目录内。`read_info` 提取 `Song`、`Chart`、`Picture`、`Level`、`Recording`。`parse_level` 将 `IN Lv.14.7` 拆为 `"level": "IN"` 和 `"difficulty": 14.7`。
3. `validate_audio` 分块解码并检查帧数与有限采样值，返回时长。`validate_chart_json` 检查 JSON 对象。PGR 版本、音符和时钟在解析谱面时校验。
4. `file_hash` 分别生成 `audio_hash` 和 `source_hash`。`write_manifest` 一次提交当前来源的 `manifest.json`，顶层为 `format`、`source` 和 `tracks`。

离线处理和工作台预览都要求曲库清单显式提供 `format`、`source` 和 `tracks`，格式固定为 `audiolab.raw/1`，文件路径相对于清单所在目录。每首曲目的 `info.txt` 需提供 `Song` 和 `Chart`。[默认曲库](../../src/audiolab/utils/datasets/paths.py)为 `datasets/rawchart/phigros` 和 `datasets/rawchart/outsources`，清单中的 `source` 取曲库目录名。每个来源独立提交，后一个来源失败时不会回滚已完成的来源。

### 4.2 从原谱 JSON 得到四轨音符

原谱版本只影响输入解析。当前曲库包含 6 份 PGR v1 和 294 份 PGR v3 原谱。[parse_pgr](../../src/audiolab/utils/charts/pgr/reader.py) 解析判定线运动和音符，v1 的压缩坐标由 `_Trajectory` 解包。两个版本都生成 [PhigrosChart 和 SourceNote](../../src/audiolab/types/charts/source.py)，原始版本记录在 `PhigrosChart.format_version`。两个投影器都接收这一组类型。

[project_4k.py](../../script/project_4k.py) 使用 [ProjectionSettings](../../src/audiolab/preprocessing/config.py) 读取映射规则。单谱调用 `project_one`，批量调用 `project_4k`。两者都使用 `FourKeyProjector`。

| 阶段 | 调用 | 输入和输出 |
| --- | --- | --- |
| 读取清单 | [read_manifest](../../src/audiolab/utils/datasets/collection.py) | 输入目录或清单路径，检查格式和 ID 唯一性。单谱按 ID 选择，批量由 `iter_sources` 顺序遍历 |
| 校验文件 | `validate_files` | 限制路径、检查非空和摘要，核对录音时长。批量必须有音频，曲绘可选 |
| 解析原谱 | [read_pgr](../../src/audiolab/utils/charts/pgr/reader.py) | 按各判定线的时钟和触发坐标得到 `PhigrosChart` |
| 映射音符 | [FourKeyProjector.project](../../src/audiolab/preprocessing/projection/four_key.py) | `assign_lanes` 分轨，`resolve_conflicts` 处理长按重叠和同刻动作上限，返回 `FourKeyChart`、逐键决策和冲突组 |
| 写入谱面 | [write_four_key_pgr](../../src/audiolab/utils/charts/pgr/writer.py) | 单谱写指定文件，批量写 `charts/000000.json` 等编号文件。均为 UTF-8、两空格缩进、末尾换行 |

- **时间。** `parse_pgr` 支持 PGR v1 和 v3。每条判定线独立计算 `t = offset + tick × 60 / (32 × BPM)`。长按终点用 `tick + holdTime`。秒数保留到小数点后 12 位，避免浮点噪声拆散同刻动作。
- **位置。** 在按下时刻对判定线移动和旋转做线性插值。归一化横坐标为 `x = 线中心横坐标 + positionX × 9 / 160 × cos(旋转角)`。v1 先解开压缩坐标。长按按起点落轨。
- **分轨。** `project` 将横坐标分给最近的轨道。距离完全相等时取靠左的轨道。逐键记录中的 `tie` 还包含距离差小于 `1e-12` 的近似等距情况。
- **配置。** [ProjectionSettings](../../src/audiolab/preprocessing/config.py) 从 TOML 的 `[projection]` 读取规则。`max_actions_per_lane` 只接受整数 `1` 或 `2`，默认 `2`。`count_releases` 必须为布尔值 `true`。长按起止各占一个动作，持续期间不占位。
- **长按。** [冲突处理](../../src/audiolab/preprocessing/projection/conflicts.py) 按起点稳定排序，逐轨与上一条保留的长按比较。起点早于上一条终点时，移除新长按并标记 `overlapping_hold`。起点等于上一条终点时，双动作配置保留两条长按，单动作配置移除新长按并标记 `action_limit`。两种情况下，移除的长按都用 `blocked_by` 记录上一条的 `source_index`，其松键不再占用后续时刻。
- **其他动作。** 按时刻和轨道分组，扣除保留的长按在起止时刻占用的动作数，再按原谱顺序接受 Tap、Drag 和 Flick，超过上限的音符标记为 `action_limit`。
- **复查。** `source_index` 对应源对象中的音符序号，`line / side / index` 定位原始 JSON。`project_one` 只返回谱面，批量模式另外保存决策与冲突记录。被移除的长按只在起点计入 `removed`。若原定松键时刻也有冲突记录，该音符列入 `previously_removed`，避免重复计数。

[write_four_key_pgr](../../src/audiolab/utils/charts/pgr/writer.py) 输出 PGR v3。原偏移已计入时刻，输出 `offset` 为零。唯一的水平静止判定线使用音符总数最多的 BPM 组，并列时按判定线顺序选择。`--bpm` 可覆盖输出时钟。`notesAbove` 中的 `positionX` 依次对应 `-3.75、-1.25、1.25、3.75`，`notesBelow` 为空，长按用 `holdTime` 表示。

`parse_four_key_pgr` 按原音频时长回读并校验单线和固定落点。`decode_pgr_v3` 将校验后的谱面转成 `Chart`，供训练语料读取和曲包回读校验使用。

### 4.3 批量投影

[ProjectionPipeline](../../src/audiolab/preprocessing/pipeline.py) 逐首读取 `PhigrosChart`，把投影结果交给[写入器](../../src/audiolab/preprocessing/writers.py)。单个来源保留原 ID，多个来源使用 `来源名:原ID`。清单保留原 ID、难度、文件摘要和录音组，并以相对路径引用原音频和可选曲绘。

- `FourKeyWriter` 写 `charts/*.json`、`manifest.json`、逐键决策 `projection/*.json`、冲突记录 `projection/conflicts.jsonl` 和汇总 `audit.json`。清单记录音符数与去重后的接触时刻数，后者包含长按释放。来源自带的划分标签仅作为元数据保留。
- `FreeXWriter` 保存音符触发时的连续横坐标，适合复查原始落点。现有两条训练路线只接受 4K 语料。

批量产物通过 [publish](../../src/audiolab/utils/files/storage.py) 暂存，整批成功才提交。`project_4k --mode batch --replace` 仅允许替换同格式的投影目录，发现额外文件或符号链接时拒绝替换。单谱输出由 `export_one` 检查目标位置，拒绝写入原曲库及其链接路径，也不会覆盖已有文件。

### 4.4 独立构建语料和词表

1. [CorpusBuilder](../../src/audiolab/corpus/builder.py) 从一个或多个投影清单选择曲目。投影规则需一致。`[filter]` 可按 `levels` 和 `styles` 筛选，空列表接受所有值。保留唯一的 ID，重名时用来源名限定。
2. [assign_splits](../../src/audiolab/corpus/splitting.py) 将 `recording` 相同或 `audio_hash` 相同的曲目合并为组，包括传递关联。显式传入的固定划分、来源标签与仅训练集约束优先。冲突或不明确的短 ID 会中止构建。`SplitStrategy` 通过 `SplitPool` 获得待划分录音组的定数和各集合已固定的定数，只能为待划分的组指定归属。
3. [write_corpus](../../src/audiolab/utils/datasets/corpus.py) 在语料目录保存引用清单和 `splits.json`，记录来源指纹、筛选条件和划分规则。`open_index` 回读并验证两份文件的联合指纹、曲目归属、录音隔离与折外取音条件。`--replace` 只替换已验证、无额外文件的独立语料。
4. [augment](../../src/audiolab/corpus/augmentation.py) 可选地将训练集变速，写出独立的 4K 投影来源。音频、谱面和预测取音时刻同步变化。派生曲目保留父 ID 和录音组，只能进入训练集。新语料可以直接引用这批变体，无需再投影。
5. [VocabularyBuilder](../../src/audiolab/corpus/vocabulary.py) 只用训练集选词。词条确定后，`measure_coverage` 才统计各集合的未知组合。每份语料可构建多份不同阈值的词表。两阶段训练无需词表。

#### 按谱面定数分层

默认策略 [DifficultyStratifiedSplit](../../src/audiolab/corpus/stratification.py) 在清单的 `split_source.algorithm` 中记录为 `difficulty-quantile-recording/1`。分层使用数值 `difficulty`。`level` 只用于筛选，同属 IN 的 13.5 和 15.3 会排在不同位置。

1. 按谱面数和配置比例计算各集合的整数配额。先向下取整，剩余名额优先分给小数部分较大的集合。默认训练、验证、测试占 85%、10%、5%。
2. 将定数从小到大排列。目标为 `q` 份的集合在全库排序中均匀选取 `q` 个分位点，第 `i` 个位置为 `(i + 0.5) / q`，从 0 开始计数。例如测试集有 15 份时，目标位置约为全库的 3.33%、10%、16.67%，依次直至 96.67%。这样即使单个定数的谱面很少，测试集仍能覆盖不同难度区间。
3. 固定谱面先占用靠近其定数排名的名额。按组内谱面数从多到少处理未固定的录音组，同样大小的组按定数顺序分配。优先选择能容纳整组、下一个空闲分位点最靠前的集合。同一录音组只决定一次归属，组内各谱面按自身定数参与计数。固定归属与录音隔离优先，无法整组放入时允许配额偏差。
4. 定数相同时按种子与录音组标识的摘要排序，默认种子为 42。缺失定数的谱面单独排在所有已知定数之后。输入顺序不影响归属。增删谱面或修改筛选条件会改变全库分位点，如需保留已有划分，请传入 `--splits`。

## 5. 训练数据与模型

### 5.1 只读语料与冻结词表

以下示例路径相对 `datasets/`。数据目录可作为整体移动，需保留各目录之间的相对位置。已被语料引用的投影建议使用新版本目录重建，避免旧语料的摘要失效。

| 示例路径 | 格式与消费方式 |
| --- | --- |
| `rawchart/phigros/manifest.json` | `audiolab.raw/1`，供离线投影与原谱预览读取 |
| `rawchart/outsources/manifest.json` | `audiolab.raw/1`，独立索引外部曲库，当前为空 |
| `processed/phigros_4k_v1/` | 清单为 `audiolab.projected-4k/1`，谱面统一为静态四轨 PGR v3，另存审计记录，投影阶段不划分数据 |
| `processed/phigros_freex_v1/` | 清单为 `audiolab.freex-index/1`，谱面统一为 `audiolab.freex/1`，保留连续横坐标 |
| `corpora/4k_v1/` | `audiolab.corpus/1`，由 `manifest.json` 和 `splits.json` 组成。`read_chart` 按需校验谱面摘要，再将完整的四轨音符转换为同步事件 |
| `vocabularies/4k_v1_full/vocabulary.json` | `audiolab.vocabulary/2`，[load_vocabulary](../../src/audiolab/utils/datasets/vocabulary.py) 校验产物摘要、训练集及投影指纹 |

CLI 和服务默认读取 `corpora/4k_v1`，缺少语料时需要先构建。对 `corpora/<名称>` 使用 AR 训练时，默认词表为 `vocabularies/<名称>_full`，CLI 可用 `--vocabulary` 显式指定。

[open_index](../../src/audiolab/utils/datasets/corpus.py) 只接受 `audiolab.corpus/1`，从 `split_source.sources` 确定投影目录。语料以相对路径引用音频和投影谱面，`timestamp_count` 用于批次预算和回读校验。训练、复用语料划分和覆盖语料均执行相同的清单校验。独立的 `splits.json` 可直接指定曲目归属。预测和评测使用的 [事件谱](../../src/audiolab/utils/charts/events.py) 必须声明 `audiolab.4k/1`，不能直接充当训练谱面。

双动作语料 `4k_v1` 由 300 首 Phigros 原谱生成，使用默认配置重新划分，未指定固定曲目。训练、验证、测试分别为 255、30、15 首。以全部 51 个定数为阈值，分别计算各集合和全库中定数不超过该阈值的谱面占比。三个集合相对全库的最大累计占比差依次为 0.24、1.67、3.33 个百分点。该版审计记录从 269,639 个原始音符中排除 297 个重叠长按、1,049 个超限按键，保留 268,293 个四轨音符，合并成 229,321 个同步事件。以上数字对应这份清单，换数据后以 `inspect` 和对应的审计文件为准。

[词条选择](../../src/audiolab/corpus/vocabulary.py) 依次按训练出现次数、覆盖录音组数量和理论码排序。单动作配置下，每轨有空状态和 5 种单动作（含松键）。双动作配置还允许 15 种可重复的无序动作对。计入全空状态时，两种配置的四轨理论组合上限分别为 `6⁴` 和 `21⁴`。两者共用理论编码和 AR 模型实现，模型只按训练集筛选出的稠密 ID 查表。`4k_v1_full` 从双动作训练集的 195,441 个同步事件中选出 661 项，训练集没有未知事件，验证集和测试集分别有 45 和 16 个未知事件。

单动作语料 `4k_single_v1` 复用相同的 300 首原谱和 `splits.json`。投影排除 296 个重叠长按、7,206 个超限音符，保留 262,137 个音符，合并成 229,314 个同步事件。训练集的 195,434 个事件产生 284 个普通词条，训练、验证、测试分别有 0、27、6 个未知事件。加上 EOS 后，事件头有 285 个输出类别。BOS 和未知词只用于输入。

### 5.2 从录音到批次

[Recipe.load](../../src/audiolab/config/recipe.py) 按 TOML 文件所在目录解析 `extends`，逐字段合并后校验配置。离线投影、训练配方和评测配置各有入口。

| 配置 | 影响范围 |
| --- | --- |
| [preprocessing/4k.toml](../../configs/preprocessing/4k.toml)、[preprocessing/4k_single.toml](../../configs/preprocessing/4k_single.toml) | 同轨同刻分别允许最多 2 个和 1 个动作，均计入松键 |
| [corpus/4k.toml](../../configs/corpus/4k.toml) | 语料筛选、划分比例和随机种子 |
| [corpus/vocabulary.toml](../../configs/corpus/vocabulary.toml) | 词频、覆盖录音数、风格和词表上限 |
| [training/common/base.toml](../../configs/training/common/base.toml) | 音频、加载预算、优化器和通用解码参数 |
| [training/e2e-ar/1000.toml](../../configs/training/e2e-ar/1000.toml) | 复用双动作基线的训练参数，每轮验证、每 20 轮保存一份权重 |
| [training/e2e-ar/adaln.toml](../../configs/training/e2e-ar/adaln.toml) | 继承 E2E AR 基础配方，加入连续谱面定数和 Decoder AdaLN，默认 50 轮、每 5 轮保存 |
| [training/encoders/lfr.toml](../../configs/training/encoders/lfr.toml) | 默认拼接 4 帧，每 2 帧取一次。编码器 128 维、4 头、3 层 |
| [two-stage.toml](../../configs/two-stage.toml)、[e2e-ar.toml](../../configs/e2e-ar.toml) | 选择模型、训练目标和解码策略。`smoke.toml` 与 `smoke-ar.toml` 提供小规模测试配置 |
| [evaluation/](../../configs/evaluation/) | 标准、诊断和完整评测，控制容差、窗口、随机种子及音频对照 |

1. [loader.py](../../src/audiolab/training/data/loader.py) 按阶段和划分装配数据集、采样器与组批器。[sampler.py](../../src/audiolab/training/data/sampler.py) 按填充后的帧数、事件数、查询单元数控制批次，单曲超出预算时报错。
2. [training/data/dataset](../../src/audiolab/training/data/dataset/) 读取单曲与标签。[Compose 与 RandomSpeed](../../src/audiolab/training/data/transforms/) 对音频和谱面成对操作，采样器用相同的种子、轮次和曲目 ID 预估变速时长。验证和推理关闭增强。只缓存无增强特征。
3. [model/frontend](../../src/audiolab/model/frontend/) 将波形转为单声道。基础配方使用 22,050 Hz、2,048 样本窗、256 样本帧移，提取 80 维 log10 Mel。每一帧保留中心时刻。
4. [training/data/collator](../../src/audiolab/training/data/collator/) 对齐音频和各任务标签。`AudioBatch.mel` 的维度为批量、帧数、Mel 通道。`times`、`mask`、`durations` 分别保存真实时刻、有效帧和原始时长。
5. [model/encoder](../../src/audiolab/model/encoder/) 通过 LFR 加线性层或 CNN 压缩帧序列，再用双向 Transformer 得到带时间和有效位的声学特征。

### 5.3 两阶段取音与编排

[两阶段网络](../../src/audiolab/model/two_stage/)、[训练目标](../../src/audiolab/training/two_stage.py)和[解码策略](../../src/audiolab/inference/two_stage.py)分别维护。整条路线无需事件词表。

| 阶段 | 批次 | 监督与参数更新 |
| --- | --- | --- |
| `planner` | `PlannerBatch` | 只取包含新按键的时刻。监督网格分类和单元内偏移，更新编码器与规划器 |
| `arranger` | `ArrangerBatch` | 使用参考取音或折外预测时刻，仅在匹配位置监督动作、重复次数和长按时长。冻结编码器和规划器 |
| `joint` | `JointBatch` | 两个分支共享一次音频编码。编排分支使用真实取音，合并两项任务的损失 |

规划器默认按 2 ms 网格查询，推理时按分数筛选并在真实时间上以 25 ms 最小间隔去重。两个不同取音落在同一训练单元会报错。网格宽度、推理去重间隔和评测容差可分别配置。

编排器以当前取音时刻和前一步的动作与时长为条件，预测各轨键型、重复次数和长按秒数。跨解码窗口时保留上一时刻动作及未结束的长按。推理会屏蔽重叠长按，离线投影的每轨动作上限不会自动应用到生成结果。

### 5.4 同步事件自回归

[EventARDataset](../../src/audiolab/training/data/dataset/e2e_ar.py) 从完整动作派生新按键和长按占用状态，再经 [EventTokenizer](../../src/audiolab/model/tokenizer/event.py) 编码。`EventARBatch` 分开保存 `event_ids`、`event_times`、`valid`、`known`、`has_attack` 和 `can_stop`。未知组合保留时刻和长按状态，跳过事件分类损失。

设普通动作组合数为 `V`。事件输出按顺序包含 `V` 个普通词条和一个 EOS。BOS 与 UNK 只进入历史。以当前默认词表为例，`V = 661`，输入嵌入表按全部 664 个 ID 编号，输出有 662 类。

| ID | 作用 |
| --- | --- |
| `0 … V-1` | 同步动作组合，可以解码成谱面事件 |
| `V` | EOS，整份谱面的结束标记，参与词条分类，不写入谱面 |
| `V+1` | BOS，起始输入及批次填充值，填充位置由掩码排除 |
| `V+2` | UNK，保存词表外的历史输入 |

- [EventAR](../../src/audiolab/model/e2e_ar/model.py) 编码音频并解码历史前缀。[时间头](../../src/audiolab/model/e2e_ar/time_head.py) 用整个隐藏向量预测正时间间隔分布。BOS 的时刻固定为 0，首事件和后续事件均按 `t_next = t_prev + Δt` 推进，`Δt > 0`。默认 8 个混合分量，每个分量有权重分数、对数时间的位置和尺度，共 24 个输出值。
- [事件头](../../src/audiolab/model/e2e_ar/event_head.py) 从历史隐藏向量和历史时刻的剩余时长计算 EOS 概率 `p`。普通动作分支用下一时刻查询音频，得到以继续生成为条件的动作分布 `q`。合并后的概率为 `[(1-p) × q, p]`，代码在对数域计算。改变候选时刻会改变动作分数，EOS 分数不读取候选时刻或填充时间。
- [训练目标](../../src/audiolab/training/e2e_ar.py) 使用 Teacher Forcing。历史为 `[BOS, w1, …, wn]`，普通动作查询使用真实目标时刻。分类目标为 `[w1, …, wn, EOS]`，每行在有效事件数对应的位置监督一次 EOS，空谱面直接从 BOS 预测 EOS。时间损失和可选的跳过惩罚仅计算真实事件的正间隔。若参考谱面在 0 秒有首键，保留其动作标签和历史输入。`event` 统计含 EOS 的负对数似然，`eos` 单列其中的结束项，优化目标只计一次。跳过惩罚读取同一 EOS 概率。`history_noise` 可扰动历史时刻，基础配方为 0。
- [自由生成](../../src/audiolab/inference/e2e_ar.py) 使用请求独立的前缀缓存。先提出候选时间，再在合法普通动作和 EOS 中选择一个 ID。选中 EOS 即结束并丢弃候选时间。选中普通动作才写入事件，并将 ID 和绝对时间送入下一步。尚有长按时屏蔽 EOS，同时屏蔽非法释放以及无法在剩余步数和音频时长内闭合的组合。EOS 不消耗普通事件配额。到达音频末尾且无长按时安全结束，达到事件上限后仍选择普通动作会报错。
- [解码配置](../../configs/training/e2e-ar/base.toml) 默认 `sample_time = true`。从第一步起，每步用一个随机分位点从受可用时长约束的[混合对数正态分布](../../src/audiolab/model/distributions.py)中抽取正间隔。事件选择由 `sample` 控制，默认在合法词条中取最高分。两条随机数流由同一请求种子分别构造，固定种子可复现。温度调整采样分支的混合权重或词条分数。
- `infer` 和 `evaluate` 可用 `--seed 43` 换一条采样序列，`--sample` 开启动作与 EOS 抽样，`--no-sample-time` 让每一步使用固定分位数（默认中位数）。含 EOS 的词表可以复用。旧的 25 维时间头与当前模型形状不同，需重新训练。生成缓存版本为 3。

#### 可选的定数条件

v1 的 `[model]` 可以省略全部定数字段。此时使用原始 LayerNorm，保存配置也省略这些字段，现有架构 ID、参数键和推理输入保持不变。v2 在 [adaln.toml](../../configs/training/e2e-ar/adaln.toml) 中启用以下组合。能力由模型配置决定，实验名不参与判断。

```toml
[model]
difficulty_embedding = "mlp"
difficulty_fusion = "adaln"
difficulty_dim = 32
```

1. `Track.difficulty` 取原谱定数，`EventARBatch.difficulty` 每条样本一个数，形状为 `[B]`。启用条件时，加载器提前检查该划分的定数，`inspect` 检查全部划分。缺失、负数或无法表示为有限 float32 的值会触发带曲目 ID 的错误。
2. [difficulty_stats](../../src/audiolab/training/data/difficulty.py) 只读取训练谱面的定数，计算均值和总体标准差。标准差为零时除数取 1。新实验在加载父模型后拟合，`decoder.difficulty.mean` 和 `std` 作为非训练张量随快照保存。续训、验证和推理都复用这两个值。
3. [DifficultyEmbedding](../../src/audiolab/model/conditioning/difficulty.py) 将 `(定数 − 均值) / 标准差` 输入 `Linear(1, 32) → SiLU → Linear(32, 32)`。每个 [DecoderBlock](../../src/audiolab/model/e2e_ar/decoder.py) 独立使用一个零初始化的 `Linear(32, 6 × D)`，将输出分配给自注意力、音频交叉注意力和前馈网络三个子层。
4. 每个子层的 [AdaLN](../../src/audiolab/model/conditioning/adaln.py) 在残差分支入口计算 `(1 + scale) × LayerNorm(x) + shift`。LayerNorm 不含可学习的仿射参数，每首谱面的三组缩放与偏移沿时间维共享。初始调制为零。默认 3 层、宽度 128，共 9 处调制。音频编码、历史时钟、最终归一化、时间头、动作与 EOS 头及损失函数沿用 v1。
5. 训练时整段前缀共用一次计算。逐步推理在 `create_cache` 时计算各层调制并存入当前请求的 `DecodeCache`，跨步复用。要改变目标定数，需要创建新请求。

使用单动作词表的 284 个普通词条时，v1 有 1,597,522 个参数，v2 有 1,672,370 个，增加 74,848 个。两版可共用语料、划分和词表。完整权重按各自配置严格加载。跨版本复用声学编码器可以使用 `--encoder-from`，完整模型初始化和续训仍要求架构一致。

## 6. 实验、评测与存储

### 6.1 训练与恢复

[experiments.train](../../src/audiolab/runtime/experiments.py) 按批次名加锁，读取语料和配方，构造模型并配置可训练参数。[engine.run_epoch](../../src/audiolab/training/engine.py) 负责设备迁移、前向、数值检查、反传、梯度裁剪和 AdamW 更新。各损失分项独立累计分子和有效标签数。参考条件验证关闭梯度，验证损失与自由生成分数分开记录。

| 入口选项 | 恢复的内容 |
| --- | --- |
| `--encoder-from` | 从已有模型复制兼容的声学编码器，要求 Mel 和编码器配置一致 |
| `--init-from` | 从快照初始化完整模型，核对模型、音频配置和词表映射。单独训练编排器时使用此方式或续训 |
| `--resume` | 从同一实验最近的完整轮次恢复权重、优化器、随机状态和历史。允许增加总轮数 |

三种入口互斥。[checkpoints.source_digest](../../src/audiolab/runtime/checkpoints.py) 将训练相关源码的相对路径与内容纳入指纹。续训同时核对配方、数据、词表、设备、Python 和 PyTorch 版本。评测模块及其配置、类型和工具独立版本化。此前的训练快照仍需原始源码环境续训。独立快照可通过 `Predictor.from_file` 加载，推理无需恢复优化器或比对续训源码。

#### 单动作和双动作对照实验

实验名中的 `1a`、`2a` 对应建词表前每轨同刻的动作上限，`async` 表示先预测时间、再按所选时间预测动作。两版各自从头训练。词表变化会影响嵌入层与事件分类层的参数量。

| 训练批次 | 语料 | 词表 | 模型参数量 |
| --- | --- | --- | ---: |
| `ar-4k-2a-async-v1` | `4k_v1` | `4k_v1_full` | 1,694,411 |
| `ar-4k-1a-async-v1` | `4k_single_v1` | `4k_single_v1_full` | 1,597,522 |

单动作实验采用独立进程执行百轮评测，训练配方的 `benchmark_every = 0` 关闭训练循环内的同步评测。单独运行 `train` 只会执行每轮验证和权重保存。本机实验目录 `var/experiments/ar-4k-1a-async-v1/` 下的 `sweep.py` 读取已写入 `status.json` 的权重编号，每 100 轮评测一次，直到第 1,000 轮。每次对完整验证集 30 首和固定训练集 30 首做自由生成，对训练和验证全量做 Teacher Forcing，另对固定 3 首验证曲做双种子音频诊断。评测选曲、种子和解码设置沿用双动作基线。两版参考谱不同，解读差异时需要结合各自的投影规则。

单动作实验的 `var/runs/ar-4k-1a-async-v1/evaluation/every-100/` 下，`progress.json` 记录进度，`e000100/` 等子目录保存各轮结果，`audio/` 保存对应的音频诊断。全部完成后再从缓存生成十个轮次的汇总。

### 6.2 预测与评分

[Predictor](../../src/audiolab/runtime/predict.py) 从登记表或独立快照还原模型、配方和词表。推理复用音频提取和音频组批。`free` 由模型自行决定取音和动作，AdaLN 权重额外需要定数。`conditional` 为完整两阶段模型提供参考取音。规划器单独调用 `onsets` 返回时刻列表。

[benchmark](../../src/audiolab/runtime/benchmark/runner.py) 负责一次实验。它核对数据指纹、划分和父模型训练记录，按曲目准备参考谱及音频对照。每首曲目先收集各音频条件的 Teacher Forcing 数据，再按种子自由生成或条件生成。只有遇到缓存缺口才加载权重。指定 `--cached-only` 后禁止加载模型。

1. [types/evaluation](../../src/audiolab/types/evaluation/) 定义 `EvaluationProtocol`、`EvaluationSample`、`GenerationTrace`、`MetricResult` 及可序列化的报告。样本的参考谱、生成谱和对照谱共用一个时钟。
2. [generation](../../src/audiolab/runtime/benchmark/generation.py) 调用正式推理函数。AR 可选记录结束原因、EOS 前最后一个事件的时间、约束屏蔽最高分动作的步数和必须释放的长按数。历史缓存没有记录的字段留空。
3. [diagnostics](../../src/audiolab/evaluation/diagnostics/) 分开处理 Teacher Forcing、波形干预和时间错位。只有 AR 执行 Teacher Forcing。它在 eval 模式下复用训练目标，以真实前缀计算损失、Top-1、Top-5、EOS 和时间概率质量。25 和 50 ms 概率质量固定，便于与历史实验对照。
4. [Evaluator](../../src/audiolab/evaluation/evaluator.py) 按 [registry](../../src/audiolab/evaluation/registry.py) 调用指标函数。每个维度返回可汇总的标量及保留在该曲的详细数据。重名指标或非有限数值会使该曲评测失败。单独加载评分模块无需 PyTorch。
5. [aggregation](../../src/audiolab/evaluation/aggregation/) 处理逐曲、逐种子、按定数整数段的汇总、跨模型对比和各指标独立排序。[reporting](../../src/audiolab/evaluation/reporting/) 写入 JSON 与带 UTF-8 BOM 的 CSV。[sweep](../../src/audiolab/runtime/benchmark/sweep.py) 依次评测多个快照，逐个更新 `summary.json`、`summary.csv`。

#### 五个指标维度

| 维度 | 指标含义 |
| --- | --- |
| [音频依赖性](../../src/audiolab/evaluation/metrics/audio/) | 同一谱面、种子和解码参数下，比较原音频、静音、同划分其他录音、延迟 1 秒和中间 20% 静音。自由生成增益为原音频 F1 减对照 F1，NLL 增益为对照损失减原音频损失。正值表示原音频对相应指标有帮助。条件生成须看完整事件 F1，取音时间已经给定 |
| [节奏准确性](../../src/audiolab/evaluation/metrics/rhythm/) | 25、50、100 ms 取音匹配，偏差、漂移、起音间隔分布与分段密度。将生成时刻整体循环平移 64 次得到偶然命中基线，原分减基线得到 `onset_gain_f1_50` 等。它和输入波形延迟是两项独立实验 |
| [编排合理性](../../src/audiolab/evaluation/metrics/arrangement/) | 分动作、整组事件、同轨长按、释放匹配。统计轨道、键型、多押、相邻转移和四连模式的 Jensen–Shannon 散度，以及长按时长分布的 Wasserstein 距离 |
| [生成稳定性](../../src/audiolab/evaluation/metrics/stability/) | 同时动作组合包含重复键和释放。记录最长相同组合连串、AB 交替长度、重复片段占比、不同 n-gram 的重复比例和局部熵。默认每窗 64 个事件、步长 16，保留参考谱对应统计 |
| [谱面完整性](../../src/audiolab/evaluation/metrics/completeness/) | 分段覆盖、尾段召回、长空窗、提前 EOS、强制释放和超过 10、20、30 秒的长按。提前 EOS 要求实际观察到 EOS，且前缀结束早于最后参考起音超过主匹配容差。结尾 1 ms 内释放另计 |

[match_times](../../src/audiolab/utils/charts/alignment.py) 在容差内一对一匹配，先最大化命中数，再最小化总绝对时间误差。只需命中数时使用 [matching](../../src/audiolab/utils/evaluation/matching.py)。完整长按要求同轨起止两端均命中。拍点对齐要求样本同时提供 BPM 和节拍原点，当前语料里的导出时钟无法确定真实节拍原点。仅规划器快照评测起音节奏和起音覆盖。

#### 协议、缓存和报告

AdaLN 评测默认取各参考谱的定数，`evaluate --difficulty 14.7` 可将所选谱面统一设为 14.7。自由生成、Teacher Forcing 和音频干预共用目标，错配录音时依然使用原曲的定数。预测和 Teacher Forcing 的缓存键都包含目标。JSON 协议以 `target_difficulties` 记录逐曲目标，CSV 的 `difficulty` 和 `target_difficulty` 分别保存原谱和目标定数。分组统计始终使用原谱值。覆盖目标的报告写入 `evaluation/difficulty-overrides/`，与正式验证报告分开。v1 保留原评测协议和缓存键。

| 配置 | 种子 | 音频条件 |
| --- | --- | --- |
| [standard](../../configs/evaluation/standard.toml) | 使用快照解码种子，默认 42 | 原音频。音频干预增益留空 |
| [diagnostic](../../configs/evaluation/diagnostic.toml) | 42、123 | 原音频覆盖所选集合。按曲目 ID 摘要排序，固定前 3 首增加四种对照 |
| [full](../../configs/evaluation/full.toml) | 42、123、2026 | 所选曲目全部做四种对照 |

`--profile` 和自定义 `--config` 互斥。单次 `evaluate --seed N` 会将本次评测限定为单个指定种子。跨曲替换要求同划分内有不同录音且音频摘要不同，替代波形按原时长裁剪或补零。对照子集的 Teacher Forcing 应比较 `paired_matched` 和对应条件，`matched` 仍覆盖原定全集。各曲的配对差值始终只使用同一曲目。

[cache](../../src/audiolab/runtime/benchmark/cache.py) 的预测键包含快照 ID、权重摘要、语料指纹、划分、模式、解码参数及 `GENERATION_VERSION`。干预另计条件、版本和实际生效的波形参数。Teacher Forcing 有独立缓存，按快照、数据、划分和条件区分，与解码种子无关。读取时校验曲目与内容摘要。修改容差可以复用预测，计分规则变更时更新 `METRICS_VERSION`。

`seed_results` 包含逐种子明细，`tracks` 先在同一首曲目内平均，`macro` 再对有效曲目等权平均。`support` 为有效曲数，`micro` 汇总原始命中和事件计数。未定义值为 null。按定数向下取整分组，未知定数归入 `unknown`。`stability` 记录各随机种子宏均值的标准差、极值和有方向指标的最差样本。

有曲目失败时保留逐曲结果和错误，整集统计留空，失败报告另存。跨模型比较要求协议、种子、曲目和任务一致。只有完整验证集自由生成结果进入各指标排名，且各模型的有效样本必须一致。音频对照子集只用于诊断。模型登记默认展示采用快照原始解码配置的标准报告，其他协议保留独立报告。

### 6.3 运行目录

`--home` 默认为 `var/`。模型登记和生成队列使用同一个 [SQLite 数据库](../../src/audiolab/runtime/storage/db.py)。快照 ID 一经登记不可覆盖。

| 相对路径 | 写入内容 |
| --- | --- |
| `registry.sqlite3`、`models/{run}--e000001.pt` | [registry.py](../../src/audiolab/runtime/registry.py) 登记模型、版本状态和发布历史。快照绑定配置、词表和权重 |
| `locks/{run}.lock`、`runs/{run}/status.json` | 运行互斥、训练状态、轮次、损失、进度与异常 |
| `runs/{run}/corpus.json`、`resume.pt` | [lineage.py](../../src/audiolab/runtime/lineage.py) 记录录音与文件摘要，沿父模型链检查数据泄漏。同目录的 `resume.pt` 保存续训状态 |
| `runs/{run}/evaluation/` | JSON 与 CSV 报告、`predictions/` 逐曲预测和 `teacher/` 逐曲统计 |
| `catalog.json`、`jobs/{id}/` | 原曲元数据缓存、任务上传副本和生成的标准事件谱 |

## 7. 命令行与工作台接口

### 7.1 本地检查

使用 Python 3.13，在后端根目录执行。依赖与入口见 [pyproject.toml](../../pyproject.toml)。新环境可用 `uv sync --locked` 安装锁定版本。

已有语料可直接检查。第一个命令会核对所有音频摘要，第二个命令使用当前词表统计各集合的未知事件。

```bash
.venv/bin/python -m audiolab inspect --config configs/two-stage.toml --verify-audio
.venv/bin/python -m audiolab inspect --config configs/e2e-ar.toml \
    --vocabulary datasets/vocabularies/4k_v1_full
```

以下是首次构建流程。先将原曲文件放到 `datasets/rawchart/phigros/<曲目 ID>/`，并准备 `datasets/rawchart/outsources/` 目录。索引命令默认扫描两个来源，示例只对 Phigros 曲库投影。已有清单可跳过索引，主动更新时加 `--replace`。若投影、语料或词表已存在，重建时请选用新的版本目录，并相应更新下游输入。

```bash
.venv/bin/python -m script.index_collection

# 默认双动作配置
.venv/bin/python -m script.project_4k --mode batch \
    --config configs/preprocessing/4k.toml \
    datasets/rawchart/phigros datasets/processed/phigros_4k_v1
.venv/bin/python -m script.project_freex \
    datasets/rawchart/phigros datasets/processed/phigros_freex_v1

# 按 configs/corpus/4k.toml 指定的比例划分，保持录音隔离并按定数分层
.venv/bin/python -m script.build_corpus \
    datasets/processed/phigros_4k_v1 datasets/corpora/4k_v1

# 仅自回归路线需要词表
.venv/bin/python -m script.build_vocabulary \
    datasets/corpora/4k_v1 datasets/vocabularies/4k_v1_full
```

已有双动作基线时，先把同一批原谱用 `4k.toml` 重新投影到同级的新目录，逐文件比对谱面、清单和审计结果。下面的命令以 `diff` 无差异且退出码为 0 作为通过条件。

```bash
.venv/bin/python -m script.project_4k --mode batch \
    --config configs/preprocessing/4k.toml \
    datasets/rawchart/phigros datasets/processed/phigros_4k_v1_check &&
diff -qr datasets/processed/phigros_4k_v1 datasets/processed/phigros_4k_v1_check
```

验证通过后，从原谱重新生成单动作版本。`--splits` 复用双动作语料的曲目归属，`cmp` 核对两份划分文件。确认划分一致后，再用单动作训练集建词表并检查覆盖率。

```bash
.venv/bin/python -m script.project_4k --mode batch \
    --config configs/preprocessing/4k_single.toml \
    datasets/rawchart/phigros datasets/processed/phigros_4k_single_v1 &&
.venv/bin/python -m script.build_corpus \
    datasets/processed/phigros_4k_single_v1 datasets/corpora/4k_single_v1 \
    --splits datasets/corpora/4k_v1/splits.json &&
cmp datasets/corpora/4k_v1/splits.json datasets/corpora/4k_single_v1/splits.json &&
.venv/bin/python -m script.build_vocabulary \
    datasets/corpora/4k_single_v1 datasets/vocabularies/4k_single_v1_full &&
.venv/bin/python -m audiolab inspect --config configs/e2e-ar.toml \
    --corpus datasets/corpora/4k_single_v1 \
    --vocabulary datasets/vocabularies/4k_single_v1_full
```

四轨投影、语料和词表命令各自支持 `--config`。CLI 的 `train`、`inspect` 和 `evaluate` 统一使用 `--corpus` 指定语料。调整动作上限后，即使划分完全一致，投影指纹也会改变。原词表和原实验的 `--resume` 都无法通过校验。做对照实验时，使用新的实验名和单动作词表，沿用原训练配方从头训练。

检查 AdaLN 单动作语料时可以直接使用现有清单和词表。下面的命令只检查数据并输出定数统计。

```bash
.venv/bin/python -m audiolab inspect --config configs/training/e2e-ar/adaln.toml \
    --corpus datasets/corpora/4k_single_v1 \
    --vocabulary datasets/vocabularies/4k_single_v1_full
```

有 AdaLN 权重后，`infer` 必须指定目标，`evaluate` 默认逐曲取原谱值。以下示例中 `$MODEL_ID` 指向已登记的 AdaLN 单动作权重。v1 和两阶段权重均省略 `--difficulty`。

```bash
.venv/bin/python -m audiolab infer song.ogg --model "$MODEL_ID" --difficulty 14.7 \
    --output var/exports/song-14.7 --package
.venv/bin/python -m audiolab evaluate --model "$MODEL_ID" --corpus datasets/corpora/4k_single_v1 \
    --split val --mode free
```

单谱预览与离线增强可按需执行。扩充训练集时，`build_corpus --splits` 可从指定的语料目录、清单或 `splits.json` 固定已有曲目的归属。下面的增强示例使用当前 `4k_v1` 划分。

```bash
.venv/bin/python -m script.project_4k datasets/rawchart/phigros var/preview/996_IN.json --id 996_IN
.venv/bin/python -m script.augment datasets/corpora/4k_v1 datasets/processed/slow_v1 --speed 0.9
.venv/bin/python -m script.build_corpus \
    datasets/processed/phigros_4k_v1 datasets/processed/slow_v1 \
    datasets/corpora/4k_aug --splits datasets/corpora/4k_v1
```

现有曲库中的 `996_IN` 可作为回归样例。原谱有 24 条判定线、996 个音符。默认投影后有 1 条判定线、993 个音符，其中 37 个长按，输出时钟为 140 BPM。

[CLI](../../src/audiolab/cli/main.py) 的 `--home`、`--device` 和 `--log-level` 放在子命令前。`--log-level` 只控制 AudioLab 日志。训练进度和命令结果仍以 JSON 写入 `stdout`。例如 `.venv/bin/python -m audiolab --log-level debug inspect` 会在 `stderr` 输出调试信息，包括 CLI 捕获异常时的堆栈。以下示例使用现有标准语料，训练会创建新实验。评测和推理依赖首条命令产生的快照，`song.ogg` 替换为待生成录音的路径。

```bash
.venv/bin/python -m audiolab --home var --device cpu train \
    --config configs/two-stage.toml --run joint-01 --epochs 5

.venv/bin/python -m audiolab evaluate --model joint-01--e000005 --split val --mode free

.venv/bin/python -m audiolab infer song.ogg --snapshot var/models/joint-01--e000005.pt \
    --output var/exports/song --package
```

评测示例使用已登记的两个快照。确认已有缓存时可加 `--cached-only`，缺少预测或 Teacher Forcing 统计时会报告失败。

```bash
.venv/bin/python -m audiolab evaluate --model ar-01--e000100 --profile diagnostic
.venv/bin/python -m audiolab sweep --models ar-01--e000100 ar-01--e000200 --profile standard --split val --output var/reports/ar-01
```

`infer` 写入新的输出目录。完整模型输出 `metadata.json`、`result.json`、`chart.json` 和可选的 `chart.phira.zip`。仅规划器输出元数据和 `onsets.json`。`compare` 接收两份 `audiolab.4k/1` 标准事件谱，不能直接读取 PGR 文件。

### 7.2 本机 HTTP 服务

[CLI](../../src/audiolab/cli/main.py) 的服务端口默认为 `18765`。工作台只向 `127.0.0.1:18765` 转发请求。需要联调时，在后端根目录单独启动服务。

```bash
.venv/bin/python -m audiolab --home var --device cpu serve
```

启动后可在 `http://127.0.0.1:18765/docs` 查看交互式接口文档。浏览器只需访问工作台的 `18764` 端口。后端关闭时工作台显示服务离线。

[create_app](../../src/audiolab/api/app.py) 限制本机访问，没有用户账户系统。以下路由省略公共前缀 `/api/v1`。

| 接口 | 职责 |
| --- | --- |
| `GET /health` | 服务状态与磁盘可用空间。写入大型产物时默认预留 8 GiB |
| `GET /songs`、`GET /songs/{id}` | [catalog.py](../../src/audiolab/api/catalog.py) 读取 `rawchart/phigros`。子资源包括 `audio`、`result`、`cover`、`illustration`。预览保留原始横坐标和全部按键 |
| `GET /models`、`GET /models/{id}` | 模型配置、来源和评测。`/models/history`、`/models/releases` 展示批次和发布记录 |
| `POST /models/{id}/{action}` | `publish` 发布完整生成模型，`default` 设置唯一默认值，`archive` 归档 |
| `GET /training`、`POST /training` | 查询实验或提交预设配方。请求体示例为 `{"run":"joint-01","recipe":"two-stage/base"}` |
| `POST /models/{id}/evaluate`、`GET /training/tasks/{id}` | 提交验证集或测试集评测，查询实验任务。评测请求示例为 `{"split":"val","mode":"free","profile":"standard"}` |
| `POST /jobs`、`GET /jobs`、`GET /jobs/{id}` | 以 multipart 表单提交 `file`、`model_id`、`bpm` 和适用的 `difficulty`，查询生成记录及状态 |
| `GET /jobs/{id}/{asset}`、`DELETE /jobs/{id}` | 读取 `audio`、`result`、`chart` 或 `package`。只能删除已结束的任务 |

`GET /models`、`GET /models/{id}` 和 `GET /training` 都返回 `architecture_key` 和 `version`。架构键取技术路线、训练阶段、模型配置和音频配置的稳定摘要，跨数据集和词表保持一致。权重的 `architecture_id` 取模型配置、音频配置和词表指纹的摘要，`version` 为该摘要的前 10 位。工作台按路线、阶段、架构名和 `version` 分列版本，再按 `run` 展示训练批次。同一批次断点续训时沿用原有的 `run`。

`GET /training` 按训练计划中的数据集指纹匹配 `datasets/corpora/*/manifest.json`，在 `projection` 中返回该语料使用的投影配置。缺少配置或无法唯一匹配语料时返回 `null`。修改当前投影脚本的默认值不会改变已有批次的说明。

`GET /training` 的每条记录还提供 `dataset_name`。服务用 `plan.dataset` 完整指纹匹配 `datasets/corpora/*/manifest.json` 中的 `fingerprint`，唯一匹配时返回语料目录名。缺失或损坏的清单会跳过。没有匹配或有多份匹配时返回 `null`，仍可用 `plan.dataset` 区分语料。服务缓存清单指纹，轮询时复用未变化的清单信息。

[api/training.py](../../src/audiolab/api/training.py) 用独立线程串行运行训练和评测。受理时返回 HTTP 202，正忙时返回 409，进程内保留最近 128 条任务状态。训练记录和评测报告持久化在实验目录。HTTP 训练配方 `e2e-ar/adaln` 使用服务默认语料。指定单动作语料和词表时使用 CLI。HTTP 评测按模型的数据集指纹查找唯一匹配的本地语料，找不到时沿用默认语料。评测请求可选 `difficulty` 字段覆盖 AdaLN 目标。

工作台根据 `config.model.difficulty_fusion` 是否为 `adaln` 启用“目标定数”。曲库的 `has_difficulty` 用于区分缺失和真实的 0。`POST /jobs` 对 AdaLN 要求有效定数，对其他权重拒绝显式定数，校验失败返回 HTTP 422。`density` 保留固定值 1。首次打开旧数据库时在事务中增加可空的 `jobs.difficulty`，历史任务为 `null`。目标值随任务保存，命令行导出的 `metadata.json` 和 Phira 曲包的 `info.yml` 也记录该值。

[runtime/jobs.py](../../src/audiolab/runtime/jobs.py) 在提交时确定模型版本，用 SQLite 记录 `queued → running → completed / failed`。每个运行目录只有一个推理工作线程，重启时将未完成的 `running` 任务重新入队。[exports/phira.py](../../src/audiolab/runtime/exports/phira.py) 将录音、PGR、占位曲绘和 `info.yml` 打包，回读检查 CRC、元数据、时刻和同步动作。

## 8. 回归检查

工具包和单谱投影可以独立验证。[包边界测试](../../tests/test_boundaries.py) 检查子包的公共导出、跨包导入路径，以及在独立进程中加载离线工具和推理入口时的依赖。以下命令也覆盖文件写入、日志、时钟与落点、冲突取舍和 PGR 回读。

```bash
.venv/bin/python -m pytest -q tests/test_utils.py tests/test_log.py tests/test_boundaries.py \
    tests/test_source.py tests/test_chart.py tests/test_projection_cli.py \
    tests/test_scripts.py tests/test_preparation.py tests/test_formats.py tests/test_loading.py
.venv/bin/ruff check src script tests
.venv/bin/ruff format --check src script tests
```

完整测试用 `.venv/bin/python -m pytest -q` 运行。[tiny_library](../../tests/conftest.py) 在临时目录合成原谱，依次验证批量投影、划分与词表构建，供训练、评测和 API 测试读取。

[test_adaln.py](../../tests/test_adaln.py) 校验 v1 配方、定数归一化、调制梯度和不同请求的增量解码。[test_benchmark_diagnostics.py](../../tests/test_benchmark_diagnostics.py) 验证各项对照使用相同目标，切换定数后缓存和报告彼此独立。[test_api.py](../../tests/test_api.py) 覆盖数据库升级、CLI、队列和导出。
