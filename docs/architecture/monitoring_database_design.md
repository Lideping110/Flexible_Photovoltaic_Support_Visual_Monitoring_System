# 视频监测平台数据库设计 · V1.0

对应[系统建设方案](monitoring_platform_plan.md)与[开发路线 §5](monitoring_development_roadmap.md)。实施交付物：[PostgreSQL 建表 SQL](monitoring_schema_postgresql.sql)、[事务内冒烟测试](monitoring_schema_smoke_test.sql)。这是正式库设计，**不替换当前 SQLite，也不修改算法、现有任务或报警行为**。

## 0. 当前数据库与上线选型

- **当前代码：SQLite/WAL。** `route_service.py` 和 `utils/result_store.py` 都通过 Python `sqlite3` 访问 `local_state/monitoring/monitoring.sqlite3`；旧算法及 Dashboard 的部分路径仍读写 JSONL/文件。本地受管库只读核查时有 2 次任务和 5,284 条结果，另一个 `ui-test` 库是测试数据。没有 PostgreSQL/MySQL 业务连接，网页下拉框只是演示。
- **可以用在什么阶段：** 单机 MP4 回放、少量路数联调、开发和短期试运行。WAL 可并发读写，但同一数据库同一时刻只有一个写事务；200 行/秒本身不是 SQLite 的硬上限，提交频率、并发写入、长查询、WAL 检查点及磁盘才决定表现。
- **不能直接上线的原因：** 受管 SQLite 已增加待判任务和阈值状态，可按运行编号补判新链路已提交的结果；但没有覆盖数据库首次提交前的丢失、所有结果类型的补写、正式规则版本化和高频历史读模型。当前小样本未验证 24×7、多用户查询、实时告警、长期留存、断库补传和联合恢复；换数据库也不会自动解决这些代码缺口。
- **决定：** 首站正式库选 PostgreSQL，不同时运行 PostgreSQL 和 MySQL/InnoDB；后者只在现场已有强制运维标准时单独评估。SQLite 可保留用于开发和本地缓冲，但不作为第二个正式业务事实来源。生产接入前用真实摄像头和典型页面/发送负载至少做 24 小时容量校准，再按建设方案连续 72 小时试运行，记录峰值与积压、写入/查询/判警延迟、WAL 和磁盘增量，演练故障回补与带图片恢复；阈值由现场确定。

## 1. 数据链路与表结构

```mermaid
erDiagram
    SITE ||--o{ AREA : contains
    SITE ||--o{ VIDEO_SOURCE : owns
    AREA ||--o{ VIDEO_ROUTE : contains
    VIDEO_SOURCE ||--o{ VIDEO_ROUTE : supplies
    VIDEO_ROUTE ||--o{ CONFIG_VERSION : versions
    CONFIG_VERSION ||--o{ ROUTE_TARGET_MAP : binds
    CONFIG_VERSION ||--o{ RULE_VERSION : freezes
    VIDEO_ROUTE ||--o{ BASELINE : calibrates
    BASELINE ||--o{ BASELINE_TARGET : contains
    ANALYSIS_RUN ||--o{ RUN_ROUTE : dispatches
    CONFIG_VERSION ||--o{ RUN_ROUTE : pins
    RUN_ROUTE ||--o{ RUN_SOURCE : reconnects
    BASELINE o|--o{ RUN_SOURCE : used_by
    RUN_SOURCE ||--o{ ANALYSIS_RESULT : produces
    ANALYSIS_RESULT ||--o| EVALUATION_JOB : queues
    ANALYSIS_RESULT ||--o{ ALARM_EVENT : triggers
    RULE_VERSION ||--o{ ALARM_EVENT : explains
    ALARM_EVENT ||--o{ ALARM_EVIDENCE : shows
    ALARM_EVIDENCE ||--o{ DELIVERY : approved_for
    CONTACT_BINDING ||--o{ DELIVERY : receives
    DELIVERY ||--o{ DELIVERY_ATTEMPT : records
```

| 表 | 主键 / 唯一性 | 职责与主要字段 |
|---|---|---|
| `site` / `area` | UUID；站点编码全局唯一，区域编码站内唯一 | 站点、区划、显示时区；同站引用用复合外键兜底，不替代权限 |
| `video_source` / `source_alias` | 来源 UUID；站内 `kind + identity_key`；别名按源去重 | 摄像头稳定身份、主/子分析入口及凭据引用；文件关联资产。MD5 只查候选，复核原键及设备/文件指纹 |
| `video_route` | UUID；同源 `view_key + branch` 唯一 | 同相机不同视角或立柱/靶标分属不同路线。换设备、视角或路线身份不得改写已有路线归属 |
| `calibration_version` / `config_version` | `(route_id, version)`；每路线只有一个当前发布版 | 标定分辨率、K/dist/R/t、去畸变；发布版记录配置作者、时间与完整执行快照：源配置脱敏引用、模型及版本、算法、采样、窗口等 |
| `physical_span` / `construction_record` / `engineering_version` | 跨 UUID；记录和参数以 `(span_id, version)` 定位 | 跨长、施工温度、预张力、原始依据；工程参数含材料、索力模型、单位及审批，关联对应施工记录 |
| `route_subject` / `route_target_map` | 路线内稳定 `subject_key`；配置内 `(route_id, config_no, subject_key)`；每跨每侧最多一个低/高位 | 立柱、靶标、跨和来源级观测主体；映射实际 PID、跨与工程版本，不用 ByteTrack 的临时 ID 做外键 |
| `baseline` / `baseline_target` / `baseline_asset` / `baseline_match_log` | 基准 UUID；同路线最多一个 active；子表按目标或资产键唯一 | 基准角、像素零点、比例、温度零点、模板 SHA-256、原帧与编号图、匹配原因。更新标定后不覆盖旧基准 |
| `analysis_run` / `run_route` / `run_source` | 启动请求站内幂等；路线同一时间只允许一个运行任务；每路线任务最多一个未关闭会话 | 一次点击可运行多路线；任务固定配置版本；每次重连开新会话，记录指定基准和独立时间轴，频谱不可跨会话拼窗 |
| `analysis_result` / `runtime_event` | 结果 `(bucket_day,id)` 与自然去重键；运行事件站内去重 | 前者保存各类算法和环境采样；后者记录断线、匹配失败、处理异常等运行事件，区别于业务报警 |
| `rule_version` / `evaluation_job` / `alarm_state` | 配置内规则键唯一；结果最多一个判警作业；会话和规则保存一份状态 | 规则固定指标、比较方式、单位、阈值、连续次数及冷却；作业持久化，状态不依赖进程内存 |
| `alarm_event` / `alarm_evidence` / `asset` | 同规则和触发结果不重复；同会话和规则最多一个开启事件；同报警每类图片一条 | 事件指回触发结果，快照保存实测、阈值和描述；证据分原图和标注图，缺图有明确状态。`asset` 同时管理源文件和基准材料 |
| `contact_binding` / `delivery` / `delivery_attempt` / `audit_log` | 站内渠道绑定去重；同收件绑定与请求键唯一；逐次重试编号 | 验证/撤销收件人，人工审批后冻结消息及图片，区分发送、渠道受理、确认与未知；审计发布、确认、发送、失败、回收等 |

**发布和基准约束。** 后端在事务内锁路线，校验标定分辨率、参数单位及目标映射，替换当前发布版；`superseded` 保留历史。运行只读已发布快照，规则变更随新配置在下次启动生效，不能追溯改变在跑任务的旧判定。新会话可匹配较早配置的基准，但须核对身份、内外参、尺寸、坐标、零点及模板校验值；查库失败不能当作第一次建库。SQL 限定结构、引用及唯一性；已发布内容不可改、资源类型/状态、兼容性、主体类别、阈值单位与权限由服务层强制，落地时按应用角色限制写权限。不要在配置快照或日志中写 RTSP 明文密码、凭据 URL 或永不过期的手机链接。

## 2. 结果字段和时间轴

`analysis_result` 用一张结果表加 `kind` 区分算法输出，而不是直接搬运 SQLite 的无结构大字段：定位、时间、质量、主键单独成列，`metrics` 只存具有稳定单位的指标，`details` 存算法附加信息。接口按 `kind + version_no` 校验白名单、类型和数值有限性，不以字符串存数字，不存 NaN/Infinity；`null` 表示不可测而非零。常用指标确认查询负载后再提为列或做分时聚合，不提前给整个 JSON 建通用索引。

| `kind` | 序号、主体、轴/变体 | 指标及质量口径 |
|---|---|---|
| `pole_measurement` | `frame_id`、立柱、`none` | `lr_deg/fb_deg/total_deg`、`delta_lr_deg/delta_fb_deg/delta_total_deg`、`delta_dx_m/delta_dy_m/delta_dh_m`，框、拟合与跟踪状态存 details；按原判据区分无效和缺测 |
| `marker_sample` | `frame_id`、靶标、`none` | `cum_dx_mm/cum_dy_mm`、像素坐标与比例；`hold`、退化定位及不连续不能直接当有效输入 |
| `marker_window` | `window`、靶标、`none` | `amplitude_mm/deflection_mm`、有效样本数、窗口界限；尾窗或缺样如实标 `partial/invalid` |
| `spectrum_result` | 频谱窗口号、靶标、`dx/dy` | 归一化主频 `frequency_hz`、SNR（保留原单位）、门控原因、频谱元数据；不要从到达间隔推主频 |
| `span_result` | 窗口号、跨、`joint` | 双靶标联合分析、质量、与跨高低侧的映射；不把 `joint` 当第三个单靶标轴 |
| `environment_sample` | 传感器采样号、来源/已配置主体，变体区分设备和通道 | `temperature_c/wind_speed_m_s` 等，标注现场测量或模拟；模拟不进入正式规则 |
| `engineering_estimate` | 窗口号、靶标或跨；`variant` 区分频率法/垂度法及正式/模拟 | 索力估算统一 `tension_kn`，保留输入版本、质量与估算理由，**首版仅展示，不作报警条件** |

- `captured_at` 是有凭据的采集绝对时间；`pts_us` 及窗口起止是会话相对时标。`event_at` 是不可变的查询时间：可信采集时间优先；文件用固定回放基准 + PTS；无法恢复的历史用固定导入基准并标记 `legacy_unknown`，不得把它显示成真实拍摄时间。`ingested_at` 只表示写库。显示按站点时区转换，按 UTC 日期分区；跨午夜窗口按结果时间（窗口末端）落到一个分区。
- `id` 与 `(bucket_day, session_id, kind, seq, subject_key, axis, variant)` 在第一次采集或导入时生成并持久化，补写沿用这些值及 `event_at`。同键同内容是重试，同键异内容是冲突，隔离并审计，不覆盖。任务重跑使用新的运行/会话，禁止合并到旧窗口。
- 普通快照、帧通知、结束信号不当测量行；全量保存的是**算法已产出的结果**。上游抽帧、实时背压、目标丢失等通过间隙和运行事件反映。不要把没有产出的结果补零。

## 3. 判警、图片和对客外发

1. **同一事务写结果和判警作业。** Recorder 按帧/窗口归并，候选图按会话、真实 `frame_id`/时间和结果窗口引用。原帧先写私有暂存再原子完成，写库失败可由持久化补写队列恢复；清理器只回收确认无引用的过期暂存。结果插入后依已发布规则生成待判作业（立柱测量和靶标窗口），证据缺失也保留结果和报警，禁止后补无关图片。
2. **有序、可重试。** 每会话由单一写入者按观测顺序提交可判结果（需要重排的先在上游封窗/设水位，不能按网络到达顺序判同一目标）。规则 Worker 以 `run_source` 行作为会话锁领取工作，可跨会话并行；同会话按 `enqueue_no` 串行，前序退避或死信阻塞本会话后序并告警。更新 `alarm_state`、写 `alarm_event`、写 `pending` 证据记录和标记作业完成在同一事务。无效样本不触发也不认定恢复，打断连续计数；连续越界打开一次、持续超限不反复建事件、连续回到清除线后恢复。冷却期用有序观测时间，不用重试时间；会话停止可标 `session_ended`，不假报恢复。
3. **报警类别 + 文本 + 图片。** 首批为左右倾角、前后倾角、总倾角、振幅和挠度超限。原图或标注图只用同一立柱帧或该靶标窗口内可溯源的候选帧；记录帧号、相对时间和选帧方式（例如“窗口代表帧”，未证实的不能称峰值帧）。生成 JPEG/PNG 到私有目录/对象存储，校验大小及 SHA-256 后提交 `ready`。缺图留 `missing` 与原因、可在大屏排查。不生成或发送报警视频片段。基准模板/原始基准帧可存数据库 `bytea`，无需把正常采集帧都存库。
4. **人工确认才发送。** `POST /api/alarms/{id}/send` 在事务内校验站点权限、实时任务、证据及已验证且未撤销的收件绑定，再创建 `delivery`。冻结审批人、描述、数值、图片摘要与绑定标识；同键同请求返回原发送记录，同键异内容拒绝。独立通知 Worker 租约领取并复核绑定与图片状态，写入尝试记录后调用渠道；超时可能已送达时标 `unknown`，先查渠道而不是盲目重发。`accepted` 只代表渠道受理，确有回执才标 `confirmed`。微信/短信/邮件按已验收能力发送图片或受控详情链接；离线视频和历史导入不触发真实外发。

## 4. 现有 SQLite 与文件迁移

当前 `route_service.py` 的 `routes/sources/runs/results/assets` 是过渡表，`utils/result_store.py` 按结果种类写 JSON，使用 `managed_alarm_jobs` 和 `managed_alarm_active` 持久化首次判警任务与阈值越界状态。应用未切换前，SQLite 仍是原任务的有效存储。正式迁移按下表对照，不在原库直接改列。

| 当前数据 | PostgreSQL 落点 / 特殊处理 |
|---|---|
| `routes(id,version,config,created)`、`sources(md5,original,identity)` | 拆来源、路线、标定与配置版本；解析密钥引用，保存旧键到安全映射，不把带密码的 RTSP 原串写成别名。站区、物理跨和发布资格待复核 |
| `runs(id,route,version,task,status,...,baseline,request)` | 建 `analysis_run/run_route/run_source`；原 `pid` 仅历史诊断值。不能从旧数据重建重连点时，显式记未知，禁止回算跨间隙窗口 |
| `results` 的 `measurement/displacement/window/spectrum/event` | 依类型写立柱/靶标/窗口/频谱/运行事件；`axis=joint` 拆跨级结果，索力字段拆估算。旧 `ts` 有 frame clock/相对到达时长等口径，不能直接当 Unix 时间。缺 `cam_id` 时只在可由唯一旧 run/route 确定时绑定 |
| `results` 的 `alarm` 与 `evidence/*.jpg` | 用 `measurement_id` 回溯触发结果；`hits` 按指标拆报警并可共用同一资产。无法证实的规则、图片或触发记录进入隔离清单；不伪造历史规则或回执，不重判或对客重发。旧视频只保留原历史归档，不导入新证据链 |
| `assets(baseline,name,content,checksum)` | 校验字节；能复核来源和标定才绑定 `baseline/baseline_asset`，旧基准图若是编号图不能冒充原图，未验证模板不激活 |
| `output/**.jsonl`、`events.jsonl` | SQLite 缺失时用原始明细补数据；先按旧键、哈希及自然身份对账，不与 SQLite 无条件叠加导入 |

迁移顺序：**备份 SQLite/WAL 及图片 → 导出清单与资产 SHA-256 → 导入站/源/配置/目标与基准 → 导入运行/结果及历史报警 → 对账 → 双写小流量试运行 → 切换**。导入用稳定来源键及可重跑映射。对账至少核对按路线、运行、类型/质量的计数、时间范围、报警回溯率和图片摘要；不确定记录单独保留。双写只允许一个正式判警来源，真实通知关闭；失败可回原 SQLite，不清空新库。

## 5. 实施和验收

- **部署**：应用迁移账号和业务读写账号分开，查询、图片、人工发送都从登录授权派生 `site_id`，不信任浏览器提交的站点。当前 DDL 含关键复合外键，但不含登录系统或行级权限策略；多租户前增加 RLS 或等效强隔离和越权测试。运行、证据和日志的脱敏和最小权限一并验收。
- **存储**：按 UTC 月预建当月、下一月及待导入历史分区；没有目标分区时拒绝写入并进入有界补写，不丢记录。时间范围查询同时限制 `bucket_day` 和 `event_at`；结果唯一键带分区列，补写不可改变首次分桶。假设 2 路靶标 × 每路 4 点 × 25 FPS，即 200 行/秒，30 天约 5.18 亿行；若每行含索引 200 B，约 104 GB（十进制，未计 WAL、证据和备份），该 SQL 的实际行宽须用目标库测，不作为采购容量。趋势可逐步增加分钟/小时聚合，不用浏览器扫逐帧明细。
- **保留**：原始高频结果和窗口摘要按站点定保留期。报警触发结果受外键保护，不能直接删月分区；保留期不同须先交付能独立保存溯源的归档流程，联合归档结果、报警、图片和发送凭证，确认无引用后才清理。候选图至少覆盖最坏判警积压，待生成/待发送图不能被定时任务提前删。数据库备份与私有资产存储一起做恢复演练。
- **落地顺序**：配置/基准版本化 → 文件源写库与断库重放 → 库内判警和图片 → 人工发送及回执 → 双写核数和切换。MQTT 待多站时接入，消息传业务 ID、版本与状态，本站数据库继续作为事实来源，不经 MQTT 传图片或视频。
- **通过标准**：同一结果重复入库不重复判警；不同会话不能串目标或秒窗；改阈值不影响已运行版本；缺图在前端可见、不能外发；两个用户重复点击只产生一次相同请求；断库、死信、渠道超时、跨站引用、证据损坏和联合恢复均有用例。SQL 冒烟测试只验证关键结构和约束，不能替代目标数据库压测与联调。

### SQLite 过渡链路：补判一个已存在的受管任务

在项目根目录运行 `uv run python -m utils.result_store --run <运行编号>`。非默认状态目录加 `--state <目录>`。此命令只处理该运行尚未完成的 `managed_alarm_jobs`，不重跑视频、不向客户发送。重复执行不会重复报警。同一任务的已提交立柱帧/靶标窗口与待判任务同事务入库；判定状态、报警记录和完成标记同事务更新。候选图在提交后才清理，缺图时保留报警和原因。运行时发生硬中断后需由运维执行补判；此前没有待判记录的历史数据不自动回填，未提交 SQLite 的内存结果也不在恢复范围。

当前 SQLite 每次判警在写事务内处理本地图片，以便序列化两个执行者；正式 PostgreSQL 应使用独立作业与证据生成状态，避免图片 I/O 长时间占用写事务。本地过渡链不是面向长期存储和高并发的正式部署。
