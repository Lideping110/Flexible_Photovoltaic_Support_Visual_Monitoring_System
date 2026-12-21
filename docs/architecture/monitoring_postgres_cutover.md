# PostgreSQL 切换与 MQTT 接口

## 当前实现与边界

- 已激活本机 DPAPI 配置或单独设置 `PV_POSTGRES_DSN` 时，后台使用 PostgreSQL `pv_managed` schema 保存路线版本、运行、结果、基准、待判任务、报警状态和最新读数。配置无效或数据库不可用不会切回旧 SQLite 业务库。**这是当前运行表**，不是设计稿 `monitoring_schema_postgresql.sql` 中的 31 张长期生产表。
- 新受管运行的任务状态、最新立柱/靶标读数和告警由 API 查询数据库；证据图片仍在 `local_state/monitoring/<run>/output`，由 API 读取。新版快照入库前的旧运行如果没有快照，仍读取已有 `latest.json`；受管相机最近一次运行的立柱时间线、位移曲线、频谱和回放分析使用数据库 results，不回退到 JSONL。视频、初始化文件和证据图仍需保留。回放请求携带 run_id，运行切换时返回 409，由看板下一轮刷新重新绑定。非受管模式没有切换。
- 启停默认使用本机子进程，受管 PostgreSQL 运行先写独立暂存队列。可选 MQTT 模式已在隔离环境完成单机联调，不代表生产 Broker 或跨机器节点已上线。

## Windows 单机正式部署（本项目选用）

1. 用已核验的 EnterpriseDB PostgreSQL 18 x64 安装程序，选择 Server 和 Command Line Tools，保留默认服务名 `postgresql-x64-18` 和端口 5432。自行保管管理员密码。无需 Docker，不添加入站防火墙规则。仅针对全新专用实例，在数据目录 `postgresql.conf` 末尾设置 `listen_addresses = '127.0.0.1'` 和 `password_encryption = 'scram-sha-256'`（各占一行）。检查 `pg_hba.conf` 本机连接要求 `scram-sha-256`，不使用 trust。在服务管理器中将 PostgreSQL 设置为自动，重启该服务。
   对于刚安装、尚未修改默认监听设置的专用实例，也可跳过手工编辑，在下面的迁移命令末尾追加 `--configure-local`。该选项只对默认 `*` 监听配置生效，通过 `ALTER SYSTEM` 写入 `postgresql.auto.conf`，然后等待你在 `services.msc` 中重启 `postgresql-x64-18`。重启后回到终端按回车复核。此设置优先于 `postgresql.conf`；不适用于共享实例。

2. 停止所有看板和分析进程（含其他端口），确保无其他写入者，清除旧的 `PV_POSTGRES_DSN`。备份可能包含摄像头配置，只允许部署账户及授权管理员访问，另存一份到安全的独立介质。在项目根目录用日常运行看板的 Windows 用户执行：

   ```powershell
   uv run --locked --extra postgres python -X utf8 -m utils.windows_postgres
   ```

   交互输入安装时的管理密码，不会写入应用配置。工具检查服务、监听和默认看板端口，创建非超级用户和专库，锁定 SQLite 后在 `local_state/backups/` 再备份一次（SQLite 在线备份合并 WAL，其余文件逐个校验 SHA-256）。迁移后复核行数和基准哈希，成功才将 `postgres.pending` 改名为 `postgres.active`。连接信息由当前用户 DPAPI 加密。不要移动、删除这两个标记目录，也不要把切换前快照还原到正在使用的目录。若中断，保持停写，核查标记、目标库和备份，禁止盲目重试或清空数据库。
3. 使用同一用户启动：`start-dashboard-postgres.cmd`。不要省略 `--extra postgres`。核对最近运行、告警、图片及基准；重启 Windows 后再核对服务和看板读库。只有数据库服务自动启动，看板仍单独启动。切换前快照不含以后写入的业务数据，后续需另做 PostgreSQL 备份并同时保留证据目录。


## 接入现有 PostgreSQL 并迁移

可先运行 `uv run python -m utils.migrate_managed_postgres --sqlite local_state/monitoring/monitoring.sqlite3 --check-only`。只读检查 SQLite 结构、活动任务、外键、路线与结果归属、基准文件校验和，不连接目标库。未列出的可选表表示旧库尚未创建；如有待判任务，请在切换前核实。正式迁移会在锁定源库后重新检查。此检查不覆盖磁盘上的证据图片和外部配置。

1. 准备持久 PostgreSQL 实例和本系统专用数据库，首次迁移/初始化所用角色需要目标数据库建 schema 权限。远程使用 TLS 和证书校验。用受限的 `PGPASSFILE` 或部署端秘密配置提供密码，不将含密码的连接串写入仓库、脚本或聊天。
2. 停止旧看板及受管分析进程，确认旧库任务均已结束。备份整个 `local_state/monitoring/`，包括 SQLite 和同目录证据图、运行配置及基准结果文件。不要只复制有活跃写入的 SQLite 主文件。
3. 在同一 PowerShell 会话中执行，先设置目标库，**不要先启动新看板**，以免初始化路线后目标表不为空：

   ```powershell
   uv sync --extra postgres
   $env:PV_POSTGRES_DSN = 'host=<数据库主机> port=5432 dbname=<专用库> user=<专用角色> sslmode=verify-full'
   uv run --extra postgres python -m utils.migrate_managed_postgres --sqlite local_state/monitoring/monitoring.sqlite3
   uv run --extra postgres python dashboard.py --config config.yaml --port 8023
   ```

   全新安装、没有旧数据可跳过迁移命令；离线验证可用本机回环的单独测试库。将连接配置放入实际服务的启动环境，不能仅在无关终端设置。迁移拒绝活动任务和非空目标，不修改 SQLite，不重放历史告警，也不发送通知。保留结果 ID，旧证据链接仍指向原运行目录。
4. 登录后核对「最近运行」显示 `PostgreSQL`，比对路线版本、历史记录、运行状态、告警图片；用受控文件启动新任务检查结果。已经向 PostgreSQL 写入新业务数据后，**不可直接恢复用旧 SQLite 继续写**；没有反向同步，须先停写并对账。旧库保留作切换前快照。

可选真实实例回归：配置 `PV_TEST_POSTGRES_DSN` 为独立测试集群的连接设置（具备 `CREATEDB` 权限），运行 `uv run --extra postgres python -m unittest discover`；测试创建、删除各自的临时库。

## 当前单机运行与故障处理

- 部署账户执行 `install-postgres-backup.ps1` 注册 `PV-Monitor-Postgres-Daily`。每日 02:00 和登录时触发，错过补跑、失败重试；交互任务需要该用户登录，不能保证注销期间执行。仅清理带 `pv-daily-v1` 标记、超过 30 天且不在最近 7 份内的日归档，包含未知文件的目录不清理。此策略不删除业务记录。看板显示最近日备份，不代表异机副本已完成。
- 运行目录 `upload.sqlite3` 为独立 WAL 暂存队列，不能删、不能用旧业务库替换。普通位移累计 64 条或约 0.5 秒刷盘，事件和判警数据立即刷盘；内存中尚未刷盘部分不保证断电恢复。上传失败退避至 30 秒，看板每 10 秒扫描遗留队列。`upload_cursor` 与结果同事务提交，判警恢复后清理本地批次。断库时先保留整个运行目录，恢复服务后核查积压归零、运行状态与结果数；长时间离线需监控剩余磁盘。
- 可选 `local_state/monitoring/mqtt.yaml` 只在配置好专用 Broker、证书与主题权限后启用。字段：`enabled: true`、`site`、`node`、`host`、`port`（默认 8883）、`ca`、`cert`、`key`（本地文件路径）、`results: true`（可选）。使用双向 TLS、QoS 1、不保留消息。命令须匹配库中已提交的运行意图，90 秒过期；到期再过 120 秒还没登记 PID 则判启动失败。最终回执在 Broker PUBACK 后登记 `node_receipts`，中断可重发，订阅者按命令号及阶段去重。PUBACK 不证明业务客户端已读。
- 当前 `results` 只发送运行号、流号、批次上限和数量等索引，消费者必须能读取同机队列。原始结果不经过 Broker，仍有本机补传兜底。下节是跨机器目标协议，不能直接用于现有节点。

## 告警确认与人工通知

告警中心展示最近 500 条受管告警和兼容记录，后者只读。受管告警按运行号和结果号绑定，登录后确认，再填写 1–500 字处置说明关闭；重复提交同一动作不重复写入。单管理员模式，审计见 `alarm_actions`。

默认不外发。可选[钉钉群告警通知](dingtalk_setup.md)。只允许服务器本机对已确认、未关闭且有可读证据图的最新版本实时告警人工二次确认发送。只发告警编号和提醒，不发送图片，不回退其他网关。接口受理不等于手机送达，未知结果不自动重试。

## Windows 常驻算法及独立媒体网关

正式库切换完成后，可用 [NSSM 部署手册](monitoring_nssm_setup.md) 启用同机 `mode: split`。看板仅发布，常驻算法节点执行单路启停，媒体网关脱离看板。服务手动启动，不改变原生 PostgreSQL 的启动类型。没有配置 Broker 时仍可使用原来的看板启动方式，但不是常驻模式。

## 跨机器 MQTT 链路（规划）

```text
Vue → 业务 API → PostgreSQL（设备、参数、发布版本、运行记录、待发命令）
                           → MQTT Broker → 算法节点（拉取已发布配置）
摄像头 → MediaMTX 主码流 → 算法节点
算法节点 → MQTT Broker → 结果订阅/入库 → PostgreSQL → 查询 API → Vue
摄像头 → MediaMTX 预览支路（WebRTC/HLS）→ 浏览器
```

- **控制：** 前端提交确定的摄像头组与发布版本；API 将运行意图和待发命令同事务保存，然后异步发布。`pv/{site}/{node}/cmd` 消息含 `command_id`、`run_id`、配置版本/引用、动作、过期时间；启停不保留。节点用持久化命令 ID 去重，区分「收到命令」与「算法已启动/停止」，回执经 `ack` 返回。配置和摄像头凭据不用 MQTT 广播，由授权节点拉取。
- **结果：** `pv/{site}/{node}/results` 上传批量结构化数据，标明消息版本、`run_id`、相机/目标、帧或窗口、时间和质量。订阅入库服务校验站点和运行归属，按稳定业务键幂等写入，结果与待判任务同事务。MQTT QoS 1 允许重复，协议确认不等于入库确认；节点保留有界本地待发队列，收到应用层提交确认后删除，对积压和失败报警。图片由独立授权端点传输，只在结果中传引用，不传视频、图片二进制或密码。
- **媒体网关：** Windows 看板已支持本机托管 MediaMTX、主流分析和按需子流预览，参见 README。已用同一摄像头两个测试编号联调，独立多机压力测试与长期稳定性仍待验收。网关设备清单由 Windows DPAPI 单独保护，不随受管 SQLite 数据迁移。

## Windows 正式库逻辑备份和恢复验收

在项目根目录以原部署账户执行（依赖本机 PostgreSQL 18 工具和当前用户 DPAPI）：

```powershell
.venv\Scripts\python.exe -X utf8 -m utils.postgres_backup --daily
.venv\Scripts\python.exe -X utf8 -m utils.postgres_backup --verify local_state\backups\postgres\<备份目录名>
```

`--daily` 每次调用先校验当天归档，有可用归档则复用；不带参数则强制新建。该选项本身不会安装定时任务。校验包含 SHA-256 和 pg_restore 完整解压，不等于真实恢复演练。失败不发布新目录，手工归档和迁移备份不参与日备份清理。归档只包括 pv_managed，不含角色、DPAPI、视频、证据图或初始化文件；另行保护和备份这些文件。归档含业务数据，限制目录权限并保存受保护的异机副本。

恢复演练只在隔离、空白的测试数据库中执行。先核对实例、端口、数据库名和数据目录，再以测试库所有者运行 `pg_restore --single-transaction --no-owner --no-acl -h 127.0.0.1 -p <测试端口> -U <测试用户> -d <空测试库> <备份目录>\managed.dump`。核对 routes、sources、runs、results、assets 及运行目录文件与备份时的数据。不要覆盖正在使用的正式库；正式恢复前需停写、保留现场、核对备份之后的增量和应用账户权限。
