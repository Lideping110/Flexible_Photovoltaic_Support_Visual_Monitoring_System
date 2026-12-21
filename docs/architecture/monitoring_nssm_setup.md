# Windows 单机：NSSM 管理监控服务

使用项目内 `nssm-2.24\win64\nssm.exe`。项目服务均为手动启动，不随 Windows 开机启动。PostgreSQL 继续使用已安装的原生 Windows 服务，安装脚本不修改它；MQTT Broker 单独部署/管理，不在项目服务脚本中安装。

| 服务名 | 职责 |
|---|---|
| `PV-Monitor-Gateway` | 独立托管本机 MediaMTX，使用已有摄像头清单；看板重启不关闭主码流网关 |
| `PV-Monitor-Algorithm` | 常驻等待 MQTT 指令；空闲时不加载推理模型、不为分析拉流；每个运行任务单独启动子进程 |
| `PV-Monitor-Dashboard` | 提供 Vue 看板和业务 API，提交启停指令，不运行算法；仅监听 `127.0.0.1:8023` |
| `PV-Monitor-Images`（可选） | 本机钉钉证据图端点，不含外网 HTTPS 反向代理，见[钉钉配置](dingtalk_setup.md) |

## 1. 准备

1. 如当前运行着旧版看板，先在页面停止并等各路分析收尾，再退出旧看板/旧媒体网关。不要让旧看板或 `main.py` 与服务模式并行运行。原生 PostgreSQL 保持原样。
2. 在项目根目录用原部署账户准备依赖与前端。FFmpeg 须能找到，MediaMTX 可使用原来的 `local_state\gateway\v1.22.1\mediamtx.exe`。如路径不同，安装时传 `-FFmpeg <ffmpeg.exe 的绝对路径>` 和 `-MediaMTX <mediamtx.exe 的绝对路径>`。

   ```powershell
   uv sync --locked --extra postgres --extra mqtt
   npm.cmd ci --prefix frontend
   npm.cmd run build --prefix frontend
   ```

3. 复制 [MQTT 样例](monitoring-mqtt.example.yaml) 至 `local_state\monitoring\mqtt.yaml`，填入真实 Broker 主机、端口、CA 及两个角色的客户端证书/私钥。主机必须匹配服务端证书 SAN；相对路径从项目根目录计算。私钥不要提交 Git，只给部署账户和必要管理员读权限。如果尚未部署 Broker，可在本机或内网另行配置专用 Broker（例如 Mosquitto），要求双向 TLS、禁用匿名客户端；设 ACL 只允许看板账号写 `pv/<site>/<node>/cmd`，节点账号只读该主题且只写 `pv/<site>/<node>/ack`。看板依据 PostgreSQL 状态展示进度，不需要订阅 `/ack`。保持 `results: false`：运行结果从本机队列写入 PostgreSQL，不依赖看板或 Broker 转运。
4. 使用**创建 PostgreSQL 与摄像头 DPAPI 配置的同一 Windows 账户**，以管理员权限打开 PowerShell。不要用 `LocalSystem` 或另一账户来运行项目服务；不要设置 `PV_POSTGRES_DSN` 覆盖本机配置。Windows 服务登录用账户密码，不是 PIN。先注册为禁用（尚未设置账户，防止误启动）：

   ```powershell
   .\install-monitoring-services.ps1
   ```

   如果需要图片服务，两次脚本命令都加 `-IncludeDingTalkImages`。打开 `services.msc`，在各新服务的「属性 → 登录 → 此账户」填写原部署账户及密码。不要把密码写入脚本或作为 NSSM 命令行参数。确认该账户拥有「作为服务登录」权限，以及项目目录、Python、FFmpeg/MediaMTX、证书和运行目录的访问权限。之后执行：

   ```powershell
   .\install-monitoring-services.ps1 -EnableManual
   ```

   脚本会核对服务登录账户后改成「手动」，不会启动服务，不会覆写同名服务。如果账户或权限受域策略限制，先由管理员确认；不应改回 LocalSystem 或把凭据改成明文。首次安装后需要验证在普通桌面退出登录时，服务仍能解密原账户的 DPAPI 文件。

## 2. 启停与验收

确认 PostgreSQL 和配置好的 Broker 已运行，然后在管理员 PowerShell 中按顺序启动：

```powershell
Start-Service PV-Monitor-Gateway
Start-Service PV-Monitor-Algorithm
Start-Service PV-Monitor-Dashboard
Get-Service 'PV-Monitor-*'
```

如安装了图片服务，再执行 `Start-Service PV-Monitor-Images`。也可在 `services.msc` 操作。服务状态 `Running` 不等于业务就绪：在 `http://127.0.0.1:8023` 的「摄像头路线」确认算法显示「在线 · 空闲」与网关设备出现后，再开始分析。

- **开始分析**：按已发布版本提交当前路线的运行记录和 `StartTask`，节点收到后取该版本及任务参数，运行独立子进程。MQTT 只传命令及版本引用，不传 RTSP 凭据。
- **停止分析**：只提交该路的 `StopTask`。已投递的任务由节点收尾；若启动意图还未被节点接收，则直接取消。未收到的停止命令到期后，界面恢复原运行状态，可重试，不冒充已停。服务继续在线，其他路线不受影响。MQTT 断线不会主动停止正在分析的路线。
- **重启**：看板重启不停止已运行的分析；**停止整个算法服务**会尝试收尾所有由该服务启动的路线。服务重启后回到等待状态，不自动重放旧 `StartTask`；需要用户重新开始。强制终止可能丢失尚未落盘的数据，仍存活或未收尾的旧任务应先在页面、日志与进程中核对，不要凭 PID 手工误杀。
- **验收**：启动两条路线，停止 A 后观察 B 的测量继续增长；重启看板后核对 B 仍在分析；停止算法服务后确认 B 收尾，再启动算法服务核对其回到空闲。用测试相机先演练，不在正式监测中用断电或强杀来验证。

关停整个项目时先在页面结束各路并等收尾，再停止看板、算法、网关；不要仅关闭看板作为全停操作。PostgreSQL 不用停止。

## 3. 摄像头维护、日志与边界

- 独立网关模式下，前端摄像头清单只读，但路线的发布及启停仍可操作。新增或更改设备时，先停止全部分析并停止看板、算法、网关服务；备份本机 `mqtt.yaml`，临时将 `external_gateway` 改成 `false`，使用 `start-dashboard-postgres.cmd` 临时启动看板，在「摄像头管理」保存设备。退出这个临时看板后恢复 `external_gateway: true`，按顺序重启服务。期间不要提交分析任务。
- 看板显示 MQTT 未连接：先检查 Broker、证书 SAN/有效期、私钥读取权限；若看板在线而算法连接不可用，另查节点是否收到 `/cmd` 的成功订阅回执与主题 ACL。
- 服务日志在 `local_state\service_logs`；单路算法日志在 `local_state\monitoring\<运行号>\run.log`。服务标准输出和错误日志按大小轮转；运行目录另行按运维策略保留。登录失败看 Windows 事件查看器中的服务控制管理器日志和服务账户权限。
- 本方案要求看板、节点和网关共享同一台 Windows 主机的运行目录、数据库配置和本机媒体网关。它不是跨机器的算法部署。排程备份、原生 PostgreSQL 的启停设置、钉钉通知内容及公网图片反代独立于本脚本。
