# Windows 单机：NSSM 管理监控服务

使用项目内 `nssm-2.24\win64\nssm.exe`。项目服务均为手动启动，不随 Windows 开机启动。PostgreSQL 继续使用已安装的原生 Windows 服务，安装脚本不修改它。看板把逐路启停写入现有 PostgreSQL，算法服务读取。

| 服务名 | 职责 |
|---|---|
| `PV-Monitor-Gateway` | 独立托管本机 MediaMTX，使用已有摄像头清单；看板重启不关闭主码流网关 |
| `PV-Monitor-Algorithm` | 常驻读取 PostgreSQL 任务，分别预热支架、立柱文件模型；空闲时不拉流，保留模型占用的内存和 GPU 资源 |
| `PV-Monitor-Dashboard` | 提供 Vue 看板和业务 API，提交启停指令，不运行算法；仅监听 `127.0.0.1:8023` |
| `PV-Monitor-Images`（可选） | 本机钉钉证据图端点，不含外网 HTTPS 反向代理，见[钉钉配置](dingtalk_setup.md) |

## 1. 准备

1. 如当前运行着旧版看板，先在页面停止并等各路分析收尾，再退出旧看板/旧媒体网关。不要让旧看板或 `main.py` 与服务模式并行运行。原生 PostgreSQL 保持原样。
2. 在项目根目录用原部署账户准备依赖与前端。FFmpeg 须能找到，MediaMTX 可使用原来的 `local_state\gateway\v1.22.1\mediamtx.exe`。如路径不同，安装时传 `-FFmpeg <ffmpeg.exe 的绝对路径>` 和 `-MediaMTX <mediamtx.exe 的绝对路径>`。

   ```powershell
   uv sync --locked --extra postgres
   npm.cmd ci --prefix frontend
   npm.cmd run build --prefix frontend
   ```

3. 使用**创建 PostgreSQL 与摄像头 DPAPI 配置的同一 Windows 账户**，以管理员权限打开 PowerShell。不要用 `LocalSystem` 或另一账户来运行项目服务；不要设置 `PV_POSTGRES_DSN` 覆盖本机配置。Windows 服务登录用账户密码，不是 PIN。先注册为禁用（尚未设置账户，防止误启动）：

   ```powershell
   .\install-monitoring-services.ps1
   ```

   如果需要图片服务，两次脚本命令都加 `-IncludeDingTalkImages`。打开 `services.msc`，在各新服务的「属性 → 登录 → 此账户」填写原部署账户及密码。不要把密码写入脚本或作为 NSSM 命令行参数。确认该账户拥有「作为服务登录」权限，以及项目目录、Python、FFmpeg/MediaMTX 和运行目录的访问权限。之后执行：

   ```powershell
   .\install-monitoring-services.ps1 -EnableManual
   ```

   脚本会核对服务登录账户后改成「手动」，不会启动服务，不会覆写同名服务。如果账户或权限受域策略限制，先由管理员确认；不应改回 LocalSystem 或把凭据改成明文。首次安装后需要验证在普通桌面退出登录时，服务仍能解密原账户的 DPAPI 文件。

## 2. 启停与验收

确认 PostgreSQL 已运行，然后在管理员 PowerShell 中按顺序启动：

```powershell
Start-Service PV-Monitor-Gateway
Start-Service PV-Monitor-Algorithm
Start-Service PV-Monitor-Dashboard
Get-Service 'PV-Monitor-*'
```

如安装了图片服务，再执行 `Start-Service PV-Monitor-Images`。也可在 `services.msc` 操作。服务状态 `Running` 不等于业务就绪：在 `http://127.0.0.1:8023` 的「算法分析」确认算法服务在线；批量处理文件前建议等两个文件模型均显示「已就绪」。实时分析另需确认网关设备可用。

- **文件模型复用**：每类一个常驻进程，启动时用 1920×1080 模拟图像预热，支架按配置批量、立柱单帧；输入规格变化时按新规格预热，设备或模型文件变化时重载。仅复用推理后端，各次运行独立建立跟踪、基准、测量、频谱、计时和结果队列。查看各次 `run.log` 中的 PID、复用和首批耗时。服务重启后需重新预热。
- **并发与故障**：常驻模型尚未就绪、同类忙碌或异常恢复期间，新文件任务走原独立进程，不等待前一路。实时任务一直使用独立进程。常驻进程异常退出后节点自动重建，不自动重跑失败任务。更新本版本时先等所有任务收尾，再重启 `PV-Monitor-Algorithm` 与 `PV-Monitor-Dashboard`，并刷新浏览器。
- **开始分析**：按已发布版本提交当前路线的运行记录和 `StartTask`，节点收到后取该版本及任务参数。指令表保存运行编号和版本引用，不存 RTSP 凭据。
- **停止分析**：只提交该路的 `StopTask`。已投递的任务由节点收尾；若启动意图还未被节点接收，则直接取消。未收到的停止命令到期后，界面恢复原运行状态，可重试，不冒充已停。服务继续在线，其他路线不受影响。数据库暂时不可用不会主动停止正在分析的路线；结果保留在本机队列等待补传。
- **重启**：看板重启不停止已运行的分析；**停止整个算法服务**会尝试收尾所有由该服务启动的路线。服务重启后回到等待状态，不自动重放旧 `StartTask`；需要用户重新开始。强制终止可能丢失尚未落盘的数据，仍存活或未收尾的旧任务应先在页面、日志与进程中核对，不要凭 PID 手工误杀。
- **验收**：启动两条路线，停止 A 后观察 B 的测量继续增长；重启看板后核对 B 仍在分析；停止算法服务后确认 B 收尾，再启动算法服务核对其回到空闲。用测试相机先演练，不在正式监测中用断电或强杀来验证。

关停整个项目时先在页面结束各路并等收尾，再停止看板、算法、网关；不要仅关闭看板作为全停操作。PostgreSQL 不用停止。

## 3. 摄像头维护、日志与边界

- 在服务器本机登录看板，打开「数据管理 → 摄像头」即可添加、修改或删除摄像头。不需要停止 NSSM 服务或启动 `start-dashboard-postgres.cmd`。变更前先从页面停止所有分析，等待任务收尾；网关应用配置时会短暂中断预览。删除连接前先移除相应数据源，再到「添加摄像头」的未关联连接列表删除连接。看板和网关必须使用同一个部署账户；不要将 `local_state` 授予其他普通用户写入权限。
- 在「数据管理 → 视频文件」添加服务器已有视频（可先将 MP4 放入项目的 `pole_video` 或 `marker_video`）。各数据源填写唯一的显示名称并选择立柱或支架任务；立柱需填写各自的内参 K、畸变系数 dist，三维反投影另填外参。保存后点「实时预览」查看原画，不启动分析。移除数据源会移除关联任务，不删除原视频、历史运行或告警。
- 「参数设置」只维护共用基础参数。旧参数差异需先核对保存；更新只用于新任务。「算法分析」先选任务类型和对应的摄像头或视频文件，点「保存任务」后可连续添加。已保存任务可单独、勾选或全部启停，清除运行数据不会删除已保存任务。折叠的「更多操作」按来源批量启停视频，包含未建任务的视频。
- 从「最近运行」可直达每次运行的初始画面、基准入库状态和实时分析。两类分析页读取受管运行目录及对应数据库记录，不再回退读取根目录 `output`。
- 从旧版升级到此功能时，先确认没有分析任务，再用管理员 PowerShell 执行以下命令一次。日常添加、移除不需要重启服务，也不需要重新安装服务：

  ```powershell
  Restart-Service PV-Monitor-Gateway
  Restart-Service PV-Monitor-Dashboard
  ```

- 算法显示未在线：先检查算法服务是否已启动、PostgreSQL 是否可访问，以及服务是否以原部署账户运行。
- 服务日志在 `local_state\service_logs`；单路算法日志在 `local_state\monitoring\<运行号>\run.log`。服务标准输出和错误日志按大小轮转；运行目录另行按运维策略保留。登录失败看 Windows 事件查看器中的服务控制管理器日志和服务账户权限。
- 本方案要求看板、节点和网关共享同一台 Windows 主机的运行目录、数据库配置和本机媒体网关。它不是跨机器的算法部署。排程备份、原生 PostgreSQL 的启停设置、钉钉通知内容及公网图片反代独立于本脚本。
