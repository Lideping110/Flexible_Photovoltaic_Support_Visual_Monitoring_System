# 柔性光伏支架可视化监测系统

生产模式可按 [Windows NSSM 常驻部署](docs/architecture/monitoring_nssm_setup.md) 将看板、算法节点和媒体网关拆成手动启动的服务。看板通过本机 PostgreSQL 提交逐路启停指令，算法节点无任务时在线待命。

Windows 单机 PostgreSQL 部署与切换见 [切换手册](docs/architecture/monitoring_postgres_cutover.md)。切换后运行以下 Python 命令时，将 `uv run python` 改为 `uv run --extra postgres python`。


统一入口多进程监测系统：**立柱倾角监测**（分割模型）+ **靶标亚像素跟踪与主频提取**（检测模型），一条命令拉起全部摄像头，输出结构化 JSONL 供可视化消费。

## 启动

```bash
uv run python main.py --refresh-init   # 推理 + Web 大屏（默认 8023）
# 只跑推理时加 --no-dashboard
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | `config.yaml` | 统一配置文件（唯一入口） |
| `--refresh-init` | 关 | 忽略已保存的初始基准，强制重建 init_state.json |
| `--no-dashboard` | 关 | 仅运行采集/推理，不启动 Web 大屏 |
| `--dashboard-port` | `8023` | 统一入口启动的大屏端口 |

## 受管分析与 PostgreSQL

不使用 NSSM 的兼容模式可用 `dashboard.py --config config.yaml` 启动看板，由「摄像头路线」发布配置并启动受管任务。Windows 原生 PostgreSQL 切换完成后，日常按 [NSSM 部署手册](docs/architecture/monitoring_nssm_setup.md) 启动服务；`start-dashboard-postgres.cmd` 仅作为不使用 NSSM 时的兼容入口。部署账户通过 DPAPI 连接，勿再设置 `PV_POSTGRES_DSN`。受管任务支持独立队列断线补传，不回退旧 SQLite 业务库。告警中心支持确认、处置、[钉钉群告警通知](docs/architecture/dingtalk_setup.md)（在看板「告警记录 → 通知设置」配置），默认不外发。旧 `main.py` 直接启动方式仍是兼容模式。切换、迁移及媒体网关边界见 [部署说明](docs/architecture/monitoring_postgres_cutover.md)。

## 目录结构

```
main.py                       # 统一入口
config.yaml                   # 唯一配置文件（摄像头/模型/分支参数/运行参数）
utils/                        # 公共工具（跨分支通用，模块顶层绝不 import 推理框架）
  ├── common.py               #   日志 / 相机 / 队列背压 / 数值清洗 / 模型选择 / JSON 序列化
  ├── config.py               #   配置加载与校验
  ├── persist.py              #   初始基准原子持久化（init_frame.jpg + init_state.json）
  ├── anchor.py               #   持久 ID 锚点匹配层（遮挡换轨纠正）
  ├── inference.py            #   批推理基类（BatchInferenceBase/Seg/Det）+ ByteTrack 关联
  ├── capture.py              #   拉流进程（每分支 1 个，内部每摄像头 1 个读流线程）
  ├── recorder.py             #   Recorder 进程（单一写入者，JSONL + latest.json）
  └── supervisor.py           #   Supervisor 主进程：spawn + 健康监控 + 优雅退出
pole_tilt_monitor/            # 立柱分支（分割模型 + 倾角测量算法）
  ├── worker.py               #   立柱推理进程（整秒攒批 + PoleCameraSession 会话类）
  └── monitor.py ...          #   倾角测量算法（RANSAC/质量门控/EMA/基准）
marker_subpixel_tracker/      # 靶标分支（检测模型 + 亚像素跟踪算法）
  ├── worker.py               #   靶标推理进程（滑动攒批 + MarkerCameraSession 会话类）
  ├── spectrum.py             #   主频分析进程（30s 窗口 FFT）
  └── pipeline.py ...         #   亚像素定位 / 特征 / 跟踪算法
convert_to_openvino.py        # 模型 .pt/.onnx → OpenVINO IR 导出工具
output/                       # 结构化输出（JSONL + latest.json 快照）
docs/architecture/            # 架构设计图（5 张 SVG + README）
```

## 架构要点

- **进程总数恒为 7**，与摄像头数量无关：Supervisor + PoleCapture + PoleInference + MarkerCapture + MarkerInference + SpectrumAnalyzer + Recorder；
- **批推理**：每分支推理进程只加载一份模型，跨摄像头攒批前向；跟踪关联按 cam_id 隔离（每摄像头独立 ByteTrack），与 JRY_BAA_121422「批推理 + 按流关联」同构；
- **批推理基类 + 每摄像头会话类**：`utils/inference.py` 提供 `BatchInferenceBase`（`SegInference`/`DetInference` 继承），两分支复用批预测与自动退化；推理进程按摄像头实例化 `PoleCameraSession`/`MarkerCameraSession`，封装 ByteTrack + 锚点 + 测量 + 基准持久化，替代 dict 状态 + 闭包；
- **单一配置文件**：`cameras[]` 是唯一摄像头清单（id/url/task/内联标定 K·dist·R·t），`task: pole|marker` 指定摄像头角色；
- **初始基准持久化**：首帧保存 `init_frame.jpg` + `init_state.json`（原子写），重启自动加载、delta 延续；
- **持久 ID（两分支语义不同）**：立柱固定 → 锚点框匹配（遮挡换轨如 id2→id9 按初始框几何先验纠正回原 ID）；靶标晃动 → 靠 ByteTrack raw id 持续跟踪维持身份，初始框仅存档、不参与匹配；

## 输出结构

```
output/
├── events.jsonl                                  # 全生命周期事件
├── pole/{cam_id}/
│   ├── measurements.jsonl                        # 逐杆逐帧倾角（含 delta/质量/报警）
│   ├── latest.json                               # 实时快照（可视化轮询）
│   ├── calibration.yaml                          # 落盘标定
│   ├── {cam_id}_annotated.mp4                    # main 收尾自动生成：标注视频（检测框+拟合直线，H.264）
│   └── init/{init_frame.jpg, init_state.json}    # 初始基准
└── marker/{cam_id}/
    ├── displacement.jsonl                        # 逐帧位移（px/mm）
    ├── spectrum.jsonl                            # 每 30s 保存 dx、dy 两轴频谱；Web 只展示 dy
    ├── latest.json
    ├── {cam_id}_annotated.mp4                    # main 收尾自动生成（仅 file 源相机）
    └── init/...
└── viz/                                          # 方案A离线标注视频（viz_overlay.py 手动产物）
    ├── {cam_id}_annotated.mp4                    # 结果回贴原始视频
    ├── {cam_id}_baseline_frame_N.jpg             # pole 基线参考图（对齐 pole_tilt_monitor）
    └── frames/{cam_id}/frame_XXXXXX.jpg          # 标注帧 jpg（视觉 QA）
```

> 产物归属约定：**运行 main** 的内容全部落在 `output/<branch>/<cam_id>/` 下（含该相机的标注视频，由 supervisor 收尾阶段对 file 源相机自动生成，实时流源无本地文件则跳过）；**运行 viz_overlay** 的视频与基线图落在 `output/viz/`。Web 大屏实时画面优先播放每相机文件夹下的标注视频。
>
> **先清后跑**：每个相机的 `{measurements,displacement,spectrum}.jsonl` 会在本次运行的**首次写入时截断**（Recorder 以 `"w"` 开文件，同一次运行内后续写入仍是追加）。原因是 `ts` 为「相对源视频/流的秒」，每次运行都从 0 重新计时——若沿用追加，同一相机的文件里会叠出多段各自从 0 开始的时序，采样间隔中位数被拉小后 FFT 频率轴随之错乱（实测把 0.06Hz 主频算成 25.9Hz、索力算成千万级）。`latest.json` 仍覆盖写，`init/` 仍按 `--refresh-init` 语义持久化。
> 换摄像头/换源后必须重跑 main，否则旧数据的时间基准与新媒体文件对不上（例如把 RTSP 的 48s 数据配到 11.9s 的视频上）。

### 本机媒体网关（Vue 看板）

先安装 FFmpeg（包含 libx264）和 MediaMTX（本机验证版本 v1.22.1），加入 PATH，或用 `PV_MEDIAMTX` 指定 MediaMTX 可执行文件。首次部署或更新前端时运行 `npm --prefix frontend ci` 和 `npm --prefix frontend run build`。

```powershell
uv run python dashboard.py --config config.yaml --port 8023
```

1. 使用服务器本机浏览器访问 `http://127.0.0.1:8023`，登录后打开「数据管理 → 摄像头 → 添加摄像头」。填写唯一的显示名称（例如 `1号方阵01号相机` 或 `marker_cam_01`），选择立柱分析或支架分析。内部编号自动生成，改名无需重新登记。
2. 填写局域网 IPv4 的 RTSP 主码流地址和可选的同机子码流地址，输入时默认显示，可点击「隐藏码流地址」遮挡账号密码，再点击「登记摄像头连接」。看板使用当前 Windows 用户的 DPAPI 加密保存 `local_state/gateway/cameras.dpapi`，不回显地址。重启看板自动恢复，使用其他账户或迁移机器时需重新登记或恢复原账户环境。解密失败时禁止覆盖。仅该加密清单受此保护，不包括历史配置、进程环境和旧脚本。
3. 「总览 → 网关预览」最多同时选择 4 路；单画面看主码流，多画面优先按需拉子码流，未配置则复用主流。放大切回主流。播放顺序为 WebRTC 原流 → WebRTC H.264 → HLS H.264。主流就绪仅表示本机 RTSP DESCRIBE 成功，不证明画面持续更新，请同时检查实际播放。
4. 在「数据管理」中测试首帧，核对机位、画面尺寸和标定后保存数据源，无需框选背景。更换物理设备请新建数据源；改变视角请更新机位 / 视角并重新核对标定。
5. 在「算法分析」保存任务。摄像头和视频文件首次使用时，核对结构状态后点击「初始化底库并重启分析」。批量操作「全部初始化底库并重启分析」针对全部可用的已保存任务，不限于勾选项。确认后先停止对应运行，等待收尾，再以新画面建立零点。新底库在运行收尾时完整入库后生效，旧版本保留；失败或数据不全不替换原底库。
6. 普通开始、服务重启后的再次启动和断流重连均沿用原底库。没有匹配的底库时不会自动建库；分辨率、目标身份等检查未通过时请先核对机位、遮挡及参数，勿用重置零点掩盖真实位移。

**运行限制：** 设备变更会重启网关，全部预览短暂中断；受管任务未结束时禁止变更，有已发布路线引用的设备不可直接删除。关闭看板也会停止其托管网关，请先停止使用它的分析任务。只关闭浏览器不影响网关。`--no-stream` 不启动托管网关。独立启动方式 `uv run python media_gateway.py --camera cam64` 仅供单独调试，不能与托管网关共用端口。本机回环访问，不要通过反向代理公开设备管理入口。

> 注：RTSP 相机目前**没有落盘的「处理好的录像」**（supervisor 仅对 file 源生成 `_annotated.mp4`，RTSP 源跳过）。非实时/录像回放形态待后续接入「持续录制 + 离线标注」能力后再补齐。

## Web 大屏（dashboard.py）

```bash
uv run python dashboard.py --config config.yaml --port 8023
# 浏览器打开 http://127.0.0.1:8023
```

运行 `uv run python main.py` 会自动以子进程启动同一个大屏，并在 main 结束时回收；
上面的命令适合需要独立运行/调试大屏的场景。

左右分屏：**左＝立柱倾角监测**、**右＝视频测振**；每侧含「初始状态画面 / 实时展示(分析)界面」两个视图，视图内可按相机下拉切换（多路摄像头各自独立）。

| 路由 | 说明 |
|---|---|
| `GET /` | 大屏页面 |
| `GET /api/state` | 左（立柱 初始基准 + 当前快照 + 时间线）/ 右（测振 最新 30s 窗口） |
| `GET /api/marker_window?cam=<id>&t=<sec>` | 测振**播放联动**：返回「以 t 结尾的最近 30s」窗口的时移曲线 + **同一窗口**的振动分析 + 频谱出图门限（`fft_ready` / `fft_cover_s` / `fft_need_s` / `fft_reason`）；`t` 省略 = 最新 |
| `GET /video/<cam>` | RTSP 相机 MJPEG 实时帧流（旧版直连源，纯原始画面） |
| `GET /media/...` | 原始视频、标注视频、初始帧图（支持 Range，`<video>` 可直接播） |

### 视频文件源的播放联动

`cameras[].url` 为本地视频文件时，实时界面用 `<video>` 播放 `output/<branch>/<cam_id>/<cam_id>_annotated.mp4`（不存在则回退原视频），并且**画面播到哪，下面的表格/曲线就是哪一段**：

- **左**：`timeupdate` → 在时间线里取 `ts <= currentTime` 的最近快照，驱动「当前状态」表；
- **右**：`timeupdate`（节流 0.4s，拖动进度条由 `seeked` 强制重拉）→ 请求 `/api/marker_window`，把时移曲线窗口、频谱图与振动分析一起切到 `[t-30, t]`；三者取自**同一段数据**，避免"曲线是这 30s、主频却来自另一 30s"的错配；
- 实时流源（RTSP）没有 `currentTime`，退回「最新窗口」展示。

#### 频谱图为什么要等窗口攒够才出图

频谱是"一整段稳态数据"的统计量，不是逐帧量。**数据不够时画出来的只是趋势/噪声形状，不是谱**。

此前 `chartSpectrum` 由前端本地实时算 FFT，判据是"曲线有 8 个采样点就画"——25fps 下约 **0.32s** 就冒出一条曲线，与主链路"每 `window_s` 秒一窗"的语义完全背离，这就是"刚开始就有频率曲线"的原因。

现在改为**只读后端结论**（`_fft_gate`，与振动分析表里"主频"同一条判据），未满窗时只显示「等待首窗数据… 累积 X / 需 Y s」，不画曲线。因此：

| 场景 | 行为 |
|---|---|
| 播放到 0 ~ 门限前 | 频谱区显示累积进度，**不出曲线**；表格里主频为 `—`（两者永远同步） |
| 跨过门限后 | 出曲线，图上标注的主频**直接用后端值**（不再前端自己找峰，避免"图上 3.12Hz、表格 `—`"） |
| 页面刚打开且未播放 | 走「最新窗口」语义（与左侧一致），显示当前完整窗口的结果 |

#### 播放末尾为什么要强制刷新一次

`timeupdate` 有 0.4s 节流（避免每帧都发请求），但**末尾几次更新的增量往往小于门限，会被一直跳过**；又因为标注视频带 `loop`，循环回绕时浏览器**不触发 `ended`**。两者叠加就会出现"视频播完了、曲线还停在中途窗口"：

> 实测停在 `t=11.36s`，而数据实际到 `11.84s` —— 界面显示 `M1 0.088Hz / SNR 2540.1`、`M2 0.128Hz / SNR 301.8`，而文件里是 `M1 0.0842Hz / SNR 3741.4`、`M2 0.1202Hz / SNR 389.6`。**这正是"界面 SNR 和 spectrum.jsonl 对不上"的真正原因**（反查 SNR 逐位吻合，可确证窗口终点是 11.36s 而非 11.84s）。

处理：**离末尾不足 0.5s 时逐帧强制刷新**（绕过节流），回绕前必落在数据末端；`pause`（暂停点就是用户要看的时刻）与 `ended`（非 loop 场景）同样强制重拉；请求撞车时不丢弃，改为**排队补跑**。

> 注：循环回绕到 0 之后，窗口会重新从 `[0,0]` 开始累积（回到「等待首窗数据」，约 10s 后再出频谱）。这是循环播放的固有行为。若希望短视频（源短于 `marker.fft.window_s`）**始终显示整段分析结果**、不做重复累积，需要改窗口定义，属**待定项**。

### 联动逻辑改完怎么自检

```bash
uv run python dashboard.py --config config.yaml --port 8023   # 先起大屏
node tools/frontend_probe.js                                  # 再跑探针（脚本已移出仓库，见下注）
```

> 注：`tools/` 目录已于 2026-11-27 移出仓库。需要跑探针时先恢复：
> `git checkout c39a2dd -- tools/`（该提交含 frontend_probe.js 与全部回归测试）。

探针从运行中的大屏拉首页 HTML，抽出内嵌的真实脚本，在最小 DOM 沙箱里执行，打印各时刻的窗口范围、曲线点数、**频谱门限与频谱图实际画了什么**、分析表数值。它还会**模拟真实 DOM 事件**（`addEventListener` 挂上的 `timeupdate` / `pause` / `ended` 由 `fire()` 触发，并带上 `duration`），因此能直接复现"末尾被节流吞掉"这类只在事件序列里才暴露的问题。

**判定要点**：曲线点数随 t 增长并在一个窗口后保持有界；`t<10s` 频谱区只出现「等待首窗数据…」且主频为 `—`；`t>=10s` 才出频谱且图上主频与表格主频一致；**播放末尾必须强制刷新到数据末端**（不得停在中途窗口，最终值应与 `spectrum.jsonl` 的 `dy` 行逐位一致）；索力显示生产链的模型估算，并设置频率法/垂度法两条并列结果。改动联动逻辑后跑一次，可确认前后端口径没有分叉。

### 挠度与索力

索力由 `cable_force.yaml` 的静力模型生成理论初值，再由生产链分别输出每跨整体频率法索力与逐索垂度法索力；二者都是模型估算，不融合为单一值。相对索力指数 `cable_force_idx` 已从报警配置和大屏删除，不参与索力计算或报警。

挠度报警字段 `deflection_mm` 是**单个靶标相对持久化初始帧的窗均竖向位移**，不是绝对垂度、不是振动幅值、也不是索力报警；向下为正，向上时截为 0。垂度法索力另按“理论安装垂度 + 该索有符号窗均位移”逆解，允许回升时索力增大。

| 列 | 来源 | 性质 |
|---|---|---|
| 最大振幅(mm) | 窗口内垂向位移去趋势后峰峰值的一半 | 真实计算 |
| 上下振动主频率 dy (Hz) | 垂向位移 `dy` 的窗口 FFT/联合识频（复用主链路） | 真实计算 |
| 挠度(mm) | 靶标相对持久化初始帧的窗均竖向位移 | 真实计算 |
| 索力(kN) | 频率法双索整体 / 垂度法逐索静力逆解 | 模型估算，未现场标定 |

**主频 / 频谱的可信度门限**（与主链路 `SpectrumAnalyzer` 同一套判定，不是另一套标准）：

- 三个参数全部取自 config 的 `marker.fft`：`min_samples`（窗口内最少样本）、`snr`（最小信噪比）、`min_span_s`（窗口内样本**实际跨度**下限，秒）；
- 跨度不足时**不出频谱、不给主频**——此时 FFT 主峰只是运动趋势的伪峰，画出来/算出来都没有意义；
- **主频与频谱图共用这一条判据**（后端 `_fft_gate` 单一来源，`/api/state` 与 `/api/marker_window` 各调一次同一个函数），所以"表格里有主频"与"频谱图出现曲线"永远同刻发生，不会一边有一边空；
- 源总长不足 `window_s` 时，跨度门限取 `min(min_span_s, window_s)`——否则拿名义 30s 去判会**永远判未满窗**（11.9s 的短视频频谱永不出图）。主链路冲刷末窗时同样按实际样本成窗，口径一致；
- 想严格"满 30s 才出图"，把 `marker.fft.min_span_s` 改成 `30.0` 即可，**不需要改代码**；
- 不满足时主频显示 `—`、频谱区显示累积进度，并在标题处标注「窗口 Xs 样本不足，主频需 ≥Ns 窗口」。可信度指标（样本数 / 跨度 / SNR）随每次响应返回。

（挠度与索力不参与上述频谱门限，见上一节。另：界面标题里的"最近 30s"与 `marker.fft.window_s` 是同一个数，若改窗口长度需同步改标题文案。）

## 结果可视化（方案 A：回贴原始视频）

```bash
uv run python viz_overlay.py                  # 全部摄像头
uv run python viz_overlay.py --cam marker_cam_01 --dump-frames 6
```

- 原理：按 `frame_id`（源视频 0 基真帧序）顺序遍历原始视频逐帧对位叠加，规避 H.264 seek 漂移；
- **坐标系对齐**：marker 分支固定不去畸变 → 直接叠加；pole 分支按
  `cameras[].undistort` 逐相机决定（缺省跟随 `pole.measurement.mode`：
  `image_relative` 去畸变、`world_3d` 不去畸变）。capture 阶段若已去畸变，
  渲染前对每帧做同参数去畸变，保证 `box/top/bottom` 严丝合缝；
- **渲染对齐**：pole 分支复刻 `D:\摄像头拉流 pole_tilt_monitor` 的实时渲染风格
  （`vision.draw_measurement`）：白框、绿顶/红底端点圆、青色中心线、白字
  `ID..Q..OK LR..FB..T..deg`、INVALID 橙字、ALARM 红字、顶部 HUD
  `Frame N  Baseline poles: M`；离线回放与实时监测画面像素级一致，可直接对比；
- **基线参考图**：pole 分支额外产出 `{cam_id}_baseline_frame_N.jpg`——回读首有效帧、
  去畸变后绘制各杆中位基线（对齐 `save_relative_baseline_images`）；
- 叠加内容：立柱框 + 端点圆 + 中心线 + 倾角标签；靶标框 + 亚像素中心十字
  + 累计位移(mm) + mm/px；
- **亚像素中心十字的尺寸/线宽只在 `utils/common.py` 定义一次**
  （`CROSS_SIZE_PX` / `CROSS_THICKNESS` / `CROSS_DOT_RADIUS`，绘制函数
  `draw_subpixel_cross`），`viz/render.py`（标注视频 + 实时叠加）与
  `utils/persist.py`（init_frame.jpg）都调它，**改一处三处同时生效**。
  此前两处各抄了一份 `size = max(18, min(bw,bh)*0.9)` 的自适应公式，结果是靶标框
  一大十字就跟着暴涨（框 110px 时算出 99px 跨度、线宽 3+黑边 5，几乎盖住整个靶标）。
  两个注意点：① `CROSS_THICKNESS` **不要设成 1**——1px 细线经 JPEG / H.264 的色度
  子采样后会被压掉大半（实测只剩 4×4 像素的红点、十字几乎不可见）；② 十字跨度有
  上限，不再随大框无限放大，小框才按比例收缩。效果对比见 `docs/cross_marker_compare.jpg`。
- 只消费 `output/` + 源视频，不 import 推理栈（无模型文件也能跑）；RTSP 实时源
  不支持离线回放，请先录制成文件。

## 取流地址（现场部署参考）

```
rtsp://admin:xxx@192.168.1.64:554/streaming/Channels/101   # 主码流
rtsp://admin:xxx@192.168.1.64:554/streaming/Channels/102   # 子码流
```

以上为直接配置示例。使用看板管理时请在「数据管理」登记摄像头，不要把含密码的 RTSP 地址写进项目配置。

### 看板操作流程

1. **参数设置**：统一编辑立柱、支架及工程与索力参数。若提示旧数据源参数不同，请先核对并保存。新任务采用保存后的数值，运行中的任务和历史记录保留原参数。
2. **数据管理**：选择「摄像头」或「视频文件」。视频从服务器列表选择（可先将 MP4 放入 `pole_video` 或 `marker_video`）。填写显示名称并选择分析任务。立柱数据源须单独填写相机内参 K 和畸变系数 dist；三维反投影还需外参 R、t。支架使用统一的靶标参数。切换数据源会保留本页草稿，可用「一键保存并发布」批量保存。移除数据源会移除关联任务，不删除源文件和历史运行。保存后点击「实时预览」查看原始画面，不会启动分析。网关摄像头在本机使用 WebRTC，必要时回退到转码或 HLS；视频文件直接播放，浏览器不支持时使用无声、不可拖动的兼容预览。
3. **算法分析**：选择任务类型和匹配的数据源，点击「保存任务」，继续添加下一条。每个数据源可保留一个任务，也可「保存并开始」。在「已保存任务」中可单路、勾选或全部启停，无底库时需单路或全部手动初始化并重启分析。「更多操作」按所选任务类型批量启停视频，包含未保存为任务的视频，不含摄像头。
4. **立柱分析 / 支架分析**：默认显示正在运行或最近启动的受管任务，可按来源切换。从「最近运行」点击「初始画面」或「实时分析」查看指定那一次，点击「返回最新运行」解除锁定。实时页默认轮询算法标注快照，不是连续视频，可切换到原画。立柱左右、前后和总倾角变化是三个独立指标，达到各自阈值时记录一次，回落到阈值以下后重新计警；持续超限仍显示阈值状态，不重复创建告警。

受管结果在 `local_state/monitoring/<运行ID>/output/<pole或marker>/<数据源ID>/`，不是项目根目录的 `output/`。其中 `analysis.jpg` 只保留最近标注画面；`init/` 下 `init_original.png` 为未叠加标注的初始图（可能已去畸变），`init_frame.jpg` 为标注图，`init_state.json` 保存基准数据；支架启用并建立 ECC 固定模板后另有 `ecc_fixed_<靶标ID>.png` 预览、`.npy` 算法模板和 `ecc_fixed.json` 清单。手动初始化时有测量且基准完整，收尾会将基准文件内容写入 PostgreSQL `pv_managed.assets`，下次匹配时校验后恢复。原视频、实时快照与告警图片不是该表中的基准。仅点击「测试首帧」不会建库。清除运行后，可在「立柱分析 / 支架分析 → 初始画面 → 查看已入库基准」只读查看历史基准，不需要重跑，不会恢复已清除的测量和告警。

在「算法分析 → 最近运行」可逐条清除或一键清除所有已结束运行的测量数据、告警/处置记录、快照和运行文件。待补传的运行不能清除；已保存任务、路线配置、源视频、已入库基准及既有备份不受影响。已经推送到钉钉的消息不会撤回。
