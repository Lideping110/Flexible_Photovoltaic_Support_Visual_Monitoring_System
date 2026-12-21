<script setup>
import {ref,computed,onMounted,onBeforeUnmount} from 'vue';
const props=defineProps({api:Function,post:Function});
async function refreshGateways(){gateways.value=(await props.api('/api/routes/list')).gateways||[]}
defineExpose({refreshGateways});
const gateways=ref([]),routes=ref([]), runs=ref([]),files=ref([]),form=ref(null),version=ref(0),tab=ref(0),preview=ref(null);
const notice=ref(''),error=ref(''),busy=ref(false),original=ref(''),sourceType=ref('file');
const tabs=['来源与任务','标定与工程','算法与报警'];
const states={starting:'启动中',running:'分析中',stopping:'正在收尾',failed:'失败',stopped:'已停止',completed:'已完成'};
const health=ref(null);
const active=r=>r && ['starting','running','stopping'].includes(r.status);
const selected=computed(()=>runs.value.find(r=>r.route===form.value?.id));
const dirty=computed(()=>JSON.stringify(form.value)!==original.value);
const pole=computed(()=>form.value?.task==='pole');
let template,timer;
const emptyToNull=v=>v===''?null:v;
const staticFields={design_temperature_c:'设计参考温度 (°C)',thermal_expansion_alpha:'热膨胀系数 (1/°C)',bare_horizontal_force_kN:'裸索水平预拉力 (kN)',bare_mass_kg_m:'裸索线密度 (kg/m)',added_mass_kg_m:'附加线密度 (kg/m)',E_MPa:'弹性模量 (MPa)',area_mm2:'截面积 (mm²)',deadband_mm:'静态更新死区 (mm)',gravity_m_s2:'重力加速度 (m/s²)'};
const poleFields={pole_length_m:'立柱长度 (m)',ground_z_m:'地面高程 (m)',endpoint_ratio:'端点采样比例',ransac_residual_px:'拟合残差 (px)',ransac_iterations:'拟合迭代次数',body_trim_ratio:'柱身裁切比例',quality_threshold:'质量下限',min_ray_plane_angle_deg:'最小射线角 (°)',max_centerline_residual_px:'最大中心线残差 (px)',max_endpoint_spread_px:'端点最大离散 (px)',bottom_jitter_tolerance_px:'底端抖动容差 (px)',max_length_error_ratio:'最大长度误差比'};
const fields=computed(()=>{
 const d=form.value;
 if(!d)return [];
 return pole.value?[
 ['采样与基准',d.pole,{sample_fps:'采样率 (fps)'}],['基准采集',d.pole.baseline,{frames:'三维基准帧数',relative_frames:'相对角基准帧数'}],
 ['滤波',d.pole.filter,{alpha:'滤波系数'}],['倾角报警',d.pole.alarm,{left_right_deg:'左右变化 (°)',front_back_deg:'前后变化 (°)',total_deg:'总角变化 (°)'}],
 ['测量高级参数',d.pole.measurement,poleFields],['质量权重',d.pole.measurement.quality_weights,Object.fromEntries(Object.keys(d.pole.measurement.quality_weights).map(k=>[k,k]))]
 ]:[['频谱窗口',d.marker.fft,{window_s:'窗口时长 (s)',min_span_s:'最短有效覆盖 (s)',min_samples:'最少样本',snr:'最低信噪比'}],
 ['支架报警 · 0 表示关闭',d.marker.alarm,{amplitude_mm:'振幅 (mm)',deflection_mm:'挠度 (mm)'}],
 ['工程模型筛选 · 独立于报警线',d.marker,{static_amp_limit_mm:'静稳振幅上限 (mm)'}],
 ['定位高级参数',d.marker.localization,{structure_sigma:'结构 σ',min_lambda_min:'纹理下限',subpixel_window:'亚像素窗口',win_ratio:'窗口比例',win_max:'窗口上限',min_spacing:'最小间隔',max_jump_px:'最大跳变 (px)'}]];
});
async function work(fn){if(busy.value)return;busy.value=true;error.value='';notice.value='';try{await fn()}catch(e){error.value=e.message}finally{busy.value=false}}
async function sync(){const data=await props.api('/api/routes/status');health.value=data;if(data.online!==false)runs.value=data.runs}
async function load(id){const data=await props.api('/api/routes/list');gateways.value=data.gateways||[];routes.value=data.routes;files.value=data.files;template=data.template;select(routes.value.find(r=>r.config.id===id)||routes.value[0],true);await sync()}
function select(item,force=false){
 if(!force && dirty.value && !confirm('尚未发布的修改将丢失，继续？'))return;
 form.value=JSON.parse(JSON.stringify(item?.config||template));version.value=item?.version||0;preview.value=null;tab.value=0;
 sourceType.value=form.value.url.includes('://')||form.value.url==='@configured'?'stream':'file';
 original.value=JSON.stringify(form.value);error.value='';notice.value='';
}
function changeTask(){form.value.undistort=pole.value && form.value.pole.measurement.mode==='image_relative';preview.value=null}
function test(){work(async()=>{preview.value=null;const p=await props.post('/api/routes/test',{config:form.value});preview.value=p;if(!form.value.width && !form.value.height){form.value.width=p.width;form.value.height=p.height}notice.value='首帧读取成功，请核对画面和标定尺寸。'})}
function publish(){work(async()=>{const id=form.value.id;const result=await props.post('/api/routes/publish',{config:form.value,version:version.value});await load(id);notice.value=`已保存 ${id} · V${result.version}，下次启动使用该版本。`})}
function start(){work(async()=>{
 const d=form.value;
 const data={id:d.id,version:version.value,request:crypto.randomUUID().replaceAll('-','')};
 const result=await props.post('/api/routes/start',data);
 if(result.requires_baseline){
  if(!confirm(`视角「${d.view}」没有可沿用的基准。确认以当前结构状态建立新零点？这不会改写旧视角的历史基准。`))return;
  await props.post('/api/routes/start',{...data,create_baseline:true});
 }
 await sync();notice.value=sourceType.value==='stream'?'任务已提交，请查看固定背景和目标复核结果。':'已提交后台分析，可关闭此页面。';
})}
function chooseBackground(){form.value.live_roi=[0,0,96,96]}
function stop(job){work(async()=>{await props.post('/api/routes/stop',{id:job.id});await sync();notice.value='已提交停止请求，请在最近运行查看该路收尾状态。'})}
onMounted(()=>{work(()=>load());timer=setInterval(()=>{if(!busy.value)sync().catch(e=>error.value=e.message)},2500)});
onBeforeUnmount(()=>clearInterval(timer));
</script>
<template>
<section class="route-editor">
 <aside class="panel route-list"><div class="bar"><h2>视频路线</h2><button class="plain" :disabled="busy||!template" @click="select(null)">＋ 新建</button></div>
 <button v-for="r in routes" :key="r.config.id" class="route-choice" :class="{current:version&&r.config.id===form?.id}" :disabled="busy" @click="select(r)">
 <strong>{{r.config.name}}</strong><span>{{r.config.task==='pole'?'立柱':'支架'}} · V{{r.version}} · {{r.config.enabled? (states[runs.find(x=>x.route===r.config.id)?.status]||'待启动'):'已停用'}}</span></button>
 <p class="muted">每路独立保存。修改参数不会影响已启动的任务。</p></aside>
 <section class="panel route-main">
 <p v-if="health?.mqtt_dashboard_online===false" class="muted" role="status">看板未连接 MQTT，暂不能提交启动任务。</p>
 <p v-if="health?.algorithm_node" class="muted" role="status">算法服务：{{health.algorithm_node.online ? (health.algorithm_node.active ? `在线 · ${health.algorithm_node.active} 路运行` : '在线 · 空闲') : (health.algorithm_node.present ? '运行中 · MQTT 未连接' : '未在线')}}</p>
 <p v-if="error" role="alert" class="notice error">{{error}}</p><p v-if="notice" class="notice" role="status">{{notice}}</p>
 <template v-if="form"><div class="bar"><h2>{{form.name||'新建路线'}} <small>{{version?'V'+version:''}} {{dirty?'· 未发布':''}}</small></h2><div class="actions">
 <button :disabled="busy" @click="publish">保存并发布</button>
 <button v-if="active(selected)" class="stop" :disabled="busy||selected.status==='stopping'" @click="stop(selected)">停止分析</button>
 <button v-else class="primary" :disabled="busy||dirty||!version||!form.enabled||health?.algorithm_node?.online===false||health?.mqtt_dashboard_online===false" @click="start">开始分析</button></div></div>
 <div v-if="selected" class="job"><b>{{selected.stop_pending ? '等待节点接收停止指令' : states[selected.status]}} · V{{selected.version}}</b><span>{{selected.note}}</span><span>测量 {{selected.counts.measurement||selected.counts.displacement||0}} 条 · 窗口 {{selected.counts.window||0}} · 报警 {{selected.counts.alarm||0}}</span><span v-if="selected.pending_alarms" role="status">待判 {{selected.pending_alarms}} 条</span>
 <div v-if="selected.baseline_review" class="review" :class="{error:['blocked','disconnected'].includes(selected.baseline_review.phase)}">
 <b>实时基准复核</b> {{selected.baseline_review.detail}}
 <div v-if="selected.review_images" class="review-images">
  <figure v-if="selected.review_images.reference"><img :src="selected.review_images.reference" alt="基准时固定背景原图"><figcaption>基准原图</figcaption></figure>
  <figure v-if="selected.review_images.current"><img :src="selected.review_images.current" alt="当前复核原图"><figcaption>复核原图</figcaption></figure>
 </div></div>
 <RouterLink :to="selected.task==='pole'?'/pole':'/support'">查看分析 →</RouterLink></div>
 <nav class="tabs"><button v-for="(s,i) in tabs" :key="s" :class="{chosen:i===tab}" @click="tab=i">0{{i+1}}　{{s}}</button></nav>
 <fieldset :disabled="busy">
 <div v-if="tab===0">
 <div class="grid"><label>路线编号<input v-model.trim="form.id" :readonly="!!version" placeholder="例如 cam_05"></label><label>显示名称<input v-model.trim="form.name"></label>
 <label>用途<select v-model="form.task" @change="changeTask"><option value="pole">立柱分析</option><option value="marker">支架分析</option></select></label>
 <label>视频类型<select v-model="sourceType" @change="form.url='';form.live_roi=null;preview=null"><option value="file">服务器视频</option><option value="stream">RTSP 摄像头</option></select></label>
 <label v-if="sourceType==='file'" class="wide">选择视频<select v-model="form.url" @change="preview=null"><option disabled value="">选择文件</option><option v-for="f in files" :key="f">{{f}}</option></select></label>
 <template v-else><label v-if="gateways.length">已登记主码流<select :value="form.url" @change="form.url=$event.target.value;form.device_id=gateways.find(g=>g.url===form.url)?.id||'';preview=null"><option value="">手动填写</option><option v-for="g in gateways" :key="g.id" :value="g.url">{{g.id}}</option></select></label><label class="wide">主流地址 · 无凭据网关地址<input v-model.trim="form.url" placeholder="rtsp://主机:端口/路径" @change="preview=null"></label><label>设备号与通道<input v-model.trim="form.device_id"></label></template>
 <label>机位 / 视角<input v-model.trim="form.view"></label><label>源帧率覆盖 (fps)<input type="number" step="any" placeholder="自动读取" v-model.number="form.source_fps" @change="form.source_fps=emptyToNull(form.source_fps)"></label><label class="tick"><input type="checkbox" v-model="form.enabled">启用这条路线</label>
 </div>
 <div v-if="sourceType==='stream'" class="baseline-settings">
  <h3>实时基准 · 固定背景区域</h3>
  <p class="muted">先读取原始首帧，从原图左上角数像素。选择带纹理且不会移动的背景（如独立建筑），避开支架、靶标、树木与天空。区域宽高须为 96–2048 像素。</p>
  <button v-if="!form.live_roi" type="button" @click="chooseBackground">设置固定背景区域</button>
  <div v-else class="grid"><label v-for="(key,i) in ['左上 X','左上 Y','宽度','高度']" :key="key">{{key}} (px)<input type="number" :min="i<2?0:96" :max="i<2?16384:2048" step="1" v-model.number="form.live_roi[i]"></label></div>
  <div v-if="preview?.image" class="baseline-preview"><img :src="preview.image" alt="固定背景设置参考原图"><span v-if="form.live_roi?.every(Number.isInteger)" :style="{left:(form.live_roi[0]/preview.width*100)+'%',top:(form.live_roi[1]/preview.height*100)+'%',width:(form.live_roi[2]/preview.width*100)+'%',height:(form.live_roi[3]/preview.height*100)+'%'}"></span></div>
 </div>
 <p class="muted">本地文件放入 pole_video 或 marker_video 目录后刷新。RTSP 仅填不带凭据的流地址。测试首帧不会建立基准。</p>
 </div>
 <div v-if="tab===1">
 <div class="grid"><label>登记宽度 (px)<input type="number" v-model.number="form.width"></label><label>登记高度 (px)<input type="number" v-model.number="form.height"></label>
 <label v-if="pole">测角模式<select v-model="form.pole.measurement.mode" @change="changeTask"><option value="image_relative">图像相对角</option><option value="world_3d">三维反投影</option></select></label>
 <label class="tick"><input type="checkbox" v-model="form.undistort" :disabled="!pole||form.pole.measurement.mode==='world_3d'" @change="preview=null">整帧去畸变</label></div>
 <template v-if="pole">
 <p class="muted" v-if="form.pole.measurement.mode==='world_3d'">已使用 K、dist 逐点反投影。请确认外参来自现场标定，不能重复去畸变。</p>
 <template v-for="k in form.pole.measurement.mode==='world_3d'?['K','R']:['K']" :key="k"><h3>{{k==='K'?'内参矩阵 K':'旋转矩阵 R'}}</h3><div class="matrix" v-for="(row,i) in form.calibration[k]" :key="i"><input v-for="(_,j) in row" :key="j" :aria-label="k+i+j" type="number" step="any" v-model.number="row[j]" @input="preview=null"></div></template>
 <h3>畸变系数 dist</h3><div class="grid"><label v-for="(_,j) in form.calibration.dist" :key="j">{{['k1','k2','p1','p2','k3'][j]||'dist '+j}}<input type="number" step="any" v-model.number="form.calibration.dist[j]" @input="preview=null"></label></div>
 <template v-if="form.pole.measurement.mode==='world_3d'"><h3>平移向量 t</h3><div class="matrix"><input v-for="(_,i) in form.calibration.t" :key="i" :aria-label="'t'+i" type="number" step="any" v-model.number="form.calibration.t[i]"></div></template>
 </template>
 <template v-else><p class="muted">支架在原始像素坐标中定位，按靶标实际直径计算毫米比例，不做全图去畸变。</p>
 <div class="grid"><label>外圈真实直径 (mm)<input type="number" v-model.number="form.marker.calibration.real_diameter_mm"></label><label>标定帧数上限<input type="number" v-model.number="form.marker.calibration.frames"></label><label>最少标定帧数<input type="number" v-model.number="form.marker.calibration.min_frames"></label></div>
 <div class="bar"><h3>跨与测点映射</h3><button @click="form.spans.push({id:'',low:'',high:'',L_m:null})">＋ 添加跨</button></div>
 <div class="span-row" v-for="(s,i) in form.spans" :key="i"><label>跨编号<input v-model.trim="s.id"></label><label>低侧<input v-model.trim="s.low"></label><label>高侧<input v-model.trim="s.high"></label><label>跨长 (m)<input type="number" step="any" v-model.number="s.L_m"></label><button @click="form.spans.splice(i,1)" :disabled="form.spans.length===1">移除</button></div>
 </template>
 <h3>施工记录</h3><div class="grid"><label>施工温度 (°C)<input type="number" step="any" placeholder="待核实" v-model.number="form.construction_temperature_c" @change="form.construction_temperature_c=emptyToNull(form.construction_temperature_c)"></label><label class="wide">施工时间及依据<input v-model="form.construction_note" placeholder="例如张拉记录、测温位置"></label></div>
 <template v-if="!pole"><div class="grid"><label class="tick"><input type="checkbox" v-model="form.use_construction">采用施工温度作为模型参考</label><label class="tick"><input type="checkbox" v-model="form.force_enabled">启用索力模型估算</label></div>
 <p class="muted">生效参考温度：{{(form.use_construction?form.construction_temperature_c:form.static.design_temperature_c)??'待补'}} °C。初始零点与实时温度另存，示例设计值不代表实测。</p>
 <h3>工程模型</h3><div class="grid"><label>静力模型<select v-model="form.static.model"><option value="elastic_catenary">弹性悬链线</option><option value="shallow_parabola">浅索抛物线</option></select></label><label v-for="(label,k) in staticFields" :key="k">{{label}}<input type="number" step="any" v-model.number="form.static[k]"></label></div></template>
 </div>
 <div v-if="tab===2"><div class="grid"><label>检测置信度<input type="number" min="0" max="1" step="0.01" v-model.number="form.confidence"></label><label v-if="pole" class="tick"><input type="checkbox" v-model="form.pole.filter.enabled">启用滤波</label><label v-else class="tick"><input type="checkbox" v-model="form.marker.localization.ecc.enabled">启用 ECC</label></div>
 <template v-for="[label,obj,keys] in fields" :key="label"><h3>{{label}}</h3><div class="grid"><label v-for="(title,k) in keys" :key="k">{{title}}<input type="number" step="any" v-model.number="obj[k]"></label></div></template></div>
 <template v-if="tab!==2"><div class="actions"><button @click="test" :disabled="!form.url">测试首帧</button><span v-if="preview">{{preview.width}} × {{preview.height}} · {{preview.fps}} fps</span></div>
 <div class="previews" v-if="preview"><figure><img :src="preview.image" alt="原始帧"><figcaption>原始帧</figcaption></figure><figure v-if="preview.corrected"><img :src="preview.corrected" alt="去畸变预览"><figcaption>去畸变预览</figcaption></figure></div></template>
 </fieldset></template></section>
 <section class="panel history"><h2>最近运行</h2><p v-if="health?.database==='postgresql'" role="status" :class="health.online && health.queued===0 ? 'muted' : 'warn'">
 PostgreSQL · {{health.online?'在线':'连接中断，运行列表可能过期'}} · 待补传 {{health.queued ?? '未知'}} 条（含快照和任务状态）
 · 最近自动备份：{{health.last_backup ? new Date(health.last_backup*1000).toLocaleString() : '暂无'}}
 </p><p v-else-if="health" class="muted">受管任务数据库：SQLite</p><div class="table-wrap"><table><thead><tr><th>路线 / 版本</th><th>启动时间</th><th>状态</th><th>测量条数</th><th>报警</th><th>基准</th><th>操作</th></tr></thead><tbody><tr v-for="j in runs" :key="j.id"><td>{{j.route}} · V{{j.version}}</td><td>{{new Date(j.started*1000).toLocaleString()}}</td><td>{{j.stop_pending ? '待节点接收' : states[j.status]}}</td><td>{{j.counts.measurement||j.counts.displacement||0}}</td><td>{{j.counts.alarm||0}}</td><td>{{j.note}}</td><td><button v-if="active(j)" :disabled="busy||j.status==='stopping'" @click="stop(j)">停止分析</button><RouterLink v-else-if="j.counts.alarm" to="/alarms">告警中心</RouterLink></td></tr></tbody></table><p class="muted" v-if="!runs.length && health?.online!==false">尚无运行记录</p></div></section>
</section>
</template>
<style scoped>
.route-editor{display:grid;grid-template-columns:225px minmax(0,1fr);gap:16px;align-items:start;margin-bottom:22px}.route-list,.route-main,.history{min-width:0}.bar,.actions,.job,.tabs{display:flex;align-items:center;flex-wrap:wrap;gap:10px}.bar{justify-content:space-between;margin-bottom:15px}.bar h2{overflow-wrap:anywhere}.route-editor small,.route-choice span{color:var(--muted);font-size:12px;font-weight:400}.route-choice{display:grid;text-align:left;width:100%;gap:5px;padding:12px;margin-bottom:8px;overflow-wrap:anywhere;background:#202125;border:1px solid var(--edge);color:inherit;border-radius:8px}.route-choice.current,.chosen{background:#143446;color:#89ddff;border-color:#25729a}.job{background:#102e34;color:#9cdfce;padding:10px 13px;border-radius:7px;font-size:13px}.job a{margin-left:auto}.tabs{margin:16px 0;border-bottom:1px solid var(--edge);padding-bottom:10px}.grid,.matrix,.span-row,.previews{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(175px,100%),1fr));margin:12px 0 18px}.matrix{grid-template-columns:repeat(3,minmax(0,1fr));margin:6px 0}.span-row{grid-template-columns:repeat(4,minmax(0,1fr)) auto;align-items:end}.wide{grid-column:span 2}fieldset{margin:0;padding:0;border:none;min-width:0}.route-editor label{display:grid;gap:6px;font-size:13px;color:#b6c5cf;min-width:0}.route-editor .tick{display:flex;align-items:center;gap:7px}.route-editor input:not([type=checkbox]),.route-editor select{width:100%;min-width:0;padding:9px;background:#111217;color:#f4f7fa;border:1px solid #353842;border-radius:6px}.route-editor input[readonly]{color:var(--muted)}.route-editor :disabled{opacity:.55;cursor:not-allowed}.route-editor h3{font-size:14px;margin:16px 0 6px}.previews figure{margin:0}.previews img{width:100%;border-radius:7px}.route-editor .muted,figcaption{font-size:13px;margin:10px 0}.actions{margin-top:8px}.history{grid-column:1/-1}.stop{color:#ff9985}.route-editor button:not(.route-choice):not(.primary){border-radius:6px;border:1px solid #3d4852;background:#222731;color:#c8e1f0;padding:7px 12px}.route-editor button.chosen:not(.route-choice){color:#79d9ff;background:#13384d;border-color:#267396}@media(max-width:1000px){.route-editor{grid-template-columns:minmax(0,1fr)}.route-list{display:flex;flex-wrap:wrap;gap:8px}.route-list>.bar,.route-list>p{width:100%;margin:0}.route-choice{width:auto;flex:1 0 135px}}@media(max-width:850px){.wide{grid-column:1/-1}.span-row{grid-template-columns:1fr 1fr}}
.baseline-settings{margin-top:16px}.baseline-preview{position:relative;width:fit-content;max-width:100%;overflow:hidden;margin:10px 0}.baseline-preview img{display:block;max-width:100%}.baseline-preview span{position:absolute;outline:2px solid #4ef0a2;outline-offset:-2px;pointer-events:none}.review{flex-basis:100%}.review-images{display:flex;gap:12px;flex-wrap:wrap}.review-images figure{margin:8px 0}.review-images img{max-width:min(360px,100%);display:block}
</style>
