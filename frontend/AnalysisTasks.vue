<script setup>
import {ref, computed, nextTick, onMounted, onBeforeUnmount} from 'vue';
import {useRoute} from 'vue-router';
import {randomId, isFile, taskLabels} from './management.js';
const props=defineProps({api:Function,post:Function});
const route=useRoute();
const routes=ref([]), runs=ref([]), current=ref(''), filter=ref(''), pending=ref([]);
const busy=ref(false), notice=ref(''), error=ref('');
const states={starting:'启动中',running:'分析中',stopping:'正在收尾',failed:'失败',stopped:'已停止',completed:'已完成'};
const health=ref(null),details=ref(null);
const active=r=>r && ['starting','running','stopping'].includes(r.status);
const task=ref(''), taskName=ref(''), saved=ref([]), checked=ref([]), inspected=ref('');
const matchesTask=r=>r.config.task===task.value;
function blockedReason(r){
 if(!r.config.enabled)return '数据源已停用';
 if(pending.value.includes(r.config.name))return '基础参数待核对';
 if(r.calibration_error)return r.calibration_error;
 return '';
}
const eligible=r=>!blockedReason(r);
const options=computed(()=>routes.value.filter(r=>matchesTask(r) && eligible(r) &&
 (!filter.value || (filter.value==='file')===isFile(r.config))));
function resetSelection(){inspected.value='';current.value='';taskName.value='';notice.value=error.value=''}
const item=computed(()=>options.value.find(r=>r.config.id===current.value));
const form=computed(()=>item.value?.config);
const existing=computed(()=>saved.value.find(t=>t.route===current.value));
const selected=computed(()=>runs.value.find(r=>r.id===inspected.value));
const currentActive=computed(()=>runs.value.some(r=>r.route===current.value&&active(r)));
const timingHint='首帧开始分析至末帧分析结束，含支架频谱尾窗计算，不含模型预热和回放转码。历史任务未计时，重跑后显示。';
function elapsed(job){
 if(!job || job.status!=='completed' || job.files_pending)return '—';
 const seconds=job.analysis_elapsed_s;
 if(!Number.isFinite(seconds))return job.is_file||job.usable?'未记录':'—';
 if(seconds<0.1)return '<0.1 秒';
 const tenths=Math.round(seconds*10);
 const h=Math.floor(tenths/36000),m=Math.floor(tenths/600)%60;
 return `${h?h+' 小时 ':''}${h||m?m+' 分 ':''}${(tenths%600/10).toFixed(1)} 秒`;
}
function viewOf(job,initial=false,pin=false){
 return {path:job.task==='pole'?'/pole':'/support',query:{source:job.route,view:initial?'init':undefined,run:pin?job.id:undefined}};
}
const offline=computed(()=>health.value?.online===false);
const plans=computed(()=>saved.value.map(t=>{
 const source=routes.value.find(r=>r.config.id===t.route);
 const run=runs.value.find(r=>r.route===t.route&&active(r));
 const file=source&&isFile(source.config);
 const latest=run||(file?health.value?.file_runs?.find(r=>r.route===t.route&&r.task===t.task)
  :runs.value.find(r=>r.route===t.route&&!r.files_pending));
 const finished=!!(file&&latest?.usable);
 const retry=latest?.retry_status;
 const retryNote=retry?`重跑${retry==='completed'?'未产生测量数据':states[retry]}，保留上次结果`:'';
 const reason=!source?'数据源已移除':source.config.task!==t.task?'类型已变更，请移除任务后重建':blockedReason(source);
 return {...t,source,run,latest,finished,retryNote,reason,title:t.name||source?.config.name||t.route,
  canInitialize:!reason&&(!run||(run.task===t.task&&run.status!=='stopping')),
  canStart:!run&&!reason,canStop:!!run&&run.task===t.task&&run.status!=='stopping'};
}));
const waiting=computed(()=>plans.value.filter(p=>!p.finished));
const missingBaseline=ref(new Set());
const picked=computed(()=>plans.value.filter(p=>checked.value.includes(p.id)));
const allChecked=computed(()=>plans.value.length>0 && picked.value.length===plans.value.length);
function toggleAll(){checked.value=allChecked.value?[]:plans.value.map(p=>p.id)}
function inspect(id){
 inspected.value=inspected.value===id?'':id;
 if(inspected.value)nextTick(()=>details.value?.scrollIntoView({block:'nearest'}));
}

const modelStates={loading:'加载中',warming:'预热中',ready:'已就绪',busy:'分析中',error:'异常，等待重启'};
const unavailable=computed(()=>!health.value || health.value.online===false || health.value.algorithm_node?.online===false);
const name=id=>routes.value.find(r=>r.config.id===id)?.config.name || id;
let timer,sequence=0,ready=false;
async function work(fn){if(busy.value)return;busy.value=true;error.value='';notice.value='';try{await fn()}catch(e){error.value=e.message}finally{busy.value=false}}

async function sync(){
 const request=++sequence;
 const data=await props.api('/api/routes/status');
 if(request!==sequence)return;
 health.value=data;
 if(data.online!==false)runs.value=data.runs;
}
async function loadPlans(){
 const data=await props.api('/api/routes/list');
 if(!Array.isArray(data.tasks))throw new Error('请重启看板服务，再刷新页面以加载任务列表。');
 routes.value=data.routes;pending.value=data.pending||[];saved.value=data.tasks;ready=true;
 checked.value=checked.value.filter(id=>saved.value.some(t=>t.id===id));
 if(current.value&&!item.value)resetSelection();
}
function refreshPlans(){work(async()=>{await loadPlans();await sync()})}
onMounted(()=>{
 work(async()=>{
  await loadPlans();
  const source=routes.value.find(r=>r.config.id===route.query.source);
  if(source){
   task.value=source.config.task;
   filter.value=isFile(source.config)?'file':'stream';
   if(eligible(source))current.value=source.config.id;
   else error.value=blockedReason(source);
  }
  await sync();
 });
 timer=setInterval(()=>{if(ready&&!busy.value)sync().catch(e=>error.value=e.message)},2500);
});
onBeforeUnmount(()=>{sequence++;clearInterval(timer)});
function saveTask(launch=false){work(async()=>{
 const source=item.value;
 if(!source||existing.value)return;
 const plan=await props.post('/api/routes/save-task',{
  route:source.config.id,task:task.value,version:source.version,name:taskName.value.trim()
 });
 saved.value.push(plan);
 resetSelection();inspected.value='';
 const entry=plans.value.find(p=>p.id===plan.id);
 notice.value=`已保存「${entry.title}」，可继续选择下一个数据源。`;
 if(launch)await execute([entry],true);
})}
function removeTask(p){
 if(!confirm(`移除已保存任务「${p.title}」？不会删除数据源、分析结果和告警。`))return;
 work(async()=>{
  await props.post('/api/routes/remove-task',{id:p.id,route:p.route});
  saved.value=saved.value.filter(t=>t.id!==p.id);
  checked.value=checked.value.filter(id=>id!==p.id);
  if(selected.value?.route===p.route)inspected.value='';
  notice.value='已移除任务，数据源和历史运行已保留。';
 });
}
function runPlans(rows,starting){work(()=>execute(rows,starting))}
function initializePlans(rows){
 const targets=rows.filter(p=>p.canInitialize);
 if(!targets.length||busy.value)return;
 const unset=targets.filter(p=>!p.source.config.expected_count);
 if(unset.length){error.value=`请先在数据源设置预期目标数量：${unset.map(p=>p.title).join('、')}`;return;}
 const scope=rows.length===1?`「${targets[0].title}」`:`全部可用任务（${targets.length} 项，跳过 ${rows.length-targets.length} 项）`;
 if(!confirm(`确认初始化${scope}的底库并重启分析？\n将先停止其中正在运行的 ${targets.filter(p=>p.run).length} 项任务，再以当前画面或视频起点建立新零点。请确认机位、标定和结构状态正确。分析收尾时校验并保存新底库，旧底库保留。同一视频重跑成功后将替换原分析结果和告警。`))return;
 work(()=>execute(rows,true,true));
}
async function execute(rows,starting,initialize=false){
 const targets=rows.filter(p=>initialize?p.canInitialize:starting?p.canStart:p.canStop);
 if(!targets.length)return;
 const items=targets.map(p=>starting?{id:p.id,version:p.source.version,request:randomId(),
  ...(initialize?{run:p.run?.id??null}:{})}:{id:p.id,run:p.run.id});
 const label=id=>targets.find(p=>p.id===id)?.title||'任务';
 const action=initialize?'initialize':starting?'start':'stop';
 let inspectAfter=false;
 notice.value=initialize?`正在等待原任务收尾并提交 ${items.length} 项初始化…`:`正在提交 ${items.length} 项任务…`;
 try{
  const report=await props.post(`/api/routes/${action}-tasks`,initialize?{items,confirmed:true}:{items});
  for(const id of report.submitted)missingBaseline.value.delete(id);
  for(const id of report.requires_baseline)missingBaseline.value.add(id);
  const missing=report.requires_baseline.map(label);
  const skipped=rows.length-targets.length+report.skipped.length+missing.length;
  notice.value=`${initialize?'初始化并重启':starting?'启动':'停止'}任务：已提交 ${report.submitted.length} 项，跳过 ${skipped} 项，失败 ${report.failed.length} 项。`;
  const errors=report.failed.map(r=>`${label(r.id)}：${r.error}`);
  if(missing.length)errors.push(`${missing.join('、')}：没有匹配的底库，请核对配置或点击「初始化底库并重启分析」。`);
  error.value=errors.join('；');
  inspectAfter=starting&&rows.length===1&&report.submitted.length>0;
 }catch(e){
  notice.value='';error.value=`${e.message}。部分操作可能已经提交，请先刷新并核对运行状态。`;
 }finally{await sync()}
 if(inspectAfter)inspected.value=runs.value.find(r=>r.route===rows[0].route)?.id||'';
}
function clearAllRuns(){
 if(!confirm('清除所有路线的历史运行数据（包括列表未显示的记录）？测量、告警、处置记录和生成文件将被清除，不可撤销。已保存任务、数据源和已入库基准不会删除。'))return;
 work(async()=>{
  const result=await props.post('/api/routes/clear-all-runs',{confirmed:true});
  await sync();
  notice.value=result.files_pending ? `数据库已清除，仍有 ${result.files_pending} 次运行的文件未清理；关闭占用文件的程序后可重试。`
    : result.cleared ? `已清除 ${result.cleared} 次运行的数据。` : '没有可清除的运行数据。';
 });
}
function clearRun(job){
 if(!confirm(`清除 ${job.name||name(job.route)}（${new Date(job.started*1000).toLocaleString()}）这次运行的测量、告警、处理记录和生成文件？此操作不可撤销，已保存任务、数据源和已入库基准不会删除。`))return;
 work(async()=>{
  const result=await props.post('/api/routes/clear-run',{id:job.id,confirmed:true});
  await sync();
  notice.value=result.files_pending?'数据库结果已清除，部分运行文件暂无法删除，请关闭占用文件的程序后重试。':'本次运行数据已清除，路线配置、源视频和已入库基准已保留。';
 });
}
function stop(job){work(async()=>{await props.post('/api/routes/stop',{id:job.id});await sync();notice.value='已提交停止请求，请在最近运行查看该路收尾状态。'})}
</script>
<template>
<section class="management">
 <section class="panel">
  <div class="bar"><h2>创建分析任务</h2><RouterLink to="/data">管理数据源 →</RouterLink></div>
 <p v-if="health?.algorithm_node" class="muted" role="status">
  算法服务：{{health.algorithm_node.online ? (health.algorithm_node.active ? `在线 · ${health.algorithm_node.active} 路运行` : '在线 · 空闲') : (health.algorithm_node.present ? '运行中 · PostgreSQL 未就绪' : '未在线')}}
  <template v-if="health.algorithm_node.models">
   <span v-for="(state,key) in health.algorithm_node.models" :key="key">
    · {{key==='marker'?'支架':'立柱'}}模型：{{modelStates[state] || '未知'}}
   </span>
  </template>
 </p>
 <p v-if="error" role="alert" class="notice error">{{error}}</p><p v-if="notice" class="notice" role="status">{{notice}}</p>
  <p v-if="pending.length" class="hint warn">{{pending.join('、')}} 的旧参数尚未统一，请前往 <RouterLink to="/settings">参数设置</RouterLink> 核对保存。</p>
  <fieldset :disabled="busy">
   <div class="grid">
    <label>任务类型<select v-model="task" @change="resetSelection"><option value="">请选择任务类型</option><option v-for="(label,key) in taskLabels" :key="key" :value="key">{{label}}</option></select></label>
    <label>来源类型<select v-model="filter" :disabled="!task" @change="resetSelection"><option value="">全部来源</option><option value="stream">摄像头</option><option value="file">视频文件</option></select></label>
    <label class="wide">选择数据源<select v-model="current" :disabled="!options.length" @change="taskName='';inspected='';notice=error=''"><option disabled value="">{{!task?'请先选择任务类型':options.length?'请选择数据源':'暂无匹配的数据源'}}</option><option v-for="r in options" :key="r.config.id" :value="r.config.id">{{r.config.name}}{{filter?'':isFile(r.config)?' · 视频文件':' · 摄像头'}}{{saved.some(t=>t.route===r.config.id)?'（已保存）':''}}</option></select></label>
    <label v-if="form&&!existing" class="wide">任务名称（选填）<input v-model.trim="taskName" maxlength="80" :placeholder="'默认使用 '+form.name"></label>
   </div>
   <div v-if="form" class="bar"><div class="source-path">{{isFile(form)?'视频文件 · '+form.url:'实时摄像头 · '+form.view}} <RouterLink :to="{path:'/data',query:{source:form.id}}">编辑数据源</RouterLink></div>
    <div class="actions" v-if="!existing">
     <button class="primary" :disabled="offline" @click="saveTask()">保存任务</button>
     <button v-if="!currentActive" :disabled="unavailable" @click="saveTask(true)">保存并开始</button>
    </div>
    <span v-else class="success">已保存为「{{existing.name||form.name}}」，可在下方列表操作。</span>
   </div>
   <p v-else-if="task&&!options.length" class="muted">暂无可用于{{taskLabels[task]}}的{{filter==='stream'?'摄像头':filter==='file'?'视频文件':'数据源'}}。请在 <RouterLink to="/data">数据管理</RouterLink> 中添加或启用对应数据源，并核对标定。</p>
  </fieldset>
  <p class="muted">保存任务不会启动分析。每个数据源可保存一个任务，开始时使用最新保存的基础参数和该路标定。</p>
 </section>
 <section class="panel history task-list">
  <div class="bar"><h2>已保存任务 · {{plans.length}} 项</h2><button :disabled="busy" @click="refreshPlans">刷新列表</button></div>
  <template v-if="plans.length">
   <div class="bar">
    <div class="actions">
     <label class="tick"><input type="checkbox" :checked="allChecked" :indeterminate="!!picked.length&&!allChecked" :disabled="busy" @change="toggleAll">全选（已选 {{picked.length}} 项）</label>
     <button :disabled="busy||unavailable||!picked.some(p=>p.canStart)" @click="runPlans(picked,true)">开始所选</button>
     <button class="stop" :disabled="busy||offline||!picked.some(p=>p.canStop)" @click="runPlans(picked,false)">停止所选</button>
    </div>
    <div class="actions">
     <button class="primary" :disabled="busy||unavailable||!waiting.some(p=>p.canStart)" @click="runPlans(waiting,true)">全部开始</button>
     <button class="initialize" :disabled="busy||unavailable||!plans.some(p=>p.canInitialize)" @click="initializePlans(plans)">全部初始化底库并重启分析</button>
     <button class="stop" :disabled="busy||offline||!plans.some(p=>p.canStop)" @click="runPlans(plans,false)">全部停止</button>
    </div>
   </div>
   <p class="muted">「全部开始」只启动有匹配底库的待启动任务。重跑同一视频成功后，将替换原分析结果和告警。缺少底库时，请在对应行初始化，避免重置其他任务的零点。全部操作不受筛选和勾选影响。</p>
   <div class="table-wrap"><table>
    <thead><tr><th>选择</th><th>任务名称</th><th>任务类型</th><th>摄像头 / 视频文件</th><th>当前状态</th><th :title="timingHint">运行用时</th><th>操作</th></tr></thead>
    <tbody><tr v-for="p in plans" :key="p.id" :class="{focused:selected?.route===p.route}">
     <td><input type="checkbox" v-model="checked" :value="p.id" :disabled="busy" :aria-label="'选择任务 '+p.title"></td>
     <td>{{p.title}}</td><td>{{taskLabels[p.task]}}</td>
     <td><RouterLink v-if="p.source" :to="{path:'/data',query:{source:p.route}}">{{p.source.config.name}}</RouterLink><br>
      <small v-if="p.source">{{isFile(p.source.config)?'视频文件':'摄像头'}}{{p.source.config.location?' · '+p.source.config.location:''}}</small></td>
     <td><span :class="{warn:!!p.reason||(!p.run&&missingBaseline.has(p.id)),success:!offline&&!p.reason&&(p.canStop||(p.finished&&!missingBaseline.has(p.id)))}">{{offline?'状态待刷新':p.run?(p.run.task!==p.task?'其他任务运行中':states[p.run.status]):p.reason||(missingBaseline.has(p.id)?'无匹配底库':p.finished?'已完成':'待启动')}}</span>
      <small v-if="p.retryNote" class="warn">{{p.retryNote}}</small></td>
     <td class="elapsed" :title="timingHint">{{p.finished?elapsed(p.latest):'—'}}</td>
     <td><div class="actions">
      <button v-if="p.run" class="stop" :disabled="busy||offline||!p.canStop" @click="runPlans([p],false)">停止分析</button>
      <button v-else :disabled="busy||unavailable||!p.canStart" @click="runPlans([p],true)">{{p.finished?'重启分析':'开始分析'}}</button>
      <button class="initialize" :disabled="busy||unavailable||!p.canInitialize" @click="initializePlans([p])">初始化底库并重启分析</button>
      <template v-if="p.latest&&p.latest.task===p.task">
       <RouterLink :to="viewOf(p.latest,false,p.finished)">实时分析</RouterLink><RouterLink :to="viewOf(p.latest,true,p.finished)">初始画面</RouterLink>
       <button v-if="runs.some(r=>r.id===p.latest.id)" @click="inspect(p.latest.id)">{{inspected===p.latest.id?'收起':'运行详情'}}</button>
      </template>
      <button :disabled="busy||offline||!!p.run" @click="removeTask(p)">移除任务</button>
     </div></td>
    </tr></tbody>
   </table></div>
  </template>
  <p v-else class="muted">尚未保存任务。请在上方选择任务类型和数据源，点击「保存任务」。</p>
 <div v-if="selected" ref="details" class="job"><strong>{{selected.name||name(selected.route)}}</strong><b>{{selected.stop_pending ? '等待节点接收停止指令' : states[selected.status]}}</b><span>{{selected.note}}</span><span>测量 {{selected.counts.measurement||selected.counts.displacement||0}} 条 · 窗口 {{selected.counts.window||0}} · 报警 {{selected.counts.alarm||0}}</span><span v-if="selected.pending_alarms" role="status">待判 {{selected.pending_alarms}} 条</span>
 <div v-if="selected.baseline_review && selected.ended == null" class="review" :class="{error:['blocked','disconnected'].includes(selected.baseline_review.phase)}">
 <b>实时底库状态</b> {{selected.baseline_review.detail}}
 <div v-if="selected.review_images" class="review-images">
  <figure v-if="selected.review_images.reference"><img :src="selected.review_images.reference" alt="历史基准原图"><figcaption>基准原图</figcaption></figure>
  <figure v-if="selected.review_images.current"><img :src="selected.review_images.current" alt="当前复核原图"><figcaption>复核原图</figcaption></figure>
 </div></div>
 <RouterLink :to="viewOf(selected,false,true)">查看本次分析 →</RouterLink></div>
 </section>
 <section class="panel history"><div class="bar"><h2>最近运行</h2><button class="stop" :disabled="busy || !runs.length || health?.online===false || runs.some(active)" @click="clearAllRuns">一键清除所有运行数据</button></div><p class="muted">一键清除包含列表未显示的历史记录。请先停止所有分析并等待收尾和补传完成。不影响已保存任务、数据源和已入库基准。</p><p v-if="health?.database==='postgresql'" role="status" :class="health.online && health.queued===0 ? 'muted' : 'warn'">
 PostgreSQL · {{health.online?'在线':'连接中断，运行列表可能过期'}} · 待补传 {{health.queued ?? '未知'}} 条（含快照和任务状态）
 · 最近自动备份：{{health.last_backup ? new Date(health.last_backup*1000).toLocaleString() : '暂无'}}
 </p><p v-else-if="health" class="muted">受管任务数据库：SQLite</p><div class="table-wrap"><table><thead><tr><th>显示名称</th><th>任务</th><th>启动时间</th><th>状态</th><th :title="timingHint">运行用时</th><th>测量条数</th><th>报警</th><th>基准</th><th>操作</th></tr></thead><tbody><tr v-for="j in runs" :key="j.id"><td>{{j.name||name(j.route)}}</td><td>{{j.task==='pole'?'立柱':'支架'}}</td><td>{{new Date(j.started*1000).toLocaleString()}}</td><td>{{j.stop_pending ? '待节点接收' : states[j.status]}}</td><td class="elapsed" :title="timingHint">{{elapsed(j)}}</td><td>{{j.counts.measurement||j.counts.displacement||0}}</td><td>{{j.counts.alarm||0}}</td><td>{{j.note}}</td><td><div class="actions"><template v-if="!j.files_pending">
 <RouterLink :to="viewOf(j,false,true)">实时分析</RouterLink><RouterLink :to="viewOf(j,true,true)">初始画面</RouterLink>
 <button v-if="active(j)" @click="inspect(j.id)">{{inspected===j.id?'收起':'运行详情'}}</button></template>
 <button v-if="active(j)" :disabled="busy||j.status==='stopping'" @click="stop(j)">停止分析</button><template v-else-if="j.ended != null"><RouterLink v-if="j.counts.alarm" to="/alarms">告警中心</RouterLink> <button :disabled="busy || health?.online===false" @click="clearRun(j)">{{j.files_pending ? '重试清理文件' : '清除本次数据'}}</button></template></div></td></tr></tbody></table><p class="muted" v-if="!runs.length && health?.online!==false">尚无运行记录</p></div></section>
</section>
</template>

<style scoped>
.task-list td {white-space:normal;overflow-wrap:anywhere;min-width:6em;max-width:20em}
.task-list td:first-child {min-width:0;text-align:center}
.task-list .actions {margin-top:0}
.task-list td .actions {min-width:16em;gap:6px}
.task-list button.initialize:not(.route-choice):not(.primary) {color:#ffcc80;border-color:#846337;background:#352b21}
.task-list .focused {background:#143446}
.task-list input[type=checkbox] {accent-color:#44bdf2;cursor:pointer;width:16px;height:16px}
.history td.elapsed {white-space:nowrap;font-variant-numeric:tabular-nums}
</style>
