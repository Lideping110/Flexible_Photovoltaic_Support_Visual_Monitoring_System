<script setup>
import {ref,computed,onMounted} from 'vue';
import {useRoute} from 'vue-router';
import {guardEdits, randomId, isFile, taskLabels} from './management.js';
import {distSizes,example,formatCalibration,parseCalibration} from './calibration.js';
import SourcePreview from './SourcePreview.vue';
import CameraManager from './CameraManager.vue';
const props=defineProps({api:Function,post:Function});
const route=useRoute();
const gateways=ref([]),routes=ref([]),files=ref([]),form=ref(null),version=ref(0),preview=ref(null);
const notice=ref(''),error=ref(''),busy=ref(false),original=ref(''),pending=ref([]);
const template=ref(null),params=ref(null),sourceType=ref('file');
const bulk=ref(null),bulkError=ref(''),bulkNote=ref(''),perSource=ref(false);
const dirty=computed(()=>!!form.value&&(!!bulkError.value||JSON.stringify(form.value)!==original.value));
const currentKey=ref(''), drafts=ref(new Map());
const draftCount=computed(()=>drafts.value.size + (dirty.value && !drafts.value.has(currentKey.value) ? 1 : 0)
 - (!dirty.value && drafts.value.has(currentKey.value) ? 1 : 0));
const clone=d=>JSON.parse(JSON.stringify(d));
const pole=computed(()=>form.value?.task==='pole');
const emptyToNull=v=>v===''?null:v;
async function work(fn){if(busy.value)return;busy.value=true;error.value='';notice.value='';try{await fn()}catch(e){error.value=e.message}finally{busy.value=false}}

const showing=ref(false);
const published=computed(()=>routes.value.find(r=>r.config.id===currentKey.value));
const canPreview=computed(()=>published.value&&published.value.config.url===form.value?.url);
const camera=computed(()=>sourceType.value==='stream');
const world=computed(()=>params.value.pole.measurement.mode==='world_3d');
const sources=computed(()=>routes.value.filter(r=>isFile(r.config)!==camera.value));
const taskLabel=d=>taskLabels[d.task];
const blank=()=>({...clone(template.value),id:(camera.value?'cam':'vid')+randomId().slice(0,20)});
const newKey=()=>camera.value?'@stream':'@file';
onMounted(()=>work(()=>load(route.query.source)));
guardEdits(draftCount,'尚有未保存的数据源草稿，确定离开？');
async function load(id){
 const data=await props.api('/api/routes/list');
 if(!data.parameters)throw new Error('请重启看板服务以加载数据管理。');
 perSource.value=data.per_source_undistort===true;
 routes.value=data.routes;files.value=data.files;template.value=data.template;params.value=data.parameters;
 pending.value=data.pending;gateways.value=data.gateways;
 const item=routes.value.find(r=>r.config.id===id);
 if(item)sourceType.value=isFile(item.config)?'file':'stream';
 select(item || (id===newKey()?null:sources.value[0]),true);
}
function switchType(type){
 if(type===sourceType.value)return;
 stash();sourceType.value=type;select(drafts.value.has(newKey())?null:sources.value[0],true);
}
function stash(){
 if(!form.value)return;
 if(dirty.value)drafts.value.set(currentKey.value,{config:clone(form.value),version:version.value,base:original.value,bulk:bulk.value,bulkError:bulkError.value});
 else drafts.value.delete(currentKey.value);
}
function select(item,force=false){
 showing.value=false;
 if(!force)stash();
 currentKey.value=item?.config.id||newKey();
 const draft=drafts.value.get(currentKey.value);
 const d=clone(draft?.config||item?.config||blank());
 d.calibration={...clone(template.value.calibration),...d.calibration};
 bulk.value=draft?.bulk??null;bulkError.value=draft?.bulkError||'';bulkNote.value='';
 form.value=d;version.value=draft?.version??item?.version??0;preview.value=null;
 original.value=draft?.base??JSON.stringify(d);error.value=notice.value='';
}
function connect(id){
 error.value=notice.value='';
 showing.value=false;
 const url=`rtsp://127.0.0.1:18554/${id}`;
 const gateway=gateways.value.find(g=>g.id===id);
 if(!gateway)gateways.value.push({id,url,name:form.value.name});
 if(!form.value.name)form.value.name=gateway?.name||'';
 form.value.device_id=id;form.value.url=url;preview.value=null;
}
function changeFile(){
 showing.value=false;
 const d=form.value;
 d.width=d.height=null;preview.value=null;
 d.calibration=clone(template.value.calibration);resetBulk();
 if(!d.name)d.name=d.url.split('/').pop().replace(/\.[^.]+$/,'');
}
function resetBulk(){
 bulk.value=null;bulkError.value=bulkNote.value='';
 if(preview.value)delete preview.value.corrected;
}
function fillCalibration(text){
 resetBulk();bulk.value=text;
 if(!text.trim())return;
 try{
  const parsed=parseCalibration(text);
  Object.assign(form.value.calibration,parsed);
  const fields=[parsed.K&&'内参矩阵 K（3 × 3）',parsed.dist&&`${parsed.dist.length} 个畸变系数`].filter(Boolean);
  bulkNote.value=`已填入${fields.join('和')}，请核对下方数值。`;
 }catch(e){bulkError.value=e.message}
}
function changeDist(size){
 const dist=form.value.calibration.dist;
 form.value.calibration.dist=Array.from({length:Number(size)},(_,i)=>dist[i]??null);
 resetBulk();
}
function test(){work(async()=>{
 preview.value=null;
 const d=form.value;
 const undistort=pole.value&&!world.value&&d.undistort;
 if(pole.value&&(world.value||undistort)&&bulkError.value)throw new Error(bulkError.value);
 const p=await props.post('/api/routes/test',{config:{...d,undistort,pole:params.value.pole}});
 preview.value=p;
 if(!d.width&&!d.height){d.width=p.width;d.height=p.height}
 notice.value='首帧读取成功，请核对画面和标定尺寸。';
})}
async function saveDraft(key,draft){
 const {config,version}=draft;
 if(!config.name.trim())throw new Error('请填写显示名称');
 if(!config.url)throw new Error('请选择视频文件或先登记摄像头连接');
 if(pending.value.includes(routes.value.find(r=>r.config.id===key)?.config.name))throw new Error('请先在参数设置核对并保存统一基础参数');
 if(config.task==='pole'){
  if(!perSource.value)throw new Error('请重启看板服务并刷新页面，以使用逐路去畸变开关。');
  if(world.value||config.undistort){
   if(draft.bulkError)throw new Error(draft.bulkError);
   if([...config.calibration.K.flat(),...config.calibration.dist].some(v=>!Number.isFinite(v)))throw new Error('请填写完整的内参矩阵 K 和畸变系数 dist');
  }
 }
 await props.post('/api/routes/publish',{config,version});
 drafts.value.delete(key);
}
function publish(all=false){work(async()=>{
 stash();const failures=[];let saved=0,key=currentKey.value;
 for(const [id,draft] of drafts.value){
  if(!all && id!==key)continue;
  try{await saveDraft(id,draft);saved++;if(key===id)key=draft.config.id}
  catch(e){failures.push(`${draft.config.name||'未命名'}：${e.message}`)}
 }
 if(saved){await load(key);notice.value=`已保存 ${saved} 路数据源，前往算法分析创建任务。`}
 error.value=failures.join('；');
})}
function archive(){
 const d=form.value;
 if(!confirm(`移除「${d.name}」？关联的已保存任务将一并移除，源文件、历史运行和告警保留。摄像头连接可在添加摄像头时再次使用或单独删除。`))return;
 work(async()=>{
  await props.post('/api/routes/archive',{id:d.id,version:version.value});
  drafts.value.delete(currentKey.value);await load();notice.value='数据源已移除。';
 });
}
</script>
<template>
<section class="management split">
 <aside class="panel route-list">
  <div class="bar"><h2>数据源</h2></div>
  <div class="filters">
   <button :class="{chosen:camera}" :disabled="busy||!template" @click="switchType('stream')">摄像头</button>
   <button :class="{chosen:!camera}" :disabled="busy||!template" @click="switchType('file')">视频文件</button>
  </div>
  <button v-for="r in sources" :key="r.config.id" class="route-choice" :class="{current:currentKey===r.config.id}" :disabled="busy" @click="select(r)">
   <strong>{{r.config.name}}</strong><span>{{taskLabel(r.config)}} · {{!r.config.enabled?'已停用':r.calibration_error?'待补标定':'已启用'}}{{(currentKey===r.config.id?dirty:drafts.has(r.config.id))?' · 有草稿':''}}</span>
  </button>
  <button class="primary" :disabled="busy||!template" @click="select(null)">＋ {{drafts.has(newKey())?'继续添加':'添加'}}{{camera?'摄像头':'视频文件'}}</button>
  <p class="muted">切换数据源会保留草稿。下方按钮会发布所有已修改的摄像头和视频文件配置，不会启动分析。</p>
  <button :disabled="busy||!draftCount" @click="publish(true)">一键保存并发布{{draftCount?'（'+draftCount+'）':''}}</button>
 </aside>
 <section class="panel route-main">
  <p v-if="error" role="alert" class="notice error">{{error}}</p><p v-if="notice" role="status" class="success">{{notice}}</p>
  <template v-if="form">
   <div class="bar"><h2>{{version?form.name:camera?'添加摄像头':'添加视频文件'}} <small v-if="dirty">· 未保存</small></h2>
    <div class="actions">
     <button v-if="version" :disabled="busy||!canPreview" :aria-expanded="showing" @click="showing=!showing">{{showing?'关闭预览':'实时预览'}}</button>
     <RouterLink v-if="version&&!dirty&&form.enabled" :to="{path:'/analysis',query:{source:form.id}}">创建分析任务 →</RouterLink>
     <button v-if="version" class="stop" :disabled="busy" @click="archive">移除数据源</button>
     <button class="primary" :disabled="busy||!dirty" @click="publish()">保存数据源</button>
    </div>
   </div>
   <SourcePreview v-if="showing&&canPreview" :source="published" :api="props.api"/>
   <p v-if="!canPreview&&form.url" class="muted">保存数据源后可实时预览；保存前可先测试首帧。</p>
   <fieldset :disabled="busy">
    <div class="grid">
     <label class="wide">显示名称<input v-model.trim="form.name" required maxlength="160" placeholder="例如 1号方阵01号相机 或 marker_cam_01"></label>
     <label class="wide">监测位置（选填，将随告警发送）<input v-model.trim="form.location" maxlength="160" placeholder="例如 北区 2 号方阵第 3 排"></label>
     <label>分析任务<select v-model="form.task" @change="form.expected_count=null;resetBulk();preview=null;error=notice=''"><option value="pole">立柱分析</option><option value="marker">支架分析</option></select></label>
     <label>预期{{pole?'立柱':'靶标'}}数量<input type="number" :min="pole?1:2" :step="pole?1:2" max="512" v-model.number="form.expected_count" @change="form.expected_count=emptyToNull(form.expected_count)" placeholder="新建底库必填"></label>
     <label class="tick"><input type="checkbox" v-model="form.enabled">启用此数据源</label>
     <small class="wide muted">按当前画面实际目标数填写，留空仅可复用已有基准。<span v-if="!pole">每跨两个，按画面从左至右编号，须与跨映射和高低侧一致。</span></small>
    </div>
    <CameraManager v-if="camera" :key="form.id" :api="api" :post="post" :busy="busy" :form="form" :gateways="gateways" :routes="routes" @connected="connect" @removed="id=>gateways=gateways.filter(g=>g.id!==id)" @working="value=>busy=value" />
    <template v-else>
     <label>选择视频文件<select v-model="form.url" @change="changeFile"><option disabled value="">请选择服务器上的视频</option><option v-for="f in files" :key="f" :value="f">{{f}}</option></select></label>
     <p class="muted">将视频放入 pole_video 或 marker_video 目录后刷新。更换文件后请重新核实标定。</p>
    </template>
    <div class="grid">
     <label v-if="camera">机位 / 视角<input v-model.trim="form.view"></label>
     <label>源帧率覆盖 (fps)<input type="number" step="any" placeholder="自动读取" v-model.number="form.source_fps" @change="form.source_fps=emptyToNull(form.source_fps)"></label>
     <label>画面宽度 (px)<input type="number" v-model.number="form.width" placeholder="自动读取" @change="form.width=emptyToNull(form.width)"></label>
     <label>画面高度 (px)<input type="number" v-model.number="form.height" placeholder="自动读取" @change="form.height=emptyToNull(form.height)"></label>
    </div>
 <div class="actions"><button @click="test" :disabled="!form.url">测试首帧</button><span v-if="preview">{{preview.width}} × {{preview.height}} · {{preview.fps}} fps</span></div>
    <div class="previews" v-if="preview">
     <figure><img :src="preview.image" alt="原始帧"><figcaption>原始帧</figcaption></figure>
     <figure v-if="preview.corrected"><img :src="preview.corrected" alt="去畸变预览"><figcaption>去畸变预览</figcaption></figure>
    </div>
    <div v-if="pole" class="section">
     <div class="bar">
      <h2>立柱标定 · 仅此数据源</h2>
     </div>
     <p v-if="!perSource" class="warn" role="alert">请重启看板服务并刷新页面，加载逐路去畸变开关后再保存。</p>
     <div class="grid">
      <label>是否去畸变（整帧）
       <select v-model="form.undistort" :disabled="world || !perSource" aria-describedby="pole-undistort-help"
        @change="preview=null;error=notice=''">
        <option :value="false">关闭 · 使用原始帧</option>
        <option :value="true">开启 · 使用标定参数校正</option>
       </select>
      </label>
     </div>
     <p id="pole-undistort-help" class="muted">{{world
      ? '三维反投影不做整帧去畸变，但仍需 K、dist 和现场外参 R、t 做点级计算。'
      : form.undistort
       ? '使用此数据源的内参 K 和畸变系数 dist 校正画面。请使用与当前机位、分辨率匹配的标定数据。'
       : '分析使用原始帧。即使已填写内参 K 和畸变系数 dist，也不会用于去畸变；参数会保留，重新开启时可继续使用。'}}</p>
     <p class="muted">此选项只影响当前数据源，保存后在下次启动分析时生效。可同时粘贴 K 和 dist，也可只粘贴一组。</p>
     <label>批量输入内参和畸变系数
      <textarea class="calibration-input" rows="5" :placeholder="example" spellcheck="false" autocomplete="off"
       :aria-invalid="!!bulkError" :value="bulk??formatCalibration(form.calibration)" @input="fillCalibration($event.target.value)"></textarea>
     </label>
     <div class="actions">
      <button type="button" v-if="bulk!==null" @click="resetBulk">按下方数值回填</button>
      <span v-if="bulkError" class="error" role="alert">{{bulkError}} 本次输入未应用。</span>
      <span v-else-if="bulkNote" role="status" class="success">{{bulkNote}}</span>
      <span v-else class="muted">K 为 3 × 3 矩阵，dist 支持 4、5、8、12、14 项。清空输入框不会删除下方数值。</span>
     </div>
     <template v-for="k in world?['K','R']:['K']" :key="k"><h3>{{k==='K'?'内参矩阵 K':'旋转矩阵 R'}}</h3><div class="matrix" v-for="(row,i) in form.calibration[k]" :key="i"><input v-for="(_,j) in row" :key="j" :aria-label="k+i+j" type="number" step="any" v-model.number="row[j]" @input="k==='K'&&resetBulk()"></div></template>
     <label>畸变系数个数<select :value="form.calibration.dist.length" @change="changeDist($event.target.value)"><option v-for="n in distSizes" :key="n">{{n}}</option></select></label>
     <h3>畸变系数 dist</h3><div class="grid"><label v-for="(_,j) in form.calibration.dist" :key="j">{{['k1','k2','p1','p2','k3','k4','k5','k6','s1','s2','s3','s4','τx','τy'][j]}}<input type="number" step="any" v-model.number="form.calibration.dist[j]" @input="resetBulk"></label></div>
     <template v-if="world"><h3>平移向量 t</h3><div class="matrix"><input v-for="(_,i) in form.calibration.t" :key="i" :aria-label="'t'+i" type="number" step="any" v-model.number="form.calibration.t[i]"></div></template>
    </div>
    <p v-else class="muted">支架分析使用统一的靶标直径、频谱窗口和报警阈值，不需要填写立柱标定。</p>
   </fieldset>
  </template>
 </section>
</section>
</template>
