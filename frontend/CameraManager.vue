<script setup>
import {ref, computed, onMounted, onBeforeUnmount} from 'vue';
const props=defineProps({api:Function,post:Function,form:Object,gateways:Array,routes:Array,busy:Boolean});
const emit=defineEmits(['connected','removed','working']);
const inventory=ref(null), error=ref(''), message=ref(''), editing=ref(false);
const hidden=ref(false);
const main=ref(''), sub=ref(''), removeSub=ref(false), revision=ref('');
const device=computed(()=>inventory.value?.devices.find(d=>d.id===props.form.device_id));
const available=computed(()=>props.gateways.filter(g=>!props.routes.some(r=>r.config.url===g.url)));
const newConnection=computed(()=>!props.form.url);
let timer,seq=0;
async function refresh(){
 if(props.busy)return;
 const n=++seq;
 try{
  const data=await props.api('/api/routes/cameras');
  if(n===seq)inventory.value=data;
 }catch(e){if(n===seq)error.value=e.message}
}
onMounted(()=>{refresh();timer=setInterval(refresh,5000)});
onBeforeUnmount(()=>{seq++;clearInterval(timer)});
function edit(){editing.value=true;revision.value=inventory.value.revision;error.value=message.value=''}
function reset(){hidden.value=false;main.value=sub.value='';removeSub.value=editing.value=false}
async function change(action,id){
 if(props.busy)return;
 if(action==='delete'&&!confirm('删除这条未关联的摄像头连接？网关预览将短暂中断。'))return;
 if(action!=='delete'&&!props.form.name.trim()){error.value='请先填写显示名称';return}
 emit('working',true);seq++;error.value=message.value='';
 try{
  const data={action,id,revision:action==='edit'?revision.value:inventory.value.revision};
  if(action!=='delete')Object.assign(data,{name:props.form.name,main:main.value,sub:sub.value,removeSub:removeSub.value});
  inventory.value=await props.post('/api/routes/camera-change',data);
  reset();
  if(action==='delete'){emit('removed',id);message.value='连接已删除。'}
  else{
   emit('connected',id);
   message.value='连接已登记。';
  }
 }catch(e){error.value=e.message}
 finally{emit('working',false)}
}
</script>
<template>
 <div class="section">
  <div class="bar"><h2>摄像头连接</h2>
   <template v-if="device">
    <span :class="device.online?'success':'muted'">{{device.online==null?'检测中':device.online?'主码流就绪':'主码流离线'}} · {{device.sub?'含子码流':'仅主码流'}}</span>
    <button v-if="!inventory.read_only&&!editing" @click="edit">修改连接</button>
   </template>
   <span v-else-if="!newConnection" class="muted">已登记的实时视频源</span>
  </div>
  <p v-if="inventory?.error||error" role="alert" class="error">{{error||inventory.error}}</p>
  <p v-if="device?.online===false" role="alert" class="error">
   {{device.reason || '已登记连接，但网关还没有收到主码流。请核对 RTSP 地址、账号和通道。'}}
   可点“修改连接”，无需重复添加。暂时无法取流时，可取消勾选“启用此数据源”后保存。
  </p>
  <p v-else-if="device && device.online==null" role="status" class="muted">正在连接相机，状态会自动刷新。主码流就绪后请点击“测试首帧”。</p>
  <p v-else-if="message" role="status" class="success">{{message}}{{device?.online?'请测试首帧，核对标定，再保存数据源。':''}}</p>
  <template v-if="newConnection && available.length">
   <p class="muted">已登记、尚未关联数据源的主码流</p>
   <div class="actions" v-for="g in available" :key="g.id">
    <span>{{g.name||g.id}}</span><button @click="reset();emit('connected',g.id)">使用此连接</button>
    <button v-if="inventory&&!inventory.read_only" class="stop" @click="change('delete',g.id)">删除连接</button>
   </div>
  </template>
  <template v-if="(newConnection||editing)&&inventory&&!inventory.read_only">
   <p class="muted">仅在服务器本机维护连接。输入的地址可能含账号密码，投屏时请先隐藏。保存后加密存储，不回显原地址。更改连接前请停止所有分析，网关预览会短暂中断。</p>
   <button type="button" :aria-pressed="hidden" @click="hidden=!hidden">{{hidden?'显示码流地址':'隐藏码流地址'}}</button>
   <div class="grid">
    <label>主码流地址<input :type="hidden?'password':'text'" autocomplete="off" autocapitalize="none" spellcheck="false" v-model.trim="main" :placeholder="editing?'留空保留原地址':'rtsp://账号:密码@局域网IP:端口/路径'"></label>
    <label>子码流地址（选填）<input :type="hidden?'password':'text'" autocomplete="off" autocapitalize="none" spellcheck="false" v-model.trim="sub" :disabled="removeSub" placeholder="同一摄像头的子码流"></label>
    <label v-if="editing" class="tick"><input type="checkbox" v-model="removeSub">移除子码流</label>
   </div>
   <div class="actions">
    <button :disabled="newConnection&&!main" @click="change(editing?'edit':'add',editing?form.device_id:form.id)">{{editing?'保存连接修改':'登记摄像头连接'}}</button>
    <button v-if="editing" @click="reset">取消</button>
   </div>
  </template>
 </div>
</template>
