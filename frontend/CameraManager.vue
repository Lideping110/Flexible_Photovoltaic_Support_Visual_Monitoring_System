<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue';
const props = defineProps({ api: Function, post: Function });
const emit = defineEmits(['changed']);
const inventory = ref(null), draft = ref(null), busy = ref(false), error = ref(''), notice = ref('');
let timer, generation = 0;
async function refresh() {
  if (busy.value) return;
  const seq = ++generation;
  try {
    const result = await props.api('/api/routes/cameras');
    if (seq === generation) inventory.value = result;
  } catch (e) { if (seq === generation) error.value = e.message; }
}
function edit(device) {
  error.value = notice.value = '';
  draft.value = { action: device ? 'edit' : 'add', id: device?.id || '', main: '', sub: '',
    removeSub: false, revision: inventory.value.revision };
}
async function save(data) {
  if (busy.value) return;
  if (data.action === 'delete' && !confirm(`确定删除 ${data.id}？网关会重启，所有预览将短暂中断。`)) return;
  busy.value = true; generation++; error.value = notice.value = '';
  try {
    inventory.value = await props.post('/api/routes/camera-change', data);
    draft.value = null;
    notice.value = data.action === 'delete' ? '设备已删除' : '已保存。请等待主码流就绪，再到总览检查画面。';
    emit('changed');
  } catch (e) { error.value = e.message; }
  finally { busy.value = false; }
}
onMounted(() => { refresh(); timer = setInterval(refresh, 5000); });
onBeforeUnmount(() => { generation++; clearInterval(timer); });
</script>
<template>
  <section class="panel cameras">
    <div class="row"><h2>摄像头管理</h2><button v-if="inventory && !inventory.read_only && !draft" class="primary" :disabled="busy" @click="edit(null)">添加摄像头</button></div>
    <p class="muted">仅限服务器本机管理。地址由当前 Windows 账户加密保存，不会回显。变更将重启网关，请先停止分析。</p>
    <p v-if="inventory?.error" class="error">{{inventory.error}}</p>
    <p v-if="error" class="error" role="alert">{{error}}</p><p v-if="notice" role="status">{{notice}}</p>
    <div v-for="d in inventory?.devices" :key="d.id" class="device row">
      <strong>{{d.id}}</strong><span :class="d.online ? 'up' : 'muted'">{{d.online == null ? '检测中' : d.online ? '主流就绪' : '主流离线'}}</span>
      <span class="muted">{{d.sub ? '子码流按需开启' : '仅主码流'}}</span>
      <button v-if="!inventory.read_only" class="plain" :disabled="busy || !!draft" @click="edit(d)">修改</button>
      <button v-if="!inventory.read_only" class="plain" :disabled="busy || !!draft" @click="save({action:'delete',id:d.id,revision:inventory.revision})">删除</button>
    </div>
    <form v-if="draft" @submit.prevent="save(draft)" autocomplete="off">
      <label>设备号<input required v-model.trim="draft.id" :readonly="draft.action==='edit'" placeholder="例如 cam64" pattern="[a-z][a-z0-9]{0,31}"></label>
      <label>主码流地址<input type="password" v-model="draft.main" :required="draft.action==='add'" autocomplete="new-password" :placeholder="draft.action==='add' ? 'rtsp://账号:密码@局域网IP:端口/路径' : '留空保留原地址'"></label>
      <label>子码流地址（选填）<input type="password" v-model="draft.sub" autocomplete="new-password" :disabled="draft.removeSub" placeholder="同一设备，留空保留原配置"></label>
      <label v-if="draft.action==='edit'"><input type="checkbox" v-model="draft.removeSub"> 移除子码流</label>
      <p class="muted">如果更换了物理设备或视角，请使用新设备号并重新标定。</p>
      <div class="row"><button class="primary" :disabled="busy">{{busy ? '正在应用…' : '保存并应用'}}</button><button type="button" class="plain" :disabled="busy" @click="draft=null">取消</button></div>
    </form>
  </section>
</template>
<style scoped>
.cameras{margin-bottom:20px}.row,form{display:flex;align-items:center;flex-wrap:wrap;gap:12px}.cameras h2,.device strong{margin:0 auto 0 0}.device,form{border-top:1px solid var(--edge);padding:12px 0}.cameras p,.device,label{font-size:13px}.cameras p{margin:10px 0}.up{color:#83debc}form{align-items:flex-end}form p{width:100%}label{flex:1 1 210px}input:not([type=checkbox]){display:block;margin-top:6px;padding:10px;width:100%;background:#111217;border:1px solid #353842;border-radius:6px;color:inherit}
</style>
