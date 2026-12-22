<script setup>
import { computed, ref } from 'vue';
import sampleImage from './dingtalk-sample.jpg';
const props = defineProps({ api: Function, post: Function });
const state = ref(null), mode = ref('off');
const group = ref(''), robot = ref(''), newGroup = ref(''), name = ref(''), webhook = ref(''), secret = ref('');
const imageOrigin = ref('');
const busy = ref(false), error = ref(''), message = ref('');
const groups = computed(() => [...new Set((state.value?.robots || []).map(r => r.group))]);
const groupRobots = computed(() => (state.value?.robots || []).filter(r => r.group === group.value));
const selected = computed(() => groupRobots.value.find(r => r.id === robot.value));
const adding = computed(() => group.value === '+new' || robot.value === '+new');
function resetNew() { newGroup.value = name.value = webhook.value = secret.value = ''; }
function changeGroup() {
  robot.value = group.value === '+new' ? '+new' : (groupRobots.value[0]?.id || '');
  resetNew();
}
function adopt(value) {
  state.value = value;
  mode.value = value.mode;
  const active = value.robots.find(r => r.id === value.robot_id);
  group.value = active?.group || groups.value[0] || '+new';
  changeGroup();
  if (active) robot.value = active.id;
  imageOrigin.value = value.image_origin || '';
}
async function run(fn) {
  if (busy.value) return;
  busy.value = true;
  error.value = message.value = '';
  try { await fn(); } catch (e) { error.value = e.message; }
  finally { busy.value = false; }
}
const read = () => run(async () => adopt(await props.api('/api/routes/notification-settings')));
const save = () => run(async () => {
  if (mode.value === 'off' && !window.confirm('关闭钉钉通知？已登记的群和机器人会保留。')) return;
  const data = {mode: mode.value, revision: state.value.revision};
  if (data.mode === 'ding') {
    data.image_origin = imageOrigin.value;
    if (adding.value) data.new_robot = {group: group.value === '+new' ? newGroup.value : group.value,
      name: name.value, webhook: webhook.value, secret: secret.value};
    else data.robot_id = robot.value;
  }
  adopt(await props.post('/api/routes/notification-save', data));
  message.value = '设置已保存，未发送通知。';
});
const remove = () => run(async () => {
  const target = selected.value;
  if (!target) return;
  const active = target.id === state.value.robot_id;
  if (!window.confirm(`从本系统删除「${target.group} / ${target.name}」及其凭据？${active ? '它是当前发送目标，删除后通知将关闭，不会自动切换。' : ''}`)) return;
  adopt(await props.post('/api/routes/notification-delete', {revision: state.value.revision, robot_id: target.id, confirmed: true}));
  message.value = '机器人已从本系统移除。';
});
const test = () => run(async () => {
  if (!selected.value || selected.value.id !== state.value.robot_id) return;
  if (!window.confirm(`通过「${selected.value.group} / ${selected.value.name}」发送${state.value.image_origin ? '附合成示意图的' : ''}测试消息？请在实际群中核对。`)) return;
  const res = await props.post('/api/routes/notification-test', {revision: state.value.revision, robot_id: selected.value.id, confirmed: true});
  message.value = ({accepted: '钉钉接口已受理，请检查目标群。', rejected: '钉钉拒收，请核对 Webhook、加签和机器人状态。', unknown: '结果未知，请先检查目标群，避免重复试发。'})[res.status];
});
</script>
<template>
  <section class="panel">
    <div class="panel-head"><h2>通知设置</h2><button type="button" :disabled="busy" @click="read">{{ state ? '刷新设置' : '打开设置' }}</button></div>
    <p class="muted">仅服务器本机管理员可设置；目前只支持钉钉群加签 Webhook，不使用扫码登录。</p>
    <form v-if="state" @submit.prevent="save" autocomplete="off">
      <fieldset :disabled="busy">
        <div class="notification-selectors">
          <label>通知方式 <select v-model="mode"><option value="off">关闭</option><option value="ding">钉钉群机器人</option></select></label>
          <template v-if="mode === 'ding'">
            <label>接收群 <select v-model="group" @change="changeGroup">
              <option v-for="g in groups" :key="g" :value="g">{{ g }}</option>
              <option value="+new">增加新群</option>
            </select></label>
            <div v-if="group !== '+new'" class="robot-picker">
              <label>机器人 <select v-model="robot" @change="resetNew">
                <option v-for="r in groupRobots" :key="r.id" :value="r.id">{{ r.name }}</option>
                <option value="+new">增加机器人</option>
              </select></label>
              <button v-if="selected" type="button" aria-label="删除所选机器人" @click="remove">删除</button>
            </div>
          </template>
        </div>
        <template v-if="mode === 'ding'">
          <template v-if="adding">
            <label v-if="group === '+new'">新群别名 <input v-model.trim="newGroup" required maxlength="36"></label>
            <label>机器人名称 <input v-model.trim="name" required maxlength="36"></label>
            <label>机器人 Webhook <input v-model="webhook" type="password" required autocomplete="new-password" maxlength="240"></label>
            <label>加签密钥 <input v-model="secret" type="password" required autocomplete="new-password" maxlength="164"></label>
          </template>
          <small>保存后，在下方审核单条告警时，可手动发送到所选的群和机器人，不会自动推送。</small>
          <label>附图 HTTPS 域名 <input v-model.trim="imageOrigin" type="url" maxlength="262" placeholder="https://images.example.com"></label>
          <small>留空仅发送告警详情，含显示名称、测点、判警时间和超限数据。配置后，群消息中可直接显示一张压缩证据图，不是原图附件。图片地址约 30 分钟有效。试发只使用测试内容。</small>
          <details v-if="state.examples?.length">
            <summary>预览立柱与支架告警格式</summary>
            <p class="muted">{{ state.severity_rule }}</p>
            <div class="ding-examples">
              <div v-for="item of state.examples" :key="item.task" class="ding-preview">
                <strong>{{item.task}} · 模拟示例</strong>
                <p>{{ imageOrigin ? item.image : item.text }}</p>
                <img v-if="imageOrigin" :src="sampleImage" alt="示意图占位，真实告警显示本次证据图" />
              </div>
            </div>
          </details>
        </template>
        <div><button type="submit">保存设置</button> <button v-if="mode === 'ding' && selected?.id === state.robot_id" type="button" @click="test">试发到已保存的群</button></div>
      </fieldset>
    </form>
    <p v-if="message" role="status">{{ message }}</p><p v-if="error" class="error" role="alert">{{ error }}</p>
  </section>
</template>
<style scoped>
.notification-selectors { display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; }
.notification-selectors label { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
.robot-picker { display:flex; align-items:center; gap:6px; min-width:0; max-width:100%; }
.robot-picker label, .robot-picker select { min-width:0; max-width:100%; }
.robot-picker button { flex:none; width:auto; white-space:nowrap; }
fieldset { display:grid; gap:8px; border:0; padding:0; }
summary { cursor:pointer; color:#89ddff; }
.ding-examples { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr)); gap:12px; max-width:58rem; }
.ding-preview p { white-space:pre-line; overflow-wrap:anywhere; font-size:14px; line-height:1.8; }
.ding-preview { margin-top:8px; border:1px solid currentColor; border-radius:8px; padding:14px; min-width:0; }
.ding-preview img { display:block; width:100%; border-radius:6px; margin-bottom:6px; }
input:not([type=checkbox]) { width:min(26rem, 100%); }
</style>
