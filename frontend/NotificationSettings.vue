<script setup>
import { computed, ref } from 'vue';
import sampleImage from './dingtalk-sample.jpg';
const props = defineProps({ api: Function, post: Function });
const state = ref(null), mode = ref('off');
const group = ref(''), robot = ref(''), newGroup = ref(''), name = ref(''), webhook = ref(''), secret = ref('');
const imageOrigin = ref('');
const clientId = ref(''), clientSecret = ref(''), robotCode = ref(''), conversationId = ref(''), userId = ref('');
const recipientType = ref('group'), organization = ref(''), editing = ref(null);
const changingType = computed(() => editing.value && recipientType.value !== editing.value.recipient_type);
const appMode = computed(() => mode.value === 'ding_app');
const attachImage = computed(() => appMode.value || !!imageOrigin.value);
const compatible = computed(() => (state.value?.robots || []).filter(r => (r.mode || 'ding') === mode.value));
const busy = ref(false), error = ref(''), message = ref('');
const groups = computed(() => [...new Set(compatible.value.map(r => r.group))]);
const groupRobots = computed(() => compatible.value.filter(r => r.group === group.value));
const appTargets = computed(() => [...compatible.value].sort((a, b) => (a.organization || '').localeCompare(b.organization || '', 'zh-CN')));
const selected = computed(() => (appMode.value ? compatible.value : groupRobots.value).find(r => r.id === robot.value));
const adding = computed(() => robot.value === '+new' || (!appMode.value && group.value === '+new'));
const appLabel = r => `${r.organization || '未标注组织'} / ${r.recipient_type === 'person' ? '单聊' : '群聊'} · ${r.group} / ${r.name}`;
function resetNew() {
  editing.value = null;
  newGroup.value = name.value = webhook.value = secret.value = '';
  clientId.value = clientSecret.value = robotCode.value = conversationId.value = userId.value = '';
  recipientType.value = 'group';
  organization.value = '';
}
function edit() {
  const target = selected.value;
  if (!target) return;
  resetNew();
  editing.value = target;
  newGroup.value = target.group;
  name.value = target.name;
  organization.value = target.organization || '';
  recipientType.value = target.recipient_type || 'group';
}
function robotForm(groupName) {
  const data = {group: groupName, name: name.value};
  const fields = appMode.value ? {
    organization: organization.value, client_id: clientId.value, client_secret: clientSecret.value,
    robot_code: robotCode.value, recipient_type: recipientType.value,
    ...(recipientType.value === 'person' ? {user_id: userId.value} : {conversation_id: conversationId.value})
  } : {webhook: webhook.value, secret: secret.value};
  for (const [key, value] of Object.entries(fields)) {
    if (!editing.value || value.trim()) data[key] = value;
  }
  return data;
}
function changeMode() {
  group.value = groups.value[0] || '+new';
  changeGroup();
}
function changeGroup() {
  robot.value = appMode.value ? (appTargets.value[0]?.id || '+new')
    : group.value === '+new' ? '+new' : (groupRobots.value[0]?.id || '');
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
  if (editing.value) {
    const id = editing.value.id;
    const kind = mode.value;
    const origin = imageOrigin.value;
    state.value = await props.post('/api/routes/notification-edit', {
      revision: state.value.revision, robot_id: id, robot: robotForm(newGroup.value)
    });
    const updated = state.value.robots.find(r => r.id === id);
    mode.value = kind;
    group.value = updated.group;
    robot.value = id;
    imageOrigin.value = origin;
    resetNew();
    message.value = '接收对象已更新，未发送通知，也未切换当前配置。';
    return;
  }
  if (mode.value === 'off' && !window.confirm('关闭钉钉通知？已登记的群和机器人会保留。')) return;
  const data = {mode: mode.value, revision: state.value.revision};
  if (data.mode !== 'off') {
    if (!appMode.value) data.image_origin = imageOrigin.value;
    if (adding.value) data.new_robot = robotForm(appMode.value || group.value === '+new' ? newGroup.value : group.value);
    else data.robot_id = robot.value;
  }
  adopt(await props.post('/api/routes/notification-save', data));
  message.value = '设置已保存，未发送通知。';
});
const remove = () => run(async () => {
  const target = selected.value;
  if (!target) return;
  const active = target.id === state.value.robot_id;
  const label = appMode.value ? appLabel(target) : `${target.group} / ${target.name}`;
  const closes = active && compatible.value.length === 1;
  if (!window.confirm(`从本系统删除「${label}」及其凭据？${closes ? '删除后将关闭当前通知方式。' : ''}`)) return;
  adopt(await props.post('/api/routes/notification-delete', {revision: state.value.revision, robot_id: target.id, confirmed: true}));
  message.value = '机器人已从本系统移除。';
});
const test = () => run(async () => {
  if (!selected.value || mode.value !== state.value.mode) return;
  const target = appMode.value ? appLabel(selected.value) : `${selected.value.group} / ${selected.value.name}`;
  if (!window.confirm(`向「${target}」发送${(appMode.value || state.value.image_origin) ? '附合成示意图的' : ''}测试消息？`)) return;
  const res = await props.post('/api/routes/notification-test', {revision: state.value.revision, robot_id: selected.value.id, confirmed: true});
  const stage = {authorization: '获取应用令牌', upload: '上传图片（含媒体接口鉴权）', message: '发送图文消息'}[res.stage];
  const status = {accepted: '钉钉接口已受理，请检查所选接收对象。', rejected: '钉钉拒收，请核对凭据、权限和机器人状态。', unknown: '结果未知，请先检查接收对象，避免重复试发。'}[res.status];
  const diagnostic = res.http_status ? ` (HTTP ${res.http_status}${res.error_code ? ` / ${res.error_code}` : ''})` : '';
  message.value = (stage && res.status !== 'accepted' ? `${stage}：${status}` : status) + diagnostic;
});
</script>
<template>
  <section class="panel">
    <div class="panel-head"><h2>通知设置</h2><button type="button" :disabled="busy" @click="read">{{ state ? '刷新设置' : '打开设置' }}</button></div>
    <p class="muted">仅服务器本机管理员可设置；支持钉钉群 Webhook 和钉钉应用机器人，不使用扫码登录。</p>
    <form v-if="state" @submit.prevent="save" autocomplete="off">
      <fieldset :disabled="busy">
        <div class="notification-selectors">
          <label>通知方式 <select v-model="mode" :disabled="!!editing" @change="changeMode"><option value="off">关闭</option><option value="ding">钉钉群机器人（Webhook）</option><option value="ding_app">钉钉应用机器人（OpenAPI）</option></select></label>
          <div v-if="appMode" class="robot-picker">
            <label>已登记接收对象 <select v-model="robot" :disabled="!!editing" @change="resetNew">
              <option v-for="r in appTargets" :key="r.id" :value="r.id">{{ appLabel(r) }}{{ state.mode === 'ding_app' && r.id === state.robot_id ? '（当前）' : '' }}</option>
              <option value="+new">新增接收对象（群聊或单聊）</option>
            </select></label>
            <button v-if="selected && !editing" type="button" @click="edit">编辑</button>
            <button v-if="selected && !editing" type="button" aria-label="删除所选接收对象" @click="remove">删除</button>
          </div>
          <template v-else-if="mode === 'ding'">
            <label>接收群 <select v-model="group" :disabled="!!editing" @change="changeGroup">
              <option v-for="g in groups" :key="g" :value="g">{{ g }}</option>
              <option value="+new">增加新群</option>
            </select></label>
            <div v-if="group !== '+new'" class="robot-picker">
              <label>机器人 <select v-model="robot" :disabled="!!editing" @change="resetNew">
                <option v-for="r in groupRobots" :key="r.id" :value="r.id">{{ r.name }}</option>
                <option value="+new">增加机器人</option>
              </select></label>
              <button v-if="selected && !editing" type="button" @click="edit">编辑</button>
              <button v-if="selected && !editing" type="button" aria-label="删除所选机器人" @click="remove">删除</button>
            </div>
          </template>
        </div>
        <template v-if="mode !== 'off'">
          <template v-if="adding || editing">
            <strong v-if="editing">编辑已登记配置</strong>
            <small v-if="editing">已保存的凭据和接收 ID 不回显，留空则保留。切换群聊或单聊时，必须填写新的接收 ID。</small>
            <label v-if="appMode">组织别名 <input v-model.trim="organization" :required="!editing || !!editing.organization" maxlength="36" placeholder="例如：华东运维公司"></label>
            <label v-if="appMode || editing || group === '+new'">{{ appMode ? '接收对象别名' : editing ? '钉钉群别名' : '新群别名' }} <input v-model.trim="newGroup" required maxlength="36" :placeholder="appMode ? '填写群名或员工姓名，便于识别' : ''"></label>
            <label>机器人名称 <input v-model.trim="name" required maxlength="36"></label>
            <template v-if="appMode">
              <label>Client ID（AppKey）<input v-model.trim="clientId" :required="!editing" maxlength="256"></label>
              <label>Client Secret（AppSecret）<input v-model="clientSecret" type="password" :required="!editing" autocomplete="new-password" maxlength="256"></label>
              <label>机器人编码（robotCode）<input v-model.trim="robotCode" :required="!editing" maxlength="256"></label>
              <label>接收对象 <select v-model="recipientType"><option value="group">群聊</option><option value="person">指定人员（单聊）</option></select></label>
              <label v-if="recipientType === 'person'">接收人 userId（组织内成员 ID）<input v-model.trim="userId" :required="!editing || changingType" maxlength="256" autocomplete="off"></label>
              <label v-else>目标群会话 ID（openConversationId）<input v-model.trim="conversationId" :required="!editing || changingType" maxlength="256" placeholder="cid…"></label>
            </template>
            <template v-else>
            <label>机器人 Webhook <input v-model="webhook" type="password" :required="!editing" autocomplete="new-password" maxlength="240"></label>
            <label>加签密钥 <input v-model="secret" type="password" :required="!editing" autocomplete="new-password" maxlength="164"></label>
            </template>
          </template>
          <template v-if="!editing">
          <small v-if="appMode">可同时登记不同组织的多个群聊和单聊。组织别名仅用于识别，请为每个对象填写其所属组织的应用凭据。告警发送时再选择一个对象，不会自动推送。</small>
          <small v-else>可登记多个群，每个群可配置多个机器人。审核单条告警时再选择该群及机器人，不会自动推送。</small>
          <small v-if="appMode">证据图直接上传到钉钉，无需配置图片域名。文字和图片在同一条消息中发送，图片位于正文末尾。指定人员使用组织内 userId 单聊；试发仅向所选对象发送合成示意图，不发送现场数据。</small>
          <template v-else>
          <label>附图 HTTPS 域名 <input v-model.trim="imageOrigin" type="url" maxlength="262" placeholder="https://images.example.com"></label>
          <small>留空仅发送告警详情，含显示名称、测点、判警时间和超限数据。配置后，群消息中可直接显示一张压缩证据图，不是原图附件。图片地址约 30 分钟有效。试发只使用测试内容。</small>
          </template>
          <details v-if="state.examples?.length">
            <summary>预览立柱与支架告警格式</summary>
            <p class="muted">{{ state.severity_rule }}</p>
            <div class="ding-examples">
              <div v-for="item of state.examples" :key="item.task" class="ding-preview">
                <strong>{{item.task}} · 模拟示例</strong>
                <p>{{ appMode ? item.hosted : imageOrigin ? item.image : item.text }}</p>
                <img v-if="attachImage" :src="sampleImage" alt="示意图占位，真实告警显示本次证据图" />
              </div>
            </div>
          </details>
          </template>
        </template>
        <div><button type="submit">{{ editing ? '保存修改' : '保存设置' }}</button> <button v-if="editing" type="button" @click="resetNew">取消编辑</button> <button v-if="!editing && selected && mode === state.mode" type="button" @click="test">试发到已保存的接收对象</button></div>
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
