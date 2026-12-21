<script setup>
import { ref } from 'vue';
import sampleImage from './dingtalk-sample.jpg';
const props = defineProps({api: Function, post: Function});
const state = ref(null), mode = ref('off'), group = ref(''), webhook = ref(''), secret = ref('');
const imageOrigin = ref('');
const routes = ref([]), busy = ref(false), error = ref(''), message = ref('');
function adopt(value) {
  state.value = value;
  mode.value = value.mode;
  group.value = value.group;
  imageOrigin.value = value.image_origin || '';
  routes.value = value.routes.filter(r => r.bound).map(r => r.id);
  webhook.value = secret.value = '';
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
  if (mode.value === 'off' && !window.confirm('关闭钉钉通知并清除已保存的凭据和路线绑定？')) return;
  const data = {mode: mode.value, revision: state.value.revision};
  if (data.mode === 'ding') Object.assign(data, {group: group.value, webhook: webhook.value, secret: secret.value,
    image_origin: imageOrigin.value, routes: Object.fromEntries(state.value.routes.filter(r => routes.value.includes(r.id)).map(r => [r.id, r.version]))});
  adopt(await props.post('/api/routes/notification-save', data));
  message.value = '设置已保存，未发送通知。';
});
const test = () => run(async () => {
  if (!window.confirm(`向已保存的群「${state.value.group}」发送${state.value.image_origin ? '附合成示意图的' : ''}测试消息？请在实际群中核对。`)) return;
  const res = await props.post('/api/routes/notification-test', {revision: state.value.revision, confirmed: true});
  message.value = ({accepted: '钉钉接口已受理，请检查目标群。', rejected: '钉钉拒收，请核对 Webhook、加签和机器人状态。', unknown: '结果未知，请先检查目标群，避免重复试发。'})[res.status];
});
</script>
<template>
  <section class="panel">
    <div class="panel-head"><h2>通知设置</h2><button type="button" :disabled="busy" @click="read">{{ state ? '刷新设置' : '打开设置' }}</button></div>
    <p class="muted">仅服务器本机管理员可设置；目前只支持钉钉群加签 Webhook，不使用扫码登录。</p>
    <form v-if="state" @submit.prevent="save" autocomplete="off">
      <fieldset :disabled="busy">
        <label>通知方式 <select v-model="mode"><option value="off">关闭</option><option value="ding">钉钉群机器人</option></select></label>
        <template v-if="mode === 'ding'">
          <label>接收群别名 <input v-model.trim="group" required maxlength="36"></label>
          <label>机器人 Webhook <input v-model="webhook" type="password" autocomplete="new-password" maxlength="240"></label>
          <label>加签密钥 <input v-model="secret" type="password" autocomplete="new-password" maxlength="164"></label>
          <small>不回显已保存的凭据。仅修改路线或附图时，保持原群别名，两项凭据均留空。</small>
          <label>附图 HTTPS 域名 <input v-model.trim="imageOrigin" type="url" maxlength="262" placeholder="https://images.example.com"></label>
          <small>留空则只发文字。启用后，人工确认可随告警发送一张现场证据图。链接约 30 分钟有效，持有链接即可访问。试发只使用合成图。</small>
          <details v-if="imageOrigin">
            <summary>预览真实告警格式（示意）</summary>
            <div class="ding-preview">
              <strong>【监测告警】柔性光伏支架</strong>
              <p><b>告警编号：</b> run-128</p>
              <p>请在本机监测看板核对证据并处置。</p>
              <img :src="sampleImage" alt="示意图占位，真实通知显示现场证据图" />
              <small>图片链接约 30 分钟有效，请勿转发。</small>
            </div>
          </details>
          <div>绑定当前版本的实时路线：</div>
          <label v-for="r in state.routes" :key="r.id"><input v-model="routes" type="checkbox" :value="r.id"> {{ r.id }} · v{{ r.version }}</label>
          <small v-if="!state.routes.length">暂无实时路线。仍可先保存并测试。</small>
        </template>
        <div><button type="submit">保存设置</button> <button v-if="state.mode === 'ding'" type="button" @click="test">试发到已保存的群</button></div>
      </fieldset>
    </form>
    <p v-if="message" role="status">{{ message }}</p><p v-if="error" class="error" role="alert">{{ error }}</p>
  </section>
</template>
<style scoped>
fieldset { display:grid; gap:8px; border:0; padding:0; }
.ding-preview { margin-top:8px; border:1px solid currentColor; border-radius:8px; padding:12px; max-width:26rem; }
.ding-preview img { display:block; width:100%; border-radius:6px; margin-bottom:6px; }
input:not([type=checkbox]) { width:min(26rem, 100%); }
</style>
