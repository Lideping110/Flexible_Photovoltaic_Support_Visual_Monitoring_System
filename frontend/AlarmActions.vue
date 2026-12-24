<script setup>
import { computed, ref, watch } from 'vue';
const props = defineProps({ record: Object, post: Function });
const busy = ref(false), note = ref(''), error = ref(''), targetId = ref('');
const targets = computed(() => props.record.notify_targets || []);
const targetGroups = computed(() => {
  const groups = new Map();
  for (const t of targets.value) {
    const label = t.mode === 'ding' ? t.group : t.organization || '未标注组织';
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(t);
  }
  return [...groups.entries()];
});
watch(() => props.record.notify_revision, () => { targetId.value = ''; });
const selectedTarget = computed(() => targets.value.length === 1 ? targets.value[0]
  : targets.value.find(t => t.id === targetId.value));
const targetLabel = t => t.mode === 'ding' ? t.name : `${t.recipient_type === 'person' ? '单聊' : '群聊'} · ${t.group} / ${t.name}`;
const recipient = computed(() => {
  const t = selectedTarget.value;
  if (t) return `${t.mode === 'ding' ? t.group : t.organization || '未标注组织'} / ${targetLabel(t)}`;
  const { notify_group: group, notify_robot: robot, notify_recipient_type: type } = props.record;
  return `${type === 'person' ? `指定人员（${group}）` : group}${robot ? ` / ${robot}` : ''}`;
});
const sharing = computed(() => !props.record.notify_image
  ? '本次只发文字，不会发送图片。'
  : props.record.notify_hosted
    ? '证据图将上传至钉钉，随正文一同发送。'
    : '将分享证据图链接，持有链接的人均可查看。');
const states = { sending: '已登记发送，等待结果；长时间未更新请核查通知记录', accepted: '接口已受理，手机送达待核实', image_rejected: '文字已受理，图片被拒收', image_unknown: '文字已受理，图片结果未知', rejected: '通知接口拒收，请核对配置与额度', unknown: '结果未知，请核查通知记录' };
const stamp = a => `${a.actor} · ${new Date(a.at * 1000).toLocaleString('zh-CN')}`;
async function act(action) {
  if (busy.value) return;
  const { id, data, notify_group: group, notify_revision: revision, notify_image: image } = props.record;
  const target = selectedTarget.value;
  if (action === 'notify') {
    const preview = props.record.notify_preview;
    if (!preview) { error.value = '请重启看板服务并刷新页面，核对新版告警内容后再发送。'; return; }
    if (targets.value.length && !target) { error.value = '请先选择本条告警的接收对象。'; return; }
  }
  busy.value = true;
  error.value = '';
  try {
    await props.post('/api/routes/alarm-action', { id, run: data.run, action,
      ...(action === 'resolve' ? { note: note.value.trim() } : {}),
      ...(action === 'notify' ? { confirmed: true, confirmed_details: true, confirmed_image: !!image, group: target?.group ?? group, revision,
        ...(target ? {notify_target: target.id} : {}) } : {}) });
  } catch (e) { error.value = e.message; }
  finally { busy.value = false; }
}
</script>
<template>
  <div class="handling">
    <p v-if="record.actions.ack">已确认 · {{ stamp(record.actions.ack) }}</p>
    <button v-else type="button" :disabled="busy" @click="act('ack')">确认告警</button>
    <p v-if="record.actions.notify">{{ record.actions.channel?.note || '通知' }} · {{ record.actions.recipient?.note }} · {{ stamp(record.actions.notify) }} · {{ states[record.actions.notify.note] }}</p>
    <template v-else-if="record.can_notify && record.actions.ack && !record.actions.resolve">
      <details v-if="record.notify_preview" open><summary>预览本条钉钉通知 · {{ record.notify_image ? '文字和下方证据图' : '仅文字' }}</summary>
        <p class="preview">{{ record.notify_preview }}</p>
      </details>
      <label v-if="targets.length > 1">本条告警接收对象
        <select v-model="targetId" :disabled="busy">
          <option value="" disabled>{{ targets[0].mode === 'ding' ? '请选择接收群及机器人' : '请选择组织下的群聊或个人' }}</option>
          <optgroup v-for="[org, entries] in targetGroups" :key="org" :label="org">
            <option v-for="t in entries" :key="t.id" :value="t.id">{{ targetLabel(t) }}</option>
          </optgroup>
        </select>
      </label>
      <p v-if="record.notify_preview">{{ sharing }} 点击发送即提交，每条告警仅可发送一次。</p>
      <button type="button" :disabled="busy || (targets.length > 0 && !selectedTarget)" @click="act('notify')">{{ targets.length && !selectedTarget ? '发送通知' : `发送通知至 ${recipient}` }}</button>
    </template>
    <p v-if="record.actions.resolve">已处置 · {{ stamp(record.actions.resolve) }}<br>{{ record.actions.resolve.note }}</p>
    <form v-else-if="record.actions.ack" @submit.prevent="act('resolve')">
      <textarea v-model="note" aria-label="处置说明" maxlength="500" placeholder="填写现场检查结果及处置措施（必填，最多 500 字）" rows="2" />
      <button type="submit" :disabled="busy || !note.trim()">完成处置</button>
    </form>
    <p v-if="error" role="alert">{{ error }}</p>
  </div>
</template>
<style scoped>
.handling { display:grid; justify-items:start; gap:10px; padding:10px 0; white-space:normal; }
.handling p { margin:0; white-space:pre-wrap; overflow-wrap:anywhere; max-width:65vw; }
.preview { padding:12px; line-height:1.8; background:#15181e; border-radius:8px; }
summary { cursor:pointer; color:#89ddff; margin-bottom:6px; }
form { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
textarea { width:min(55vw,560px); resize:vertical; padding:8px; font:inherit; }
[role=alert] { color:#e77849; }
</style>
