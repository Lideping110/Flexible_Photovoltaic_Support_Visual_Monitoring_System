<script setup>
import { ref } from 'vue';
const props = defineProps({ record: Object, post: Function });
const busy = ref(false), note = ref(''), error = ref('');
const states = { sending: '已登记发送，等待结果；长时间未更新请核查通知记录', accepted: '接口已受理，手机送达待核实', image_rejected: '文字已受理，图片被拒收', image_unknown: '文字已受理，图片结果未知', rejected: '通知接口拒收，请核对配置与额度', unknown: '结果未知，请核查通知记录' };
const stamp = a => `${a.actor} · ${new Date(a.at * 1000).toLocaleString('zh-CN')}`;
async function act(action) {
  if (busy.value) return;
  const { id, data, notify_group: group, notify_robot: robot, notify_revision: revision, notify_image: image } = props.record;
  if (action === 'notify') {
    const preview = props.record.notify_preview;
    if (!preview) { error.value = '请重启看板服务并刷新页面，核对新版告警内容后再发送。'; return; }
    const recipient = `${group}${robot ? ` / ${robot}` : ''}`;
    const sharing = image ? '将分享下方证据图，持有链接的人均可查看。' : '本次只发文字，不会发送图片。';
    if (!window.confirm(`接收方：${recipient}\n\n${preview}\n\n${sharing}确认发送以上内容？仅可提交一次。`)) return;
  }
  busy.value = true;
  error.value = '';
  try {
    await props.post('/api/routes/alarm-action', { id, run: data.run, action,
      ...(action === 'resolve' ? { note: note.value.trim() } : {}),
      ...(action === 'notify' ? { confirmed: true, confirmed_details: true, confirmed_image: !!image, group, revision } : {}) });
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
      <details v-if="record.notify_preview"><summary>预览本条钉钉通知 · {{ record.notify_image ? '文字和下方证据图' : '仅文字' }}</summary>
        <p class="preview">{{ record.notify_preview }}</p>
      </details>
      <button type="button" :disabled="busy" @click="act('notify')">发送通知至 {{ record.notify_group }}{{ record.notify_robot ? ` / ${record.notify_robot}` : '' }}</button>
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
