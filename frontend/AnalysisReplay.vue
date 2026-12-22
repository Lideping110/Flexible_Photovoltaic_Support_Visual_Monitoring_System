<script setup>
import { onBeforeUnmount, ref } from 'vue';

const props = defineProps({ src: String, run: String, sourceBase: String, api: Function });
const emit = defineEmits(['time']);
const base = props.sourceBase || `/api/run-video/${encodeURIComponent(props.run)}`;
const player = ref(null);
const compatible = ref(false), preparing = ref(false), error = ref('');
const controller = new AbortController();
let timer, resumeAt = 0;
async function prepare() {
  preparing.value = true;
  try {
    const result = await props.api(`${base}/prepare`, { signal: controller.signal });
    if (controller.signal.aborted) return;
    if (!result.ready) {
      timer = setTimeout(prepare, 1000);
      return;
    }
    compatible.value = true;
  } catch (e) {
    if (controller.signal.aborted) return;
    error.value = e instanceof SyntaxError ? '兼容回放服务不可用，请重启看板服务后刷新。' : e.message;
  }
  preparing.value = false;
}
function failed(event) {
  if (controller.signal.aborted || preparing.value) return;
  if ((!props.run && !props.sourceBase) || compatible.value) {
    error.value = '录像播放失败，请检查原文件或更换支持 H.264 的浏览器。';
    return;
  }
  resumeAt = event.target.currentTime;
  prepare();
}
function loaded(event) {
  if (resumeAt > 0) event.target.currentTime = resumeAt;
  else emit('time', event, true);
}
function retry() {
  error.value = '';
  compatible.value = false;
  resumeAt = 0;
}
onBeforeUnmount(() => {
  clearTimeout(timer);
  controller.abort();
  const el = player.value;
  if (el) { el.pause(); el.removeAttribute('src'); el.load(); }
});
</script>
<template>
  <div v-if="preparing" class="empty" role="status">正在准备兼容回放，首次转换可能需要一些时间…</div>
  <div v-else-if="error" class="empty" role="alert">{{ error }} <button class="plain" @click="retry">重试</button></div>
  <video v-else ref="player" :muted="!!sourceBase" :autoplay="!!sourceBase" :src="compatible ? `${base}/video.mp4` : src" controls playsinline preload="metadata"
    :aria-label="compatible ? '原视频兼容回放' : '原视频回放'" @loadedmetadata="loaded" @error="failed"
    @timeupdate="emit('time', $event)" @seeked="emit('time', $event, true)"
    @pause="emit('time', $event, true)" @ended="emit('time', $event, true)"></video>
</template>
