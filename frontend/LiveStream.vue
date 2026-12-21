<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue';

// The parent keys each player by camera, not by the polling snapshot.
const props = defineProps({ camera: { type: String, required: true }, sub: Boolean });
const video = ref(null), status = ref(''), playing = ref(false);
const stream = props.sub ? '子码流' : '主码流';
const modes = [`WebRTC · 原始${stream}`, `WebRTC · ${stream}转 H.264`, `HLS · ${stream}转 H.264`];
let active, retryTimer;

function close() {
  clearTimeout(retryTimer);
  if (!active) return;
  const s = active;
  active = null;
  s.controller.abort();
  clearInterval(s.watchdog);
  clearTimeout(s.renewal);
  s.pc?.close();
  s.hls?.destroy();
  if (s.session) fetch(s.session, { method: 'DELETE', keepalive: true }).catch(() => {});
  const v = video.value;
  v.srcObject = null;
  v.removeAttribute('src');
  v.load();
  playing.value = false;
}
function fail(s) {
  if (active !== s) return;
  close();
  if (s.mode < 2) connect(s.mode + 1);
  else {
    status.value = `${stream}暂不可用 · 10 秒后重试`;
    retryTimer = setTimeout(() => connect(0), 10000);
  }
}
async function ticket(s) {
  const r = await fetch('/api/routes/preview', {
    method: 'POST', cache: 'no-store', signal: s.controller.signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ camera: props.camera, sub: props.sub, compatible: s.mode !== 0 }),
  });
  if (!r.ok) throw new Error('预览授权失败');
  return r.json();
}
async function whep(s, grant) {
  const pc = s.pc = new RTCPeerConnection({ iceServers: [] });
  pc.ontrack = ({ track }) => {
    if (active === s) video.value.srcObject = new MediaStream([track]);
  };
  pc.onconnectionstatechange = () => { if (pc.connectionState === 'failed') fail(s); };
  pc.addTransceiver('video', { direction: 'recvonly' });
  await pc.setLocalDescription(await pc.createOffer());
  if (pc.iceGatheringState !== 'complete' && active === s) {
    await new Promise(resolve => {
      pc.onicegatheringstatechange = () => { if (pc.iceGatheringState === 'complete') resolve(); };
      s.controller.signal.addEventListener('abort', resolve, { once: true });
    });
  }
  if (active !== s) return;
  const url = new URL(`/${grant.path}/whep`, grant.webrtc);
  url.searchParams.set('ticket', grant.ticket);
  const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/sdp' },
    signal: s.controller.signal, body: pc.localDescription.sdp, redirect: 'error' });
  if (!response.ok) throw new Error('WebRTC 协商失败');
  const location = response.headers.get('Location');
  if (location) {
    const session = new URL(location, url);
    if (session.origin === url.origin) s.session = session;
  }
  await pc.setRemoteDescription({ type: 'answer', sdp: await response.text() });
}
async function hls(s, grant) {
  const { default: Hls } = await import('hls.js');
  if (active !== s) return;
  if (!Hls.isSupported()) throw new Error('浏览器不支持 HLS');
  // Renew before expiry; playlists and segments both require authorization.
  async function renew() {
    try {
      grant = await ticket(s);
      if (active === s) s.renewal = setTimeout(renew, grant.ttl * 750);
    } catch { fail(s); }
  }
  s.renewal = setTimeout(renew, grant.ttl * 750);
  const player = s.hls = new Hls({ xhrSetup(xhr, src) {
    const url = new URL(src);
    if (url.origin !== grant.hls) throw new Error('预览来源不匹配');
    url.searchParams.set('ticket', grant.ticket);
    xhr.open('GET', url.href, true);
  } });
  player.on(Hls.Events.ERROR, (_, e) => { if (e.fatal) fail(s); });
  player.attachMedia(video.value);
  player.loadSource(`${grant.hls}/${grant.path}/index.m3u8`);
}
async function connect(mode) {
  close();
  if (!['localhost', '127.0.0.1'].includes(window.location.hostname)) {
    status.value = '此网关仅支持在服务器本机预览';
    return;
  }
  const s = active = { mode, controller: new AbortController() };
  const v = video.value;
  status.value = `连接中 · ${modes[mode]}`;
  let last = 0, deadline = performance.now() + (mode === 0 ? 10000 : 24000);
  s.watchdog = setInterval(() => {
    const frames = v.getVideoPlaybackQuality?.().totalVideoFrames ?? v.currentTime;
    if (frames > last && v.videoWidth && v.readyState >= 2) {
      playing.value = true;
      status.value = `${modes[mode]} · ${v.videoWidth} × ${v.videoHeight}`;
      last = frames;
      deadline = performance.now() + 9000;
    } else if (playing.value && v.paused) {
      deadline = performance.now() + 9000;
    } else if (performance.now() > deadline) fail(s);
  }, 500);
  try {
    const grant = await ticket(s);
    if (active !== s) return;
    if (mode === 2) await hls(s, grant);
    else await whep(s, grant);
  } catch { fail(s); }
}
onMounted(() => connect(0));
onBeforeUnmount(close);
</script>
<template>
  <div class="live">
    <video ref="video" :aria-label="camera + ' ' + stream" muted autoplay playsinline controls></video>
    <div class="live-status"><span :class="{ playing }">{{ status }}</span>
      <button v-if="!playing || !status.includes('原始')" @click="connect(0)">重试原流</button>
    </div>
  </div>
</template>
<style scoped>
.live{position:relative;width:100%;height:100%;min-width:0;min-height:0;background:#080b0e;border-radius:7px;overflow:hidden;aspect-ratio:16/9}
.live video{display:block;width:100%;height:100%;object-fit:contain}
.live-status{position:absolute;top:10px;left:10px;right:10px;display:flex;align-items:center;justify-content:space-between;gap:6px;pointer-events:none;font-size:12px}
.live-status span,.live-status button{border-radius:5px;padding:5px 8px;background:#07151ede;color:#f4cc88}
.live-status .playing{color:#a4f4cd}.live-status button{border:1px solid #537385;color:#dbf3ff;pointer-events:auto}
</style>
