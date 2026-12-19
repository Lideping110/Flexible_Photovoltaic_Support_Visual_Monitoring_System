<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import Trend from './Trend.vue';
const props = defineProps({ pages: Array });
const route = useRoute(), router = useRouter();
const title = '柔性光伏支架智慧监测系统';
const username = ref('admin'), password = ref(''), show = ref(false), busy = ref(false), loginError = ref('');
const authStatus = ref(null), confirmPassword = ref('');
const initializing = computed(() => authStatus.value?.configured === false);
async function loadAuthStatus() {
  authStatus.value = null;
  try { authStatus.value = await api('/api/auth/status'); }
  catch (e) { loginError.value = `无法读取登录状态：${e.message}，请刷新重试`; }
}
const state = shallowRef(null), records = shallowRef(null), settings = shallowRef(null), offline = shallowRef(null);
const err = ref(''), fileErr = ref(''), mediaErr = ref(false), fileTime = ref(null), picked = ref(''), historical = shallowRef(null);
const alarmFilter = ref('all'), expanded = ref(null), selectedReplay = ref('all');
const weather = ref(null), environmentError = ref(''), regionOpen = ref(false);
const regions = ref([]), regionTrail = ref([]), environmentBusy = ref(false), elongation = shallowRef(null);
const replayTemperatureMode = ref('historical'), manualTemperatureInput = ref(2), appliedTemperature = ref(2), elongationError = ref('');
const temperatureLabels = { air_temperature_proxy: '当地气温代理索温（非实测索温）', historical_design_assumption: '历史温度缺失，采用设计温度假设', weather_unavailable_design_assumption: '天气不可用或区县未选，设计温度假设', replay_current_air_simulation: '当前气温模拟 · 非拍摄时温度', replay_manual_simulation: '手动温度模拟 · 非拍摄时温度' };
function changeTemperatureMode() { elongation.value = null; readElongation(); }
function applyTemperature() {
  const t = manualTemperatureInput.value;
  if (typeof t !== 'number' || !Number.isFinite(t) || t < -90 || t > 100) { elongationError.value = '请输入 -90 至 100°C 的温度'; return; }
  appliedTemperature.value = t; changeTemperatureMode();
}
let elongationSequence = 0;
async function readWeather() {
  try { weather.value = await api('/api/environment/weather'); } catch (e) { environmentError.value = e.message; }
}
async function openRegions(parent = '', trail = []) {
  regionOpen.value = true; environmentBusy.value = true; environmentError.value = '';
  try { regions.value = await api('/api/environment/districts?' + new URLSearchParams({ parent })); regionTrail.value = trail; }
  catch (e) { environmentError.value = e.message; }
  finally { environmentBusy.value = false; }
}
async function pickRegion(r) {
  if (r.id.endsWith('00')) { await openRegions(r.id, [...regionTrail.value, r]); return; }
  environmentBusy.value = true;
  try { await post('/api/environment/location', { id: r.id }); regionOpen.value = false; elongation.value = null; await readWeather(); await readElongation(); }
  catch (e) { environmentError.value = e.message; }
  finally { environmentBusy.value = false; }
}
async function readElongation() {
  if (route.path !== '/support' || !camId.value) return;
  const seq = ++elongationSequence, id = camId.value;
  const q = new URLSearchParams({ cam: id });
  if (fileTime.value !== null) q.set('t', fileTime.value.toFixed(3));
  if (media.value?.type === 'file') {
    q.set('temperature_mode', replayTemperatureMode.value);
    if (replayTemperatureMode.value === 'manual') q.set('temperature_c', String(appliedTemperature.value));
  }
  try { const result = await api('/api/environment/elongation?' + q); if (seq === elongationSequence && id === camId.value && route.path === '/support') { elongation.value = result; elongationError.value = ''; } }
  catch (e) { if (seq === elongationSequence) { elongation.value = null; elongationError.value = e.message; } }
}
const fmt = (x, n = 2) => typeof x === 'number' && Number.isFinite(x) ? x.toFixed(n) : '—';
const val = x => x === null || x === undefined || x === '' ? '—' : x;
const entries = obj => Object.entries(obj ?? {});
const labelType = { pole: '立柱倾角', vibration: '支架振动', amplitude: '振幅', deflection: '挠度', cable: '索力（历史）' };
const forceState = { updated_model_estimate: '本窗估算', initial_theoretical: '初始理论值·未更新', held_previous_estimate: '保持上次估算', pending_production: '等待生产数据', disabled: '未启用' };
// 状态与原因的取值来源：utils/cable_force.py（SagForceState.update、force_status）
const sagRows = computed(() => replayTemperatureMode.value === 'historical' ? spans.value : entries(elongation.value?.simulated_window?.spans));
const sagReason = { strong_vibration:'强振，恒载逆解暂停', load_anomaly:'荷载异常', mixed_reference:'窗口跨越位移零点', amplitude_unavailable:'振幅不可用', invalid_thermal_geometry:'温度或零点无效', stale_measurement:'测量已过期', missing_or_unmatched_baseline:'位移零点不匹配', outside_shallow_geometry_domain:'超出浅索范围', invalid_displacement:'无有效位移', invalid_static_measurement: '本窗静态测量无效', nonpositive_absolute_sag: '窗内曾上拱或拉直', within_deadband: '变化在死区内', outside_static_model_domain: '超出静力模型范围', static_inversion: '已反算更新' };
const glyphs = { overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z', pole: 'M5 21h14 M10 21l2-17 4 17 M8 7l4-3 4 3', support: 'M3 20V7m18 13V7M3 8q9 10 18 0M6 17h12', settings: 'M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4m-6 2v4', alarms: 'M6 16h12l-2-4V9a4 4 0 0 0-8 0v3zM10 20h4' };
let timer, routeEpoch = 0, fileSequence = 0, pageController, fileController, lastFileQuery = -Infinity;
async function api(url, opt = {}) {
  const r = await fetch(url, { cache: 'no-store', ...opt });
  const data = await r.json();
  if (!r.ok) {
    if (r.status === 401 && !url.startsWith('/api/auth/') && route.path !== '/login') {
      router.replace({ path: '/login', query: { next: route.path } });
    }
    throw new Error(data.error || `请求失败 (${r.status})`);
  }
  return data;
}
const post = (url, data) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
async function login() {
  if (busy.value) return;
  busy.value = true; loginError.value = '';
  try {
    if (!authStatus.value) throw new Error('尚未读取登录状态，请刷新重试');
    if (initializing.value && password.value !== confirmPassword.value) throw new Error('两次输入的密码不一致');
    await post(initializing.value ? '/api/auth/setup' : '/api/auth/login', {
      username: username.value, password: password.value,
      ...(initializing.value ? { confirm_password: confirmPassword.value } : {}),
    });
    password.value = ''; confirmPassword.value = ''; show.value = false;
    const next = props.pages.find(p => p.path === route.query.next)?.path ?? '/overview';
    await router.replace(next);
  } catch (e) { loginError.value = e.message; }
  finally { busy.value = false; }
}
async function logout() {
  try { await post('/api/auth/logout', {}); await router.replace('/login'); }
  catch (e) { err.value = `退出失败：${e.message}`; }
}
async function refresh(epoch, path, signal) {
  if (epoch !== routeEpoch || path === '/login') return;
  try {
    const requests = [];
    if (['/pole', '/support'].includes(path)) requests.push(readWeather());
    if (path === '/support') requests.push(readElongation());
    if (['/overview','/pole','/support'].includes(path)) requests.push(api('/api/state', { signal }).then(v => { if (epoch === routeEpoch) state.value = v; }));
    if (['/overview','/alarms'].includes(path)) requests.push(api('/api/records', { signal }).then(v => { if (epoch === routeEpoch) records.value = v; }));
    if (path === '/settings') requests.push(api('/api/settings', { signal }).then(v => { if (epoch === routeEpoch) settings.value = v; }));
    if (path === '/support' && offline.value === null) requests.push(api('/api/elongation_offline', { signal }).then(v => { if (epoch === routeEpoch) offline.value = v; }));
    await Promise.allSettled(requests).then(results => { const failed = results.find(x => x.status === 'rejected'); if (failed) throw failed.reason; });
    if (epoch === routeEpoch) err.value = '';
  } catch (e) { if (epoch === routeEpoch && e.name !== 'AbortError') err.value = `数据请求失败：${e.message}。已显示的读数可能不是最新。`; }
  finally { if (epoch === routeEpoch && path !== '/settings') timer = setTimeout(() => refresh(epoch, path, signal), 1200); }
}
function resetFile() { elongationSequence++; elongation.value = null; elongationError.value = ''; replayTemperatureMode.value = 'historical'; fileSequence++; fileController?.abort(); fileTime.value = null; historical.value = null; lastFileQuery = -Infinity; fileErr.value = ''; mediaErr.value = false; rawFailed.value = false; }
function changePage(path) {
  clearTimeout(timer); pageController?.abort(); pageController = new AbortController();
  const epoch = ++routeEpoch; picked.value = ''; expanded.value = null; err.value = ''; loginError.value = ''; resetFile();
  if (path === '/login') { state.value = records.value = settings.value = offline.value = null; password.value = confirmPassword.value = ''; show.value = false; loadAuthStatus(); return; }
  refresh(epoch, path, pageController.signal);
}
watch(() => route.path, changePage);
onMounted(() => changePage(route.path));
onBeforeUnmount(() => { routeEpoch++; clearTimeout(timer); pageController?.abort(); resetFile(); });
const isPole = computed(() => route.path === '/pole');
const root = computed(() => state.value?.[isPole.value ? 'pole' : 'marker']);
const cams = computed(() => root.value?.cams ?? {});
const camId = computed(() => Object.hasOwn(cams.value, picked.value) ? picked.value : root.value?.cam_id);
const cam = computed(() => cams.value[camId.value] ?? root.value);
// 文件源优先尝试原始录像；原始录像若为浏览器不支持的编码（如 MPEG-4 Part 2），
// 回退到后端给出的标注视频，并在界面标明，不把标注画面当作原始画面。
const rawFailed = ref(false);
const playable = s => s && (s.type === 'file' || s.type === 'stream') ? s : null;
const media = computed(() => !rawFailed.value && cam.value?.raw_source ? cam.value.raw_source : playable(cam.value?.source));
const mediaKind = computed(() => media.value?.type === 'stream' ? '实时原始画面' : media.value?.type === 'file' ? (cam.value?.raw_source && !rawFailed.value ? '原始录像' : '标注视频（含检测框）') : '无画面来源');
function mediaError() { if (cam.value?.raw_source && !rawFailed.value) rawFailed.value = true; else mediaErr.value = true; }
watch(camId, resetFile);
async function videoTime(e, force = false) {
  const v = e.target, t = v.currentTime;
  fileTime.value = t;
  if (isPole.value || media.value?.type !== 'file' || (!force && Math.abs(t - lastFileQuery) < 0.65)) return;
  lastFileQuery = t;
  readElongation();
  const seq = ++fileSequence, id = camId.value;
  if (force) fileController?.abort();
  fileController = new AbortController();
  try {
    const q = new URLSearchParams({ cam: id, t: t.toFixed(3), flush: v.ended ? '1' : '0' });
    const w = await api(`/api/marker_window?${q}`, { signal: fileController.signal });
    if (seq === fileSequence && w.cam_id === camId.value && route.path === '/support') { historical.value = w; fileErr.value = ''; }
  } catch (e) { if (seq === fileSequence && e.name !== 'AbortError') fileErr.value = `播放窗口读取失败：${e.message}`; }
}
const poleSnap = computed(() => {
  const list = cam.value?.timeline ?? [];
  if (media.value?.type !== 'file' || fileTime.value === null || !list.length) return null;
  let hit = null;
  for (const f of list) { if (f.ts != null && f.ts <= fileTime.value && (!hit || f.ts >= hit.ts)) hit = f; }
  return hit;
});
const poleRows = computed(() => media.value?.type === 'file' && fileTime.value !== null ? (poleSnap.value?.poles ?? {}) : (cam.value?.current ?? {}));
const poleCurves = computed(() => {
  const series = new Map();
  for (const f of (cam.value?.timeline ?? []).slice(-1000)) {
    if (!Number.isFinite(f.ts)) continue;
    for (const [id, p] of entries(f.poles)) {
      for (const [key, name] of [['lr_deg', '左右'], ['total_deg', '总倾角'], ...(cam.value?.fb_supported ? [['fb_deg', '前后']] : [])]) {
        const tag = `${id} ${name}`;
        if (!series.has(tag)) series.set(tag, []);
        series.get(tag).push([f.ts, p[key] ?? null]);
      }
    }
  }
  return [...series].map(([name, points]) => ({ name, points }));
});
const markerWindow = computed(() => media.value?.type === 'file' && fileTime.value !== null ? historical.value : cam.value);
const spans = computed(() => entries(markerWindow.value?.analysis).filter(([id]) => /^S\d+$/.test(id)));
const chartLines = (map, x, y) => entries(map).map(([name, d]) => ({ name, points: (d[x] ?? []).flatMap((t, i) => Number.isFinite(t) ? [[t, d[y]?.[i] ?? null]] : []) }));
const shifts = computed(() => chartLines(markerWindow.value?.series, 't', 'dy'));
const spectra = computed(() => chartLines(markerWindow.value?.spectra, 'freq', 'power'));
const alarmRows = computed(() => (records.value?.records ?? []).filter(r => alarmFilter.value === 'all' || r.type === alarmFilter.value).slice().reverse());
const replayRows = computed(() => entries(offline.value?.cables).filter(([id]) => selectedReplay.value === 'all' || selectedReplay.value === id));
const uid = (r, i) => `${r.id}-${i}`;
const pathLink = (p, alarm = false) => typeof p === 'string' && p.startsWith('output/') ? (alarm && p.startsWith('output/alarms/') ? '/alarms/' + p.slice(14).split('/').map(encodeURIComponent).join('/') : '/media/' + p.split('/').map(encodeURIComponent).join('/')) : null;
const staticLabels = { model:'垂度模型', bare_horizontal_force_kN:'裸索水平预拉力 (kN)', design_temperature_c:'安装设计温度 (°C)', thermal_expansion_alpha:'钢索膨胀系数 (1/°C)', E_MPa:'弹性模量 (MPa)', area_mm2:'截面积 (mm²)', bare_mass_kg_m:'裸索线密度 (kg/m)', added_mass_kg_m:'单索附加线密度 (kg/m)', deadband_mm:'静态更新死区 (mm)' };
const timeLabel = computed(() => state.value?.server_time ? new Date(state.value.server_time * 1000).toLocaleString('zh-CN', { hour12:false }) : '');
</script>

<template>
  <main v-if="route.path === '/login'" class="login">
    <section class="brand"><img src="/brand-logo.webp" alt="新恒源能源"><div class="brand-copy"><p>设备监测 / 运维工作台</p><h1>{{ title }}</h1><div>立柱倾角监测 · 支架振动与索力分析</div></div><small>背景素材：新恒源能源官网 · 双索柔性光伏支架</small></section>
    <section class="login-side"><form class="panel login-form" @submit.prevent="login"><h2>{{ initializing ? '初始化管理员' : '登录监测系统' }}</h2><p class="muted">{{ !authStatus ? '正在读取登录状态…' : initializing ? '首次设置密码后永久保存，重启服务无需重新设置' : '使用管理员账号进入监测工作台' }}</p>
      <p v-if="initializing && !authStatus.setup_allowed" class="error">请在服务器本机打开此页面，完成管理员初始化。</p>
      <label for="login-user">用户名</label><input id="login-user" v-model="username" autocomplete="username" readonly required>
      <label for="login-password">{{ initializing ? '设置密码（8–128 个字符）' : '密码' }}</label><div class="password"><input id="login-password" v-model="password" :type="show ? 'text' : 'password'" placeholder="请输入密码" :autocomplete="initializing ? 'new-password' : 'current-password'" :minlength="initializing ? 8 : undefined" :maxlength="initializing ? 128 : 256" required><button type="button" class="plain" :aria-pressed="show" @click="show=!show">{{ show ? '隐藏' : '显示' }}</button></div>
      <template v-if="initializing"><label for="confirm-password">确认密码</label><input id="confirm-password" v-model="confirmPassword" :type="show ? 'text' : 'password'" autocomplete="new-password" minlength="8" maxlength="128" placeholder="请再次输入密码" required></template>
      <button type="submit" class="primary" :disabled="busy || !authStatus || (initializing && !authStatus.setup_allowed)">{{ busy ? '提交中…' : initializing ? '设置密码并进入系统' : '登录' }}</button><p v-if="loginError" role="alert" class="error">{{ loginError }}</p>
    </form></section>
  </main>
  <div v-else class="shell">
    <aside class="sidebar"><img src="/brand-logo.webp" alt="新恒源能源"><p class="side-caption">智慧监测工作台</p>
      <nav aria-label="监测菜单"><RouterLink v-for="p of pages" :key="p.path" :to="p.path"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path :d="glyphs[p.icon]"/></svg>{{ p.label }}</RouterLink></nav>
      <div class="side-foot"><span>管理员 · admin</span><button class="plain" @click="logout">退出登录</button></div>
    </aside>
    <main class="workspace"><header class="top"><div><div class="crumb">{{ title }}</div><h1>{{ route.meta.label }}</h1></div><time v-if="timeLabel">{{ timeLabel }}</time></header>
      <p v-if="err" class="notice error" role="alert">{{ err }}</p>
      <template v-if="route.path === '/overview'">
        <div class="stats">
          <article v-for="[key, name, dest] in [['pole','立柱监测','/pole'],['marker','支架监测','/support']]" :key="key" class="panel"><span class="muted">{{ name }}</span><strong>{{ state ? Object.keys(state[key]?.cams ?? {}).length : '—' }} <small>路已配置</small></strong><RouterLink :to="dest">进入分析</RouterLink></article>
          <article class="panel"><span class="muted">告警留存</span><strong>{{ records ? records.records.length : '—' }} <small>条</small></strong><RouterLink to="/alarms">查看记录</RouterLink></article>
          <article class="panel"><span class="muted">支架分析配置</span><strong>{{ val(state?.marker?.window_s) }} <small>s 固定窗</small></strong><RouterLink to="/settings">查看参数</RouterLink></article>
        </div>
        <section class="panel"><h2>监测通道</h2><div class="table-wrap"><table><thead><tr><th>分支</th><th>相机</th><th>视频来源</th><th>最近帧号</th></tr></thead><tbody><template v-for="[branch,name] in [['pole','立柱'],['marker','支架']]" :key="branch"><tr v-for="[id,d] of entries(state?.[branch]?.cams)" :key="id"><td>{{ name }}</td><td>{{ id }}</td><td>{{ d.source?.type === 'stream' ? '实时子码流' : '本地文件' }}</td><td>{{ val(d.frame_id) }}</td></tr></template><tr v-if="!state?.pole && !state?.marker"><td colspan="4" class="empty">{{ state ? '暂无配置的监测通道' : '等待后端数据' }}</td></tr></tbody></table></div></section>
        <section class="panel"><h2>近期告警</h2><ul v-if="alarmRows.length" class="events"><li v-for="(r,i) of alarmRows.slice(0,5)" :key="uid(r,i)"><span class="chip warn">{{ labelType[r.type] }}</span><b>{{ r.pid }}</b><span>{{ r.detail || '无附加描述' }}</span></li></ul><p v-else class="empty">{{ records ? '暂无告警留存' : '等待告警数据' }}</p></section>
      </template>
      <template v-else-if="isPole || route.path === '/support'">
        <div class="analysis-head"><label v-if="camId">监测相机 <select v-model="picked"><option value="" disabled>默认相机</option><option v-for="id of Object.keys(cams)" :key="id" :value="id">{{ id }}</option></select></label><div class="environment-control"><button class="plain" type="button" :aria-expanded="regionOpen" @click="regionOpen ? regionOpen=false : openRegions()">{{ weather?.location?.fullname || '江苏省 / 徐州市（请选择区县）' }} ▾</button><span>{{ weather?.available ? `${fmt(weather.temperature_c,1)} °C` : '气温暂不可用' }}</span><small class="muted">{{ weather?.observed_at ? `腾讯位置服务 · ${weather.observed_at}` : weather?.error }}</small><div v-if="regionOpen" class="panel region-menu"><button class="plain" @click="openRegions()">全国</button><button v-for="(r,i) of regionTrail" :key="r.id" class="plain" @click="openRegions(r.id,regionTrail.slice(0,i+1))"> / {{ r.fullname }}</button><p v-if="environmentBusy">正在读取地区…</p><div class="region-options"><button v-for="r of regions" :key="r.id" class="plain" :disabled="environmentBusy" @click="pickRegion(r)">{{ r.fullname }}</button></div><p v-if="environmentError" class="error">{{ environmentError }}</p></div></div></div>
        <p v-if="environmentError && !regionOpen" class="error">{{ environmentError }}</p>
        <div class="analysis-grid">
          <section class="panel"><h2>{{ isPole ? '立柱' : '支架' }}画面 <small class="muted">{{ mediaKind }}</small></h2><div class="video-box"><video v-if="media?.type === 'file' && !mediaErr" :key="media.media" :src="media.media" controls playsinline preload="metadata" @timeupdate="videoTime($event)" @seeked="videoTime($event,true)" @pause="videoTime($event,true)" @ended="videoTime($event,true)" @error="mediaError"></video><img v-else-if="media?.type === 'stream' && !mediaErr" :key="media.media" :src="media.media" alt="相机原始画面" @error="mediaErr=true"><div v-else class="empty">{{ mediaErr ? '视频暂不可用' : '暂无原始画面' }} <button v-if="mediaErr" class="plain" @click="mediaErr=false">重试</button></div></div><p class="muted">{{ camId || '未配置相机' }}<template v-if="fileTime !== null"> · 播放 {{ fmt(fileTime,1) }} s</template><template v-else> · 帧号 {{ val(cam?.frame_id) }}</template></p><p v-if="fileErr" class="error" role="alert">{{ fileErr }}</p></section>
          <div class="metrics">
            <template v-if="isPole"><section class="panel"><h2>当前倾角</h2><p class="muted">{{ poleSnap ? `视频对应帧 ${poleSnap.frame_id}` : '后端最近测量' }} · 单位 °</p><div class="table-wrap"><table><thead><tr><th>立柱</th><th>左右</th><th>前后</th><th>总倾角</th><th>Δ左右</th><th>Δ前后</th><th>状态</th><th>告警</th></tr></thead><tbody><tr v-for="[id,p] of entries(poleRows)" :key="id"><th>{{ id }}</th><td>{{ fmt(p.lr_deg,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.fb_deg,3) : '不支持' }}</td><td>{{ fmt(p.total_deg,3) }}</td><td>{{ fmt(p.delta_lr_deg,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.delta_fb_deg,3) : '不支持' }}</td><td>{{ val(p.status) }}</td><td :class="p.alarm?'warn':''">{{ p.alarm ? '超限' : '未触发' }}</td></tr><tr v-if="!entries(poleRows).length"><td class="empty" colspan="8">暂无对应立柱测量</td></tr></tbody></table></div></section>
            <section class="panel"><h2>初始化基准</h2><div class="table-wrap"><table><thead><tr><th>立柱</th><th>左右 (°)</th><th>前后 (°)</th><th>总倾角 (°)</th></tr></thead><tbody><tr v-for="[id,p] of entries(cam?.init?.poles ?? cam?.init?.targets)" :key="id"><td>{{ p.pid || id }}</td><td>{{ fmt(p.lr_deg,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.fb_deg,3) : '不支持' }}</td><td>{{ fmt(p.total_deg,3) }}</td></tr><tr v-if="!entries(cam?.init?.poles ?? cam?.init?.targets).length"><td class="empty" colspan="4">暂无基准</td></tr></tbody></table></div></section></template>
            <template v-else><section class="panel"><h2>频率法 <span class="chip">双索等效水平力</span></h2><p class="muted">{{ markerWindow?.t1 == null ? '固定窗口累积中' : `固定窗 ${fmt(markerWindow?.t0,1)} – ${fmt(markerWindow?.t1,1)} s` }} · 模型估算，不等同于实测索力</p><div v-for="[id,v] of spans" :key="id" class="method-row"><b>{{ id }}</b><div>独立选峰 <strong>{{ fmt(v.f1_hz,4) }} Hz</strong> · {{ fmt(v.cable_force_kN) }} kN <span class="chip" :class="{warn:v.force_source!=='frequency_model'}">{{ forceState[v.force_status] || v.force_source || '未更新' }}</span></div><div class="muted">垂度引导峰 / 参考 {{ fmt(v.sag_selected_frequency_hz,4) }} / {{ fmt(v.sag_formula_reference_hz,4) }} Hz<template v-if="v.sag_total_force_kN != null"> · 垂度反算双索水平力 {{ fmt(v.sag_total_force_kN) }} kN</template></div><small>振型：{{ val(v.mode_status) }} · <template v-if="v.force_age_s != null">距今 {{ fmt(v.force_age_s,1) }} s</template><template v-else>无历史估算</template> · {{ val(v.force_reason || v.reason) }}</small></div><p v-if="!spans.length" class="empty">{{ markerWindow?.fft_reason ? `本窗口暂不出频率结果：${markerWindow.fft_reason}` : '暂无跨级频率结果' }}</p></section>
            <section class="panel"><h2>垂度法 <span class="chip">{{ replayTemperatureMode === 'historical' ? '生产窗口记录' : '同温度模拟 · 最近完整窗' }}</span></h2><p class="muted">按窗均位移反算单索平均轴向张力。窗内上拱、强振或已标记荷载异常时暂停更新。持续未知荷载无法自动排除。</p><div class="table-wrap"><table><thead><tr><th>跨 / 靶标</th><th>温度 (°C)</th><th>平衡垂度 (mm)</th><th>振幅 (mm)</th><th>下沉 (mm)</th><th>绝对垂度 (mm)</th><th>平均轴向张力 (kN)</th><th>水平分力 (kN)</th><th>锚端张力 (kN)</th><th>状态</th></tr></thead><tbody><template v-for="[id,v] of sagRows" :key="id"><tr v-for="[m,s] of entries(v.sag_forces)" :key="m"><th>{{ id }} / {{ m }}</th><td>{{ fmt(s.calculation_temperature_c,1) }} {{ s.simulated ? '模拟' : s.temperature_basis === 'air_temperature_proxy' ? '气温代理' : s.temperature_basis ? '假设' : '' }}</td><td>{{ fmt(s.corrected_sag_mm,3) }}</td><td>{{ fmt(s.amplitude_mm ?? v.amp_by_marker?.[m],3) }}</td><td>{{ fmt(s.offset_mm,3) }}</td><td>{{ fmt(s.absolute_sag_mm,3) }}</td><td>{{ fmt(s.mean_axial_tension_kN) }}</td><td>{{ fmt(s.horizontal_force_kN ?? (s.force_quantity ? null : s.cable_force_kN)) }}</td><td>{{ fmt(s.end_force_kN) }}</td><td><small v-if="!s.force_quantity" class="warn">旧记录仅有水平力 · </small><span :class="s.held?'warn':''">{{ s.source === 'initial_theoretical' ? '初始理论值·未更新' : s.held ? (s.static_valid ? '保持' : '本窗无效·保持') : '更新' }}</span><small v-if="s.source !== 'initial_theoretical' && s.age_s != null"> · {{ fmt(s.age_s,1) }} s 前</small><small v-if="s.held && s.updated_at != null"> · 更新于 {{ fmt(s.updated_at,1) }} s</small><small v-if="s.reason && !s.static_valid"> · {{ sagReason[s.reason] || s.reason }}</small></td></tr></template><tr v-if="!sagRows.some(([,v]) => entries(v.sag_forces).length)"><td class="empty" colspan="10">{{ replayTemperatureMode === 'historical' ? '暂无逐索垂度反算数据' : '等待有效模拟温度及首个完整窗口' }}</td></tr></tbody></table></div></section></template>
          </div>
        </div>
        <section v-if="isPole" class="panel"><h2>倾角趋势 <span class="muted">最近最多 1000 条后端快照</span></h2><Trend :lines="poleCurves" x-unit="s" y-unit="°"/></section>
        <template v-else><div class="trend-grid"><section class="panel"><h2>跨中竖向位移</h2><Trend :lines="shifts" x-unit="s" y-unit="mm"/></section><section class="panel"><h2>功率谱 <span class="muted">后端固定窗</span></h2><Trend :lines="spectra" x-unit="Hz" y-unit="功率" :empty="markerWindow?.fft_reason || '等待频谱数据'"/></section></div>
          <section class="panel"><h2>伸长法 <span class="chip">{{ elongation?.mode === 'live' ? '当前测量' : '视频时刻联动' }} · 单索平均轴向张力</span></h2><p class="muted">按整跨抛物线估算弧长变化，上拱与强振时仍按有效帧更新。弹性伸长相对当前温度自然长度，张力增量相对同温平衡张力。页面抽样显示，不参与告警。{{ replayTemperatureMode === 'historical' ? '视频位移已含热位移，不重复叠加。' : '模拟将视频位移作为同温平衡位置上的额外位移，同时重算垂度法完整窗，不改变历史频率。' }}</p><div v-if="media?.type === 'file'" class="analysis-head"><label>回放温度模式 <select v-model="replayTemperatureMode" @change="changeTemperatureMode"><option value="historical">历史记录（缺失用设计温度）</option><option value="current_air">当前气温模拟</option><option value="manual">手动温度模拟</option></select></label><form v-if="replayTemperatureMode === 'manual'" @submit.prevent="applyTemperature"><label>模拟温度 <input v-model.number="manualTemperatureInput" type="number" min="-90" max="100" step="0.1" required style="width:90px"> °C</label><button type="submit" class="plain">应用</button><small class="muted">已应用 {{ appliedTemperature }} °C</small></form></div><p v-if="replayTemperatureMode !== 'historical' && media?.type === 'file'" class="warn">模拟对照：非视频拍摄时的真实温度，不用于告警。</p><p v-if="elongationError" class="error" role="alert">{{ elongationError }}</p><p v-if="elongation" class="muted">计算温度 {{ fmt(elongation.temperature_c,1) }} °C · {{ temperatureLabels[elongation.temperature_basis] || elongation.temperature_basis }}</p><div class="table-wrap"><table><thead><tr><th>靶标</th><th>时刻 (s)</th><th>计算温度 (°C)</th><th>平均轴向张力 (kN)</th><th>张力增量 (kN)</th><th>绝对垂度 (mm)</th><th>状态</th><th>弹性伸长 (mm)</th><th>弧长增量 (mm)</th><th>当前估算弧长 (m)</th><th>温度修正自然长度 (m)</th><th>温度修正垂度 (mm)</th><th>温度修正弧长 (m)</th><th>同温平衡张力 (kN)</th><th>视频位移 (mm)</th><th>热位移 (mm)</th><th>额外位移 (mm)</th><th>初始自然长度 (m)</th><th>初始垂度 (mm)</th><th>初始弧长 (m)</th><th>视频零点</th></tr></thead>
<tbody><tr v-for="r of elongation?.cables || []" :key="r.pid"><th>{{ r.pid }}</th><td>{{ fmt(r.ts,2) }}</td><td>{{ fmt(r.calculation_temperature_c,1) }} · {{ r.temperature_basis?.startsWith('replay_') ? '模拟' : r.temperature_basis === 'air_temperature_proxy' ? '气温代理' : r.temperature_basis === 'recorded_temperature' ? '记录' : '假设' }}</td>
<td><strong>{{ fmt(r.mean_axial_tension_kN,3) }}</strong></td><td>{{ fmt(r.tension_increment_kN,4) }}</td><td>{{ fmt(r.absolute_sag_mm,3) }}</td><td :class="r.valid ? '' : 'warn'">{{ r.valid ? (r.signed_sag_mm < 0 ? '上拱' : r.signed_sag_mm > 0 ? '下垂' : '拉直') + ' · 估算' : sagReason[r.reason] || r.reason }}</td>
<td>{{ fmt(r.elastic_extension_mm,5) }}</td><td>{{ fmt(r.arc_increment_mm,5) }}</td><td>{{ fmt(r.arc_length_m,8) }}</td><td>{{ fmt(r.corrected_natural_length_m,8) }}</td><td>{{ fmt(r.corrected_sag_mm,3) }}</td><td>{{ fmt(r.corrected_arc_length_m,8) }}</td><td>{{ fmt(r.corrected_tension_kN,3) }}</td><td>{{ fmt(r.cum_dy_mm,3) }}</td><td>{{ fmt(r.thermal_shift_mm,3) }}</td><td>{{ fmt(r.extra_offset_mm,3) }}</td><td>{{ fmt(r.initial_natural_length_m,8) }}</td><td>{{ fmt(r.initial_sag_mm,3) }}</td><td>{{ fmt(r.initial_arc_length_m,8) }}</td><td>{{ r.zero_basis === 'air_temperature_proxy' ? '气温代理' : '设计温度假设' }} · {{ fmt(r.zero_sag_mm,3) }} mm</td></tr><tr v-if="!elongation?.cables?.length"><td colspan="21" class="empty">等待当前时刻的位移数据</td></tr></tbody></table></div><details><summary>历史离线汇总（与上方当前计算独立）</summary><template v-if="offline?.available"><p class="muted">单索平均轴向张力。历史回放 {{ offline.source }} · {{ offline.records }} 条 · {{ offline.shape_model }} · {{ offline.temperature_assumed ? '假设索温' : '输入索温' }} {{ val(offline.length_input?.cable_temperature_c) }} °C · {{ offline.shape_verified?'索形已验证':'索形未验证' }}</p><label>靶标 <select v-model="selectedReplay"><option value="all">全部</option><option v-for="[id] of entries(offline.cables)" :key="id">{{ id }}</option></select></label><div class="table-wrap"><table><thead><tr><th>靶标</th><th>有效 / 总条数</th><th>零点垂度 (mm)</th><th>均值 (kN)</th><th>最小 – 最大 (kN)</th><th>峰峰差 (kN)</th></tr></thead><tbody><tr v-for="[id,d] of replayRows" :key="id"><th>{{ id }}</th><td>{{ d.valid }} / {{ d.records }}</td><td>{{ fmt(offline.baselines?.[id]?.sag_mm,3) }}</td><td>{{ fmt(d.mean_kN,3) }}</td><td>{{ fmt(d.min_kN,3) }} – {{ fmt(d.max_kN,3) }}</td><td>{{ fmt(d.peak_to_peak_kN,3) }}</td></tr></tbody></table></div><details v-if="offline.window_comparisons?.length"><summary>查看历史固定窗对照</summary><div class="table-wrap"><table><thead><tr><th>跨</th><th>窗口（s）</th><th>单索伸长法均值（kN）</th><th>状态</th></tr></thead><tbody><tr v-for="w of offline.window_comparisons" :key="`${w.span_id}-${w.start_s}`"><td>{{ w.span_id }}</td><td>{{ fmt(w.start_s,1) }} – {{ fmt(w.end_s_exclusive,1) }}</td><td>{{ entries(w.elongation_per_cable).map(([k,v])=>`${k} ${fmt(v.mean_kN,3)}`).join(' / ') }}</td><td>{{ w.complete ? '完整窗' : '不完整末窗' }}</td></tr></tbody></table></div></details></template><p v-else class="empty">未加载历史离线汇总；不影响上方当前位移计算。</p></details></section>
        </template>
      </template>
      <template v-else-if="route.path === '/settings'">
        <p class="notice">当前为只读配置。设计温度是安装基准；区县气温仅代理索温，非钢索实测温度。</p>
        <div v-if="settings" class="trend-grid"><section class="panel"><h2>相机和子码流</h2><dl><dt>显示通道</dt><dd>{{ settings.stream.channel }}</dd><dt>显示帧率 (fps)</dt><dd>{{ settings.stream.fps }}</dd></dl><div class="table-wrap"><table><thead><tr><th>相机</th><th>分支</th><th>来源</th></tr></thead><tbody><tr v-for="c of settings.cameras" :key="c.id"><td>{{ c.id }}</td><td>{{ c.branch==='marker'?'支架':c.branch==='pole'?'立柱':val(c.branch) }}</td><td>{{ c.type==='stream'?'实时流':'本地文件' }}</td></tr></tbody></table></div></section>
        <section class="panel"><h2>索力输入参数</h2><dl><template v-for="[k,v] of entries(settings.static)" :key="k"><dt>{{ staticLabels[k] || k }}</dt><dd>{{ val(v) }}</dd></template></dl></section><section class="panel"><h2>频谱窗口</h2><dl><dt>固定窗长度 (s)</dt><dd>{{ val(settings.fft.window_s) }}</dd><dt>最短有效覆盖 (s)</dt><dd>{{ val(settings.fft.min_span_s) }}</dd><dt>最少样本</dt><dd>{{ val(settings.fft.min_samples) }}</dd><dt>信噪比门限</dt><dd>{{ val(settings.fft.snr) }}</dd></dl></section><section class="panel"><h2>跨与靶标映射</h2><div class="table-wrap"><table><thead><tr><th>跨</th><th>低侧</th><th>高侧</th><th>跨长 (m)</th></tr></thead><tbody><tr v-for="s in settings.spans" :key="s.id"><td>{{ s.id }}</td><td>{{ s.low }}</td><td>{{ s.high }}</td><td>{{ s.L_m }}</td></tr></tbody></table></div></section></div><p v-else class="empty">等待配置数据</p>
      </template>
      <template v-else-if="route.path === '/alarms'">
        <section class="panel"><div class="panel-head"><h2>告警记录</h2><label>类别 <select v-model="alarmFilter" @change="expanded=null"><option value="all">全部</option><option v-for="[k,v] of entries(labelType)" :key="k" :value="k">{{ v }}</option></select></label></div><div class="table-wrap"><table><thead><tr><th>触发时标 (原始)</th><th>类别</th><th>目标</th><th>等级</th><th>描述</th><th>操作</th></tr></thead><tbody><template v-for="(r,i) of alarmRows" :key="uid(r,i)"><tr><td>{{ fmt(r.ts,2) }}</td><td><span class="chip warn">{{ labelType[r.type] || r.type }}</span></td><td>{{ r.pid }}</td><td>{{ r.level }}</td><td>{{ r.detail || '—' }}</td><td><button class="plain" type="button" :aria-expanded="expanded===uid(r,i)" @click="expanded=expanded===uid(r,i)?null:uid(r,i)">{{ expanded===uid(r,i)?'收起':'详情' }}</button></td></tr><tr v-if="expanded===uid(r,i)"><td colspan="6" class="alarm-detail"><p>相机：{{ val(r.data?.cam_id) }} · 来源：{{ val(r.source) }}</p><div class="alarm-media"><a v-if="pathLink(r.original,true)" :href="pathLink(r.original,true)" target="_blank" rel="noopener">原始快照</a><a v-if="pathLink(r.snapshot,true)" :href="pathLink(r.snapshot,true)" target="_blank" rel="noopener">标注快照</a><video v-if="pathLink(r.clip)" :src="pathLink(r.clip)" controls preload="metadata"></video><span v-if="!pathLink(r.clip) && !pathLink(r.original,true) && !pathLink(r.snapshot,true)" class="muted">无可浏览的留存媒体</span></div></td></tr></template><tr v-if="!alarmRows.length"><td colspan="6" class="empty">{{ records ? '没有符合条件的告警' : '等待告警数据' }}</td></tr></tbody></table></div></section>
      </template>
    </main>
  </div>
</template>
