<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import NotificationSettings from './NotificationSettings.vue';
import AlarmActions from './AlarmActions.vue';
import Trend from './Trend.vue';
import OverviewTrends from './OverviewTrends.vue';
import LiveStream from './LiveStream.vue';
import BaseParameters from './BaseParameters.vue';
import AnalysisTasks from './AnalysisTasks.vue';
import AnalysisReplay from './AnalysisReplay.vue';
import RouteEditor from './RouteEditor.vue';
import ForceTemperature from './ForceTemperature.vue';
const props = defineProps({ pages: Array });
const previews = ref([]), fullSize = ref('');
const overviewConfig = shallowRef(null);
const gatewayName = id => state.value?.gateway_names?.[id]?.trim() || id;
const previewGateways = computed(() => {
  // 移除数据源后网关仍可能保留同名连接；总览优先展示当前数据源绑定的那一路。
  const linked = overviewConfig.value?.linked;
  if (!linked && !err.value) return [];
  const byName = new Map();
  for (const id of state.value?.gateways ?? []) {
    const name = gatewayName(id);
    const previous = byName.get(name);
    if (!previous || (linked?.has(id) && !linked.has(previous))) byName.set(name, id);
  }
  return [...byName.values()];
});
const visiblePreviews = computed(() => previews.value.filter(id => previewGateways.value.includes(id)));
function togglePreview(id) {
  previews.value = visiblePreviews.value.includes(id) ? visiblePreviews.value.filter(x => x !== id) : [...visiblePreviews.value, id];
  if (fullSize.value === id) fullSize.value = '';
}
function useSub(id) {
  return visiblePreviews.value.length > 1 && fullSize.value !== id && !!state.value?.substreams?.includes(id);
}
function onlineLabel(id) {
  const entry = state.value?.inventory?.devices.find(d => d.id === id);
  return entry ? (entry.online == null ? '检测中' : entry.online ? '主流就绪' : '主流离线') : '独立网关';
}
const route = useRoute(), router = useRouter();
const isInitial = computed(() => ['/pole', '/support'].includes(route.path) && route.query.view === 'init');
const library = computed(() => isInitial.value && route.query.library==='1');
const pinned = computed(() => ['/pole','/support'].includes(route.path) && typeof route.query.run==='string' ? route.query.run : '');
const runStates = {starting:'启动中', running:'分析中', stopping:'收尾中', completed:'已完成', stopped:'已停止', failed:'运行失败'};
function viewLink(path, init=false) {
  const query = route.path===path && !library.value ? {source:picked.value||undefined,run:pinned.value||undefined} : {};
  if (init) query.view='init';
  return {path,query};
}
function selectSource(event) {
  router.replace({path:route.path,query:{source:event.target.value||undefined, view:isInitial.value?'init':undefined}});
}
const navOpen = ref({ '/pole': true, '/support': true });
const initialRows = computed(() => [...(cam.value?.saved_init?.targets ?? [])].sort((a, b) => String(a.pid).localeCompare(String(b.pid), 'en', { numeric: true })));
const initialImage = computed(() => {
  const url = cam.value?.init_frame_url;
  return typeof url === 'string' && (url.startsWith('/api/baseline-image/') || url.startsWith('/api/route-image/')) ? url : null;
});
const title = '柔性光伏支架智慧监测系统';
const username = ref('admin'), password = ref(''), show = ref(false), busy = ref(false), loginError = ref('');
const authStatus = ref(null), confirmPassword = ref('');
const initializing = computed(() => authStatus.value?.configured === false);
async function loadAuthStatus() {
  authStatus.value = null;
  try { authStatus.value = await api('/api/auth/status'); }
  catch (e) { loginError.value = `无法读取登录状态：${e.message}，请刷新重试`; }
}
const state = shallowRef(null), records = shallowRef(null);
const err = ref(''), fileErr = ref(''), mediaErr = ref(false), fileTime = ref(null), picked = ref(''), historical = shallowRef(null);
const alarmFilter = ref('all'), handlingFilter = ref('all'), expanded = ref(null);
const weather = ref(null), environmentError = ref(''), regionOpen = ref(false);
const regions = ref([]), regionTrail = ref([]), environmentBusy = ref(false), elongation = shallowRef(null);
const savedSimulationTemperature = Number(localStorage.getItem('support_simulation_temperature_c') ?? 2);
const manualTemperatureInput = ref(Number.isFinite(savedSimulationTemperature) && savedSimulationTemperature >= -90 && savedSimulationTemperature <= 100 ? savedSimulationTemperature : 2);
const appliedTemperature = ref(manualTemperatureInput.value), elongationError = ref('');
const temperatureLabels = { air_temperature_proxy: '当地气温代理索温（非实测索温）', historical_design_assumption: '历史温度缺失，采用设计温度假设', weather_unavailable_design_assumption: '天气不可用或区县未选，设计温度假设', replay_current_air_simulation: '当前气温模拟 · 非拍摄时温度', replay_manual_simulation: '手动温度模拟 · 非拍摄时温度' };
function changeTemperatureMode() { elongation.value = null; readElongation(); }
function applyTemperature() {
  const t = manualTemperatureInput.value;
  if (typeof t !== 'number' || !Number.isFinite(t) || t < -90 || t > 100) { elongationError.value = '请输入 -90 至 100°C 的温度'; return; }
  appliedTemperature.value = t; localStorage.setItem('support_simulation_temperature_c', String(t)); elongationError.value = ''; changeTemperatureMode();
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
  if (route.path !== '/support' || isInitial.value || !camId.value || !forceSource.value) return;
  const seq = ++elongationSequence, id = camId.value;
  const q = new URLSearchParams({ cam: id });
  if (cam.value?.run_id) q.set('run_id', cam.value.run_id);
  if (pinned.value) q.set('pinned','1');
  if (forceSource.value === 'file') {
    if (fileTime.value !== null) q.set('t', fileTime.value.toFixed(3));
    q.set('temperature_mode', 'manual');
    q.set('temperature_c', String(appliedTemperature.value));
  }
  try { const result = await api('/api/environment/elongation?' + q); if (seq === elongationSequence && id === camId.value && route.path === '/support' && !isInitial.value) { elongation.value = result; elongationError.value = ''; } }
  catch (e) { if (seq === elongationSequence) { elongation.value = null; elongationError.value = e.message; } }
}
const fmt = (x, n = 2) => typeof x === 'number' && Number.isFinite(x) ? x.toFixed(n) : '—';
const val = x => x === null || x === undefined || x === '' ? '—' : x;
const entries = obj => Object.entries(obj ?? {});
const labelType = { pole: '立柱倾角', vibration: '支架振动', amplitude: '振幅', deflection: '挠度', cable: '索力（历史）' };
const forceState = { updated_model_estimate: '本窗估算', initial_theoretical: '初始理论值·未更新', held_previous_estimate: '保持上次估算', pending_production: '等待生产数据', disabled: '未启用' };
// 状态与原因的取值来源：utils/cable_force.py（SagForceState.update、force_status）
const sagRows = computed(() => forceSource.value === 'stream' ? spans.value : entries(elongation.value?.simulated_window?.spans));
const combinedForceRows = computed(() => {
  const frequency = Object.fromEntries(spans.value), mechanical = Object.fromEntries(sagRows.value);
  return [...new Set([...Object.keys(frequency), ...Object.keys(mechanical)])].sort().map(id => {
    const sides = entries(mechanical[id]?.sag_forces).sort(([a], [b]) => a.localeCompare(b, 'en', { numeric: true }));
    return { id, frequency: frequency[id] || {}, mechanical: mechanical[id] || {}, sides: sides.length ? sides : [['—', {}]] };
  });
});
const geometryRows = computed(() => [...(elongation.value?.cables || [])].sort((a, b) =>
  String(a.pid).localeCompare(String(b.pid), 'en', { numeric: true })));
const sagReason = { strong_vibration:'强振，恒载逆解暂停', load_anomaly:'荷载异常', mixed_reference:'窗口跨越位移零点', amplitude_unavailable:'振幅不可用', invalid_thermal_geometry:'温度或零点无效', stale_measurement:'测量已过期', missing_or_unmatched_baseline:'位移零点不匹配', outside_shallow_geometry_domain:'超出浅索范围', invalid_displacement:'无有效位移', invalid_static_measurement: '本窗静态测量无效', nonpositive_absolute_sag: '窗内曾上拱或拉直', within_deadband: '变化在死区内', outside_static_model_domain: '超出静力模型范围', static_inversion: '已反算更新' };
const glyphs = { data: 'M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0', analysis:'M4 4h16v16H4z M10 8l6 4-6 4z', overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z', pole: 'M5 21h14 M10 21l2-17 4 17 M8 7l4-3 4 3', support: 'M3 20V7m18 13V7M3 8q9 10 18 0M6 17h12', settings: 'M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4m-6 2v4', alarms: 'M6 16h12l-2-4V9a4 4 0 0 0-8 0v3zM10 20h4' };
let timer, routeEpoch = 0, fileSequence = 0, pageController, fileController, lastFileQuery = -Infinity;
async function api(url, opt = {}) {
  const r = await fetch(url, { cache: 'no-store', ...opt });
  const data = await r.json();
  if (!r.ok) {
    if (r.status === 401 && !url.startsWith('/api/auth/') && route.path !== '/login') {
      router.replace({ path: '/login', query: { next: route.fullPath } });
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
    const requested = typeof route.query.next === 'string' ? route.query.next : '/overview';
    const resolved = router.resolve(requested);
    const next = props.pages.some(p => p.path === resolved.path) ? resolved.fullPath : '/overview';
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
    // 每次进入总览读取一次基础参数和绑定关系，不随实时状态反复加载完整目录。
    if (path === '/overview' && !overviewConfig.value) {
      requests.push(api('/api/routes/list', { signal }).then(data => {
        if (epoch !== routeEpoch) return;
        overviewConfig.value = {
          windowSeconds: data.parameters.marker.fft.window_s,
          linked: new Set(data.routes.map(r => r.gateway).filter(Boolean)),
        };
      }));
    }
    if (path === '/support' && !isInitial.value) requests.push(readWeather());
    if (['/overview','/pole','/support'].includes(path)) {
      const endpoint = library.value ? `/api/state?baselines=${isPole.value?'pole':'marker'}`
        : pinned.value ? '/api/state?run_id='+encodeURIComponent(pinned.value) : '/api/state';
      requests.push(api(endpoint, { signal }).then(async v => {
        if (epoch !== routeEpoch) return;
        state.value = v;
        if(path==='/support'&&!isInitial.value){await nextTick();await readElongation()}
      }));
    }
    if (['/overview','/alarms'].includes(path)) requests.push(api('/api/records', { signal }).then(v => { if (epoch === routeEpoch) records.value = v; }));
    await Promise.allSettled(requests).then(results => { const failed = results.find(x => x.status === 'rejected'); if (failed) throw failed.reason; });
    if (epoch === routeEpoch) err.value = '';
  } catch (e) { if (epoch === routeEpoch && e.name !== 'AbortError') err.value = `数据请求失败：${e.message}。已显示的读数可能不是最新。`; }
  finally { if (epoch === routeEpoch && !library.value && ['/overview','/alarms','/support','/pole'].includes(path)) timer = setTimeout(() => refresh(epoch, path, signal), 1200); }
}
function resetFile() { elongationSequence++; elongation.value = null; elongationError.value = ''; fileSequence++; fileController?.abort(); fileTime.value = null; historical.value = null; lastFileQuery = -Infinity; fileErr.value = ''; mediaErr.value = false; }
function changePage(path) {
  clearTimeout(timer); pageController?.abort(); pageController = new AbortController();
  previews.value = []; fullSize.value = ''; state.value = null; overviewConfig.value = null;
  const epoch = ++routeEpoch; picked.value = library.value ? '' : String(route.query.source || ''); expanded.value = null; err.value = ''; loginError.value = ''; resetFile();
  if (path === '/login') { state.value = records.value = null; password.value = confirmPassword.value = ''; show.value = false; loadAuthStatus(); return; }
  refresh(epoch, path, pageController.signal);
}
watch(() => route.fullPath, () => {
  if (Object.hasOwn(navOpen.value, route.path)) navOpen.value[route.path] = true;
  changePage(route.path);
});
onMounted(() => changePage(route.path));
onBeforeUnmount(() => { routeEpoch++; clearTimeout(timer); pageController?.abort(); resetFile(); });
const isPole = computed(() => route.path === '/pole');
const root = computed(() => state.value?.[isPole.value ? 'pole' : 'marker']);
const cams = computed(() => root.value?.cams ?? {});
const camId = computed(() => picked.value ? (Object.hasOwn(cams.value,picked.value) ? picked.value : null) : root.value?.cam_id);
const cam = computed(() => camId.value ? cams.value[camId.value] : null);
const rawView = ref(false);
const analysisImage = computed(() => cam.value?.analysis_url?.startsWith('/api/route-image/') ? cam.value.analysis_url : null);
const showSnapshot = computed(() => !!cam.value?.run_id && !rawView.value);
const rawAvailable = computed(() => !!cam.value?.raw_source || (cam.value?.source?.type==='stream' && ['starting','running','stopping'].includes(cam.value?.run_status)));
function switchMedia(){ resetFile(); rawView.value=!rawView.value; readElongation(); }
watch([camId, () => cam.value?.run_id], () => { rawView.value=false; resetFile(); });
watch(rawAvailable, ok => { if (!ok) rawView.value=false; });
watch([analysisImage,initialImage], () => {if(showSnapshot.value || isInitial.value) mediaErr.value=false});
// 原画回放与受管分析快照分开；不将项目 output 目录中的旧视频作为兜底。
const media = computed(() => showSnapshot.value ? null : cam.value?.raw_source || (cam.value?.source?.type==='stream' ? cam.value.source : null));
const forceSource = computed(() => cam.value?.source?.type === 'stream' ? 'stream' :
  (cam.value?.source?.type?.startsWith('file') || cam.value?.raw_source?.type === 'file') ? 'file' : null);
const mediaKind = computed(() => showSnapshot.value ? '算法标注快照' : media.value?.type === 'stream' ? '实时原始画面' : '原始录像');
async function videoTime(e, force = false) {
  if (media.value?.type!=='file' || !e.target.isConnected) return;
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
    if (cam.value?.run_id) q.set('run_id', cam.value.run_id);
    if (pinned.value) q.set('pinned','1');
    const w = await api(`/api/marker_window?${q}`, { signal: fileController.signal });
    if (seq === fileSequence && w.cam_id === camId.value && w.run_id === cam.value?.run_id && route.path === '/support') { historical.value = w; fileErr.value = ''; }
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
const peak = computed(() => {
  let best=null;
  for (const frame of cam.value?.timeline??[]) for (const [id,row] of entries(frame.poles)) {
    if (['INVALID','MISSING'].includes(row.status) || !Number.isFinite(row.delta_lr_deg)) continue;
    const value=Math.abs(row.delta_lr_deg);
    if (!best || best.value<value) best={value,id,ts:frame.ts};
  }
  return best;
});
const poleCurves = computed(() => {
  const series = new Map();
  const timeline = cam.value?.timeline ?? [];
  const visible = media.value?.type === 'file'
    ? timeline.filter(f => Number.isFinite(f.ts) && f.ts <= (fileTime.value ?? 0))
    : timeline;
  for (const f of visible.slice(-1000)) {
    if (!Number.isFinite(f.ts)) continue;
    for (const [id, p] of entries(f.poles)) {
      for (const [key, name] of [['delta_lr_deg', '相对倾角变化']]) {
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
const handling = r => !r.actions ? '仅查看' : r.actions.resolve ? '已处置' : r.actions.ack ? '已确认' : '待确认';
const recentAlarms = computed(() => (records.value?.records ?? []).slice().reverse());
const openAlarmCount = computed(() => recentAlarms.value.filter(r => r.actions && !r.actions.resolve).length);
const alarmRows = computed(() => recentAlarms.value.filter(r =>
  (alarmFilter.value === 'all' || r.type === alarmFilter.value) &&
  (handlingFilter.value === 'all' || handling(r) === handlingFilter.value)));
const uid = (r, i) => r.actions ? `${r.data.run}-${r.id}` : `${r.id}-${i}`;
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
      <nav aria-label="监测菜单"><template v-for="p of pages" :key="p.path">
        <div v-if="['/pole','/support'].includes(p.path)" class="nav-group">
          <button type="button" class="nav-parent" :class="{ 'section-active': route.path === p.path }" :aria-expanded="navOpen[p.path]" :aria-controls="`nav-${p.icon}`" @click="navOpen[p.path] = !navOpen[p.path]"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path :d="glyphs[p.icon]"/></svg>{{ p.label }}<span class="nav-chevron" aria-hidden="true">{{ navOpen[p.path] ? '▾' : '▸' }}</span></button>
          <div v-show="navOpen[p.path]" :id="`nav-${p.icon}`" class="nav-children">
            <RouterLink :to="viewLink(p.path,true)" :class="{ 'sub-active': route.path === p.path && isInitial }" :aria-current="route.path === p.path && isInitial ? 'page' : undefined">初始画面</RouterLink>
            <RouterLink :to="viewLink(p.path)" :class="{ 'sub-active': route.path === p.path && !isInitial }" :aria-current="route.path === p.path && !isInitial ? 'page' : undefined">实时分析</RouterLink>
          </div>
        </div>
        <RouterLink v-else :to="p.path"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path :d="glyphs[p.icon]"/></svg>{{ p.label }}</RouterLink>
      </template></nav>
      <div class="side-foot"><span>管理员 · admin</span><button class="plain" @click="logout">退出登录</button></div>
    </aside>
    <main class="workspace"><header class="top"><div><div class="crumb">{{ title }}</div><h1>{{ route.meta.label }}{{ ['/pole','/support'].includes(route.path) ? (isInitial ? ' · 初始画面' : ' · 实时分析') : '' }}</h1></div><time v-if="timeLabel">{{ timeLabel }}</time></header>
      <p v-if="err" class="notice error" role="alert">{{ err }}</p>
      <div v-if="isPole || route.path==='/support'" class="analysis-head run-picker">
        <template v-if="library">
          <label v-if="cam">已入库基准
            <select :value="camId" @change="picked=$event.target.value"><option v-for="[id,c] of entries(cams)" :key="id" :value="id">{{c.name}} · {{c.saved_init.created_at||'时间未知'}}</option></select>
          </label>
          <span class="muted">只读查看数据库基准，不是实时结果</span>
          <RouterLink :to="{path:route.path,query:{view:'init'}}">返回运行画面</RouterLink>
        </template>
        <template v-else-if="state && cam">
          <label v-if="!pinned">摄像头 / 视频文件
            <select :value="picked" @change="selectSource"><option value="">自动 · 优先运行中，其次最近启动</option><option v-for="[id,c] of entries(cams)" :key="id" :value="id">{{ c.name || id }} · {{ runStates[c.run_status] }}</option></select>
          </label>
          <strong>{{cam.name || camId}}</strong><span v-if="cam.location">{{cam.location}}</span>
          <span class="chip">{{runStates[cam.run_status]}}</span><span class="muted">{{pinned?'指定运行':'启动时间'}} · {{new Date(cam.run_started*1000).toLocaleString()}}</span>
        </template>
        <RouterLink v-if="isInitial&&!library" :to="{path:route.path,query:{view:'init',library:'1'}}">查看已入库基准</RouterLink>
        <span v-if="!library&&(pinned||picked)"><RouterLink :to="{path:route.path,query:{view:isInitial?'init':undefined}}">返回最新运行</RouterLink></span>
        <RouterLink to="/analysis">算法分析 →</RouterLink>
      </div>
      <template v-if="route.path === '/overview'">
        <div class="stats">
          <article v-for="[key, name, dest] in [['pole','立柱监测','/pole'],['marker','支架监测','/support']]" :key="key" class="panel"><span class="muted">{{ name }}</span><strong>{{ state ? Object.keys(state[key]?.cams ?? {}).length : '—' }} <small>路有运行记录</small></strong><RouterLink :to="dest">进入分析</RouterLink></article>
          <article class="panel"><span class="muted">告警留存</span><strong>{{ records ? records.records.length : '—' }} <small>条</small></strong><RouterLink to="/alarms">查看记录</RouterLink></article>
          <article class="panel"><span class="muted">支架分析配置</span><strong v-if="overviewConfig">{{ overviewConfig.windowSeconds }} <small>s 固定窗</small></strong><strong v-else>—</strong><RouterLink to="/settings">查看参数</RouterLink></article>
        </div>
        <OverviewTrends :api="api" />
        <section v-if="previewGateways.length" class="panel">
          <h2>网关预览 <small class="muted">{{ visiblePreviews.length }} / 4 · 多画面优先使用子码流</small></h2>
          <button v-for="id in previewGateways" :key="id" class="plain" :disabled="visiblePreviews.length >= 4 && !visiblePreviews.includes(id)" @click="togglePreview(id)">{{ visiblePreviews.includes(id) ? '关闭' : '预览' }} · {{ gatewayName(id) }} · {{onlineLabel(id)}}</button>
          <div class="camera-grid">
            <div v-for="id in visiblePreviews" :key="id" :class="{ enlarged: fullSize===id }">
              <div class="camera-title"><b>{{gatewayName(id)}}</b><button v-if="visiblePreviews.length>1" class="plain" @click="fullSize=fullSize===id?'':id">{{fullSize===id?'还原':'放大看主流'}}</button></div>
              <LiveStream :key="id + ':' + useSub(id)" :camera="id" :sub="useSub(id)"/>
            </div>
          </div>
        </section>
        <section class="panel"><h2>监测通道</h2><div class="table-wrap"><table><thead><tr><th>分支</th><th>相机</th><th>视频来源</th><th>最近帧号</th></tr></thead><tbody><template v-for="[branch,name] in [['pole','立柱'],['marker','支架']]" :key="branch"><tr v-for="[id,d] of entries(state?.[branch]?.cams)" :key="id"><td>{{ name }}</td><td>{{ d.name || id }}</td><td>{{ d.source?.type === 'stream' ? (d.source.gateway ? '网关主码流' : '实时视频') : '本地文件' }}</td><td>{{ val(d.frame_id) }}</td></tr></template><tr v-if="!state?.pole && !state?.marker"><td colspan="4" class="empty">{{ state ? '暂无运行记录，请先在算法分析启动任务' : '等待后端数据' }}</td></tr></tbody></table></div></section>
        <section class="panel"><h2>近期告警</h2><ul v-if="recentAlarms.length" class="events"><li v-for="(r,i) of recentAlarms.slice(0,5)" :key="uid(r,i)"><span class="chip warn">{{ labelType[r.type] }}</span><b>{{ r.pid }}</b><span>{{ r.detail || '无附加描述' }}</span></li></ul><p v-else class="empty">{{ records ? '暂无告警留存' : '等待告警数据' }}</p></section>
      </template>
      <section class="panel empty" v-else-if="(isPole||route.path==='/support') && !cam">
        {{!state?'正在读取分析结果…':library?'暂无已入库基准。':pinned||picked?'该运行不存在、已清除或任务类型不匹配。':isInitial?'暂无运行记录。已清除运行的初始图片可从上方「查看已入库基准」打开。':'暂无该类型的运行记录，请在算法分析中启动任务。'}}
      </section>
      <template v-else-if="isInitial">
        <div class="analysis-head"><span class="chip">{{cam.asset_count ? `基准已入库 · ${cam.asset_count} 个文件` : cam.saved_init?.initialized ? '已生成初始化文件 · 尚未入库' : '暂无初始化基准'}}</span>
          <a v-if="cam.original_url" :href="cam.original_url" target="_blank" rel="noopener">查看未标注首帧 ↗</a>
        </div>
        <div class="initial-layout">
          <section class="panel"><h2>{{ isPole ? '立柱' : '支架' }}初始画面</h2><div class="video-box"><img v-if="initialImage && !mediaErr" :key="`${camId}-${initialImage}`" :src="initialImage" alt="相机保存的初始化画面" @error="mediaErr=true"><div v-else class="empty">{{ mediaErr ? '初始化图片读取失败' : '尚未保存初始化图片' }}<button v-if="mediaErr" class="plain" @click="mediaErr=false">重试</button></div></div><p class="muted">{{ cam?.name || camId || '未配置相机' }} · init/init_frame.jpg</p></section>
          <section class="panel"><h2>初始化状态</h2><p class="muted">保存时间：{{ val(cam?.saved_init?.created_at) }}</p><p class="muted">基准目标：{{ initialRows.length }} 个 · init/init_state.json</p>
            <div v-if="isPole" class="table-wrap"><table><thead><tr><th>立柱</th><th>左右 (°)</th><th>前后 (°)</th><th>总倾角 (°)</th><th>质量</th></tr></thead><tbody><tr v-for="r of initialRows" :key="r.pid"><th>{{ r.pid }}</th><td>{{ fmt(cam?.init?.[r.pid]?.lr_init,3) }}</td><td>{{ cam?.fb_supported ? fmt(cam?.init?.[r.pid]?.fb_init,3) : '不支持' }}</td><td>{{ fmt(cam?.init?.[r.pid]?.total_init,3) }}</td><td>{{ fmt(r.quality,3) }}</td></tr><tr v-if="!initialRows.length"><td colspan="5" class="empty">暂无保存的立柱初始化基准</td></tr></tbody></table></div>
            <div v-else class="table-wrap"><table><thead><tr><th>靶标</th><th>固定模板</th><th>初始中心 X (px)</th><th>初始中心 Y (px)</th><th>像素比例 (mm/px)</th></tr></thead><tbody><tr v-for="r of initialRows" :key="r.pid"><th>{{ r.pid }}</th><td><a v-if="r.template_url" :href="r.template_url" target="_blank" rel="noopener"><img width="56" height="56" :src="r.template_url" :alt="r.pid+' 固定模板'"></a><span v-else>—</span></td><td>{{ fmt(r.baseline?.center?.[0],3) }}</td><td>{{ fmt(r.baseline?.center?.[1],3) }}</td><td>{{ fmt(r.baseline?.mm_per_px,5) }}</td></tr><tr v-if="!initialRows.length"><td colspan="5" class="empty">暂无保存的靶标初始化基准</td></tr></tbody></table></div>
          </section>
        </div>
      </template>
      <template v-else-if="isPole || route.path === '/support'">
        <div class="analysis-head"><div v-if="!isPole" class="environment-control"><button class="plain" type="button" :aria-expanded="regionOpen" @click="regionOpen ? regionOpen=false : openRegions()">{{ weather?.location?.fullname || '江苏省 / 徐州市（请选择区县）' }} ▾</button><span>{{ weather?.available ? `${fmt(weather.temperature_c,1)} °C` : '气温暂不可用' }}</span><small class="muted">{{ weather?.observed_at ? `腾讯位置服务 · ${weather.observed_at}` : weather?.error }}</small><div v-if="regionOpen" class="panel region-menu"><button class="plain" @click="openRegions()">全国</button><button v-for="(r,i) of regionTrail" :key="r.id" class="plain" @click="openRegions(r.id,regionTrail.slice(0,i+1))"> / {{ r.fullname }}</button><p v-if="environmentBusy">正在读取地区…</p><div class="region-options"><button v-for="r of regions" :key="r.id" class="plain" :disabled="environmentBusy" @click="pickRegion(r)">{{ r.fullname }}</button></div><p v-if="environmentError" class="error">{{ environmentError }}</p></div></div></div>
        <p v-if="!isPole && environmentError && !regionOpen" class="error">{{ environmentError }}</p>
        <div class="analysis-grid" :class="{ 'support-layout': !isPole }">
          <section class="panel"><h2>{{ isPole ? '立柱' : '支架' }}画面 <small class="muted">{{ mediaKind }}</small>
            <button class="plain" v-if="rawAvailable" @click="switchMedia">{{showSnapshot?(cam.raw_source?'回放原视频':'查看实时原画'):'返回分析快照'}}</button>
          </h2><div class="video-box">
          <img v-if="showSnapshot&&analysisImage&&!mediaErr" :src="analysisImage" alt="本次运行算法标注快照" @error="mediaErr=true">
          <AnalysisReplay v-else-if="media?.type === 'file'" :key="[cam?.run_id, media.media].join(':')"
            :src="media.media" :run="cam?.run_id" :api="api" @time="videoTime"/>
          <LiveStream v-else-if="media?.gateway" :key="media.gateway" :camera="media.gateway"/><img v-else-if="media?.type === 'stream' && !mediaErr" :key="media.media" :src="media.media" alt="相机原始画面" @error="mediaErr=true"><div v-else class="empty">{{ mediaErr ? '画面暂不可用' : showSnapshot ? (['starting','running'].includes(cam.run_status)?'等待算法生成标注快照…':'本次运行没有可用的标注快照') : '暂无原始画面' }} <button v-if="mediaErr" class="plain" @click="mediaErr=false">重试</button></div></div><p class="muted">{{ cam?.name || camId || '未配置相机' }}<template v-if="fileTime !== null"> · 播放 {{ fmt(fileTime,1) }} s</template><template v-else> · 最新测量帧 {{ val(cam?.frame_id) }}</template></p><p v-if="fileErr" class="error" role="alert">{{ fileErr }}</p></section>
          <div class="metrics">
            <template v-if="isPole"><section class="panel"><h2>当前倾角</h2><p class="muted">{{ poleSnap ? `视频对应帧 ${poleSnap.frame_id}` : '后端最近测量' }} · 单位 °</p>
              <p v-if="peak" class="muted">本次左右倾角变化峰值 · {{peak.id}} · {{fmt(peak.value,3)}}°（{{fmt(peak.ts,1)}} s）</p>
              <div class="table-wrap"><table><thead><tr><th>立柱</th><th>左右变化</th><th>前后</th><th>总倾角</th><th>总倾角变化</th><th>前后变化</th><th>状态</th><th>阈值状态</th></tr></thead><tbody><tr v-for="[id,p] of entries(poleRows)" :key="id"><th>{{ id }}</th><td>{{ fmt(p.delta_lr_deg,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.fb_deg,3) : '不支持' }}</td><td>{{ fmt(p.total_deg,3) }}</td><td>{{ fmt(p.delta_total_deg,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.delta_fb_deg,3) : '不支持' }}</td><td>{{ val(p.status) }}</td><td :class="p.alarm?'warn':''">{{ ['INVALID','MISSING'].includes(p.status) ? '无效测量' : p.alarm ? (p.exceeded?.join('、')||'')+'超限' : '未超限' }}</td></tr><tr v-if="!entries(poleRows).length"><td class="empty" colspan="8">暂无对应立柱测量</td></tr></tbody></table></div></section>
            <section class="panel"><h2>初始化基准</h2><div class="table-wrap"><table><thead><tr><th>立柱</th><th>左右 (°)</th><th>前后 (°)</th><th>总倾角 (°)</th></tr></thead><tbody><tr v-for="[id,p] of entries(cam?.init)" :key="id"><td>{{ id }}</td><td>{{ fmt(p.lr_init,3) }}</td><td>{{ cam?.fb_supported ? fmt(p.fb_init,3) : '不支持' }}</td><td>{{ fmt(p.total_init,3) }}</td></tr><tr v-if="!entries(cam?.init).length"><td class="empty" colspan="4">暂无基准</td></tr></tbody></table></div></section></template>
            <template v-else>
              <div class="support-charts"><section class="panel"><h2>跨中竖向位移</h2><Trend :lines="shifts" x-unit="s" y-unit="mm"/></section><section class="panel"><h2>功率谱 <span class="muted">后端固定窗</span></h2><Trend :lines="spectra" x-unit="Hz" y-unit="功率" :empty="markerWindow?.fft_reason || '等待频谱数据'"/></section></div>
            </template>
          </div>
            <section v-if="!isPole" class="panel support-forces">
              <ForceTemperature v-if="forceSource" v-model:input="manualTemperatureInput" :applied="appliedTemperature" :live="forceSource === 'stream'" @apply="applyTemperature" />
              <h2>振动频率和力学模型索力计算 <span class="chip">{{ forceSource === 'stream' ? '实时采集 · 生产窗口' : forceSource === 'file' ? '手动温度模拟 · 最近完整窗' : '等待数据源' }}</span></h2><p class="muted">{{ markerWindow?.t1 == null ? '频率窗口累积中' : `频率窗 ${fmt(markerWindow?.t0,1)} – ${fmt(markerWindow?.t1,1)} s` }} · 频率为双索水平力，力学模型为单索平均张力。温度模拟不改写原频谱。</p>
            <div class="table-wrap"><table class="combined-force-table"><thead><tr class="force-groups"><th colspan="4">振动频率 · 双索等效水平力</th><th colspan="7">力学模型 · 单索平均轴向张力</th></tr><tr><th>跨</th><th>识别频率 (Hz)</th><th>力学模型引导频率 (Hz)</th><th>双索等效水平力 (kN)</th><th>跨 / 靶标</th><th>温度 (°C)</th><th title="当前固定窗口内去趋势及滤波后的半峰峰振幅，非全历史最大值">最大振幅 (mm)</th><th>下沉 (mm)</th><th>绝对垂度 (mm)</th><th>平均轴向张力 (kN)</th><th>状态</th></tr></thead><tbody><template v-for="group of combinedForceRows" :key="group.id"><tr v-for="([m,s],index) of group.sides" :key="m">
<template v-if="index === 0"><th :rowspan="group.sides.length">{{ group.id }}</th><td :rowspan="group.sides.length"><strong>{{ fmt(group.frequency.f1_hz,4) }}</strong></td><td :rowspan="group.sides.length">{{ fmt(group.frequency.sag_selected_frequency_hz,4) }}<small class="force-note">理论参考：{{ fmt(group.frequency.sag_formula_reference_hz,4) }} Hz · 原频谱记录</small></td><td :rowspan="group.sides.length">{{ fmt(group.frequency.cable_force_kN,3) }}</td></template>
<th>{{ group.id }} / {{ m }}</th><td>{{ fmt(s.calculation_temperature_c,1) }} {{ s.simulated ? '模拟' : s.temperature_basis === 'air_temperature_proxy' ? '气温代理' : s.temperature_basis ? '假设' : '' }}</td><td>{{ fmt(s.amplitude_mm ?? group.mechanical.amp_by_marker?.[m],3) }}</td><td>{{ fmt(s.offset_mm,3) }}</td><td>{{ fmt(s.absolute_sag_mm,3) }}</td><td>{{ fmt(s.mean_axial_tension_kN) }}</td><td><small v-if="!s.force_quantity" class="warn">旧记录仅有水平力 · </small><span :class="s.held?'warn':''">{{ s.source === 'initial_theoretical' ? '初始理论值·未更新' : s.held ? (s.static_valid ? '保持' : '本窗无效·保持') : '更新' }}</span><small v-if="s.source !== 'initial_theoretical' && s.age_s != null"> · {{ fmt(s.age_s,1) }} s 前</small><small v-if="s.held && s.updated_at != null"> · 更新于 {{ fmt(s.updated_at,1) }} s</small><small v-if="s.reason && !s.static_valid"> · {{ sagReason[s.reason] || s.reason }}</small></td></tr></template><tr v-if="!combinedForceRows.length"><td class="empty" colspan="11">{{ forceSource === 'stream' ? '暂无逐索实时窗口数据' : forceSource === 'file' ? '等待有效模拟温度及首个完整窗口' : '等待数据源' }}</td></tr></tbody></table></div></section>
        </div>
        <section v-if="isPole" class="panel"><h2>倾角趋势 <span class="muted">{{ media?.type === 'file' ? '随视频播放 · 相对倾角变化' : '相对倾角变化 · 最近最多 1000 条快照' }}</span></h2><Trend :lines="poleCurves" x-unit="s" y-unit="°"/></section>
        <template v-else>
          <section class="panel support-geometry"><h2>几何模型索力计算 <span class="chip">{{ forceSource === 'stream' ? '实时采集' : forceSource === 'file' ? '手动温度模拟' : '等待数据源' }} · 单索平均轴向张力</span></h2><p class="muted">抛物线索形估算，不参与告警。{{ forceSource === 'file' ? '模拟将录像位移作为相对同温平衡位置的偏移。' : '实测位移以靶标初始化位置为零。' }}向下为正、向上为负。</p>
          <p v-if="elongationError" class="error">{{ elongationError }}</p><p v-if="elongation" class="muted">计算温度 {{ fmt(elongation.temperature_c,1) }} °C · {{ temperatureLabels[elongation.temperature_basis] || elongation.temperature_basis }}</p><div class="table-wrap"><table class="geometry-table"><thead><tr class="geometry-groups"><th scope="colgroup" colspan="3">测量信息</th><th scope="colgroup" colspan="3">初始状态 · 设计温度</th><th scope="colgroup" colspan="4">温度修正状态 · 同温平衡</th><th scope="colgroup" colspan="6">当前状态 · 模型估算</th></tr><tr><th>靶标</th><th>时刻 (s)</th><th>计算温度 (°C)</th><th>初始自然长度 (m)</th><th>初始垂度 (mm)</th><th>初始弧长 (m)</th><th>温度修正自然长度 (m)</th><th>温度修正垂度 (mm)</th><th>温度修正弧长 (m)</th><th>温度修正张力 (kN)</th><th :title="forceSource === 'file' ? '模拟：相对同温平衡位置' : '实测：相对相机初始化位置'">竖向位移 (mm)</th><th>绝对垂度 (mm)</th><th title="基于整跨抛物线索形的模型估算值">弧长 (m)</th><th title="当前估算弧长减去同温平衡弧长，不是减初始弧长">弧长增量 (mm)</th><th>弹性伸长 (mm)</th><th>平均轴向张力 (kN)</th></tr></thead>
<tbody><tr v-for="r of geometryRows" :key="r.pid">
<th>{{ r.pid }}</th><td>{{ fmt(r.ts,2) }}</td><td>{{ fmt(r.calculation_temperature_c,1) }} · {{ r.temperature_basis?.startsWith('replay_') ? '模拟' : r.temperature_basis === 'air_temperature_proxy' ? '气温代理' : r.temperature_basis === 'recorded_temperature' ? '记录' : '假设' }}</td>
<td>{{ fmt(r.initial_natural_length_m,8) }}</td><td>{{ fmt(r.initial_sag_mm,3) }}</td><td>{{ fmt(r.initial_arc_length_m,8) }}</td>
<td>{{ fmt(r.corrected_natural_length_m,8) }}</td><td>{{ fmt(r.corrected_sag_mm,3) }}</td><td>{{ fmt(r.corrected_arc_length_m,8) }}</td><td>{{ fmt(r.corrected_tension_kN,3) }}</td>
<td>{{ fmt(r.cum_dy_mm,3) }}</td><td>{{ fmt(r.absolute_sag_mm,3) }}</td><td>{{ fmt(r.arc_length_m,8) }}</td><td>{{ fmt(r.arc_increment_mm,5) }}</td><td>{{ fmt(r.elastic_extension_mm,5) }}</td>
<td><strong v-if="r.valid">{{ fmt(r.mean_axial_tension_kN,3) }}</strong><small v-else class="warn">{{ sagReason[r.reason] || r.reason || '无有效测量' }}</small></td>
</tr><tr v-if="!geometryRows.length"><td colspan="16" class="empty">等待当前时刻的位移数据</td></tr></tbody></table></div>
          </section>
        </template>
      </template>
      <BaseParameters v-else-if="route.path === '/settings'" :api="api" :post="post" />
      <RouteEditor v-else-if="route.path === '/data'" :api="api" :post="post" />
      <AnalysisTasks v-else-if="route.path === '/analysis'" :api="api" :post="post" />
      <template v-else-if="route.path === '/alarms'">
        <NotificationSettings :api="api" :post="post" />
        <section class="panel"><div class="panel-head"><h2>告警记录 <small v-if="records">近期未处置 {{ openAlarmCount }} 条</small></h2>
          <label>状态 <select v-model="handlingFilter" @change="expanded=null">
            <option value="all">全部</option>
            <option v-for="status in ['待确认','已确认','已处置','仅查看']" :key="status">{{ status }}</option>
          </select></label>
          <label>类别 <select v-model="alarmFilter" @change="expanded=null"><option value="all">全部</option><option v-for="[k,v] of entries(labelType)" :key="k" :value="k">{{ v }}</option></select></label></div><div class="table-wrap"><table><thead><tr><th>判警时间（北京时间）</th><th>类别</th><th>目标</th><th>等级</th><th>描述</th><th>处置状态</th><th>操作</th></tr></thead><tbody><template v-for="(r,i) of alarmRows" :key="uid(r,i)"><tr><td>{{ r.alarm_time || '原始时标：'+fmt(r.ts,2) }}<br><small class="muted">{{r.source}}</small></td><td><span class="chip warn">{{ labelType[r.type] || r.type }}</span></td><td>{{ r.pid }}</td><td><span v-if="r.severity" class="chip" :class="{error:r.level===3,warn:r.level===2}">{{r.severity}}</span><template v-else>{{r.level}}</template></td><td>{{ r.detail || '—' }}</td><td>{{ handling(r) }}</td><td><button class="plain" type="button" :aria-expanded="expanded===uid(r,i)" @click="expanded=expanded===uid(r,i)?null:uid(r,i)">{{ expanded===uid(r,i)?'收起':'详情' }}</button></td></tr><tr v-if="expanded===uid(r,i)"><td colspan="7" class="alarm-detail"><p>{{ r.source==='文件回放' ? '视频名称' : '相机名称' }}：{{ r.source_name || val(r.data?.cam_id) }} · 来源：{{ val(r.source) }}</p>
          <AlarmActions v-if="r.actions && r.data?.run" :record="r" :post="post" />
          <div class="alarm-media"><a v-if="r.picture" :href="r.picture" target="_blank" rel="noopener"><img :src="r.picture" alt="报警标注图" style="max-width:100%;width:640px"></a><a v-if="pathLink(r.original,true)" :href="pathLink(r.original,true)" target="_blank" rel="noopener">原始快照</a><a v-if="pathLink(r.snapshot,true)" :href="pathLink(r.snapshot,true)" target="_blank" rel="noopener">标注快照</a><video v-if="pathLink(r.clip)" :src="pathLink(r.clip)" controls preload="metadata"></video><span v-if="!r.picture && !pathLink(r.clip) && !pathLink(r.original,true) && !pathLink(r.snapshot,true)" class="muted"> {{ r.evidence_reason === "candidate_unreadable" ? "候选图片无法读取" : r.evidence_reason === "candidate_missing" ? "没有对应帧的候选图片" : "无可浏览的留存媒体" }}</span></div></td></tr></template><tr v-if="!alarmRows.length"><td colspan="7" class="empty">{{ records ? '没有符合条件的告警' : '等待告警数据' }}</td></tr></tbody></table></div></section>
      </template>
    </main>
  </div>
</template>
