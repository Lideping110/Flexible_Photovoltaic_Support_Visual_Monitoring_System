<script setup>
import {computed, onBeforeUnmount, onMounted, ref, shallowRef} from 'vue';
import Trend from './Trend.vue';
const props=defineProps({api:Function});
const runs=shallowRef([]), recent=ref(false), error=ref(''), loaded=ref(false), selected=ref('');
const axes=ref({});
const status={starting:'启动中',running:'分析中',stopping:'停止中',completed:'已完成',stopped:'已停止',failed:'失败'};
const visible=computed(()=>runs.value.filter(r=>!selected.value||r.run===selected.value));
let timer,request;
async function refresh(){
 clearTimeout(timer);request?.abort();
 const controller=new AbortController();request=controller;
 try{
  const old=new Map(runs.value.map(r=>[r.run,r]));
  const known=Object.fromEntries(runs.value.map(r=>[r.run,r.cursor]));
  const data=await props.api('/api/routes/overview-trends',{method:'POST',signal:controller.signal,
   headers:{'Content-Type':'application/json'},body:JSON.stringify({recent:recent.value,known})});
  if(request!==controller)return;
  runs.value=data.runs.map(r=>({...r,series:r.series??old.get(r.run)?.series??{}}));
  if(!runs.value.some(r=>r.run===selected.value))selected.value='';
  axes.value=Object.fromEntries(runs.value.map(r=>[r.run,axes.value[r.run]||'lr']));
  error.value='';loaded.value=true;
 }catch(e){if(request===controller)error.value=e.message}
 finally{if(request===controller)timer=setTimeout(refresh,4000)}
}
onMounted(refresh);
onBeforeUnmount(()=>{clearTimeout(timer);request?.abort();request=null});
</script>
<template>
<section class="panel management overview-trends">
 <div class="bar">
  <h2>分析历史曲线</h2>
  <div class="actions">
   <label class="tick"><input type="checkbox" v-model="recent" @change="refresh">包含已结束的数据源（每路最近一次）</label>
   <select v-if="runs.length" aria-label="筛选趋势数据源" v-model="selected"><option value="">全部数据源（{{runs.length}}）</option><option v-for="r in runs" :key="r.run" :value="r.run">{{r.name}}</option></select>
  </div>
 </div>
 <p v-if="error" class="error" role="alert">历史曲线更新失败：{{error}}。已显示的曲线可能不是最新数据。</p>
 <p v-else-if="!loaded" class="muted">正在读取数据库…</p>
 <p v-else-if="!runs.length" class="muted">{{recent?'暂无运行记录。':'暂无正在分析的数据源。可勾选上方选项查看各路最近一次运行，或前往'}} <RouterLink v-if="!recent" to="/analysis">算法分析</RouterLink></p>
 <p v-if="runs.length" class="muted">从本次分析起点到最新入库结果 · 横轴为采集或视频时间（秒） · 每 4 秒更新 · 无效数据留空</p>
 <article v-for="r in visible" :key="r.run" class="section">
  <div class="bar"><div><h3>{{r.name}} <span class="chip">{{status[r.status]||r.status}}</span></h3>
   <small>{{r.task==='pole'?'立柱分析':'支架分析'}} · {{r.live?'摄像头':'视频文件'}} · 开始于 {{new Date(r.started*1000).toLocaleString()}} · 已入库至 {{r.end.toFixed(1)}} s{{r.reduced?' · 长时曲线已抽样保留峰谷':''}}</small></div>
   <RouterLink :to="{path:r.task==='pole'?'/pole':'/support',query:{source:r.route,run:r.run}}">查看本次分析 →</RouterLink>
  </div>
  <template v-if="r.task==='pole'">
   <div class="actions"><strong>相对基准的倾角变化</strong><select v-model="axes[r.run]" aria-label="倾角方向"><option value="lr">左右倾角</option><option v-if="r.world" value="fb">前后倾角</option><option value="total">总倾角</option></select></div>
   <Trend :key="axes[r.run]" :lines="r.series[axes[r.run]]" :duration="r.end" x-unit="s" y-unit="°" empty="等待有效立柱测量及基准"/>
  </template>
  <template v-else>
   <div class="overview-charts">
    <div><strong>各跨振动频率</strong><Trend :lines="r.series.frequency" :duration="r.end" x-unit="s" y-unit="Hz" empty="等待完整窗口及有效识别频率"/></div>
    <div><strong>跨中垂度变化</strong><Trend :lines="r.series.sag" :duration="r.end" x-unit="s" y-unit="mm" empty="等待有效的跨中静态测点数据"/></div>
   </div>
   <small>频率为每跨识别频率。垂度变化为各侧测点相对初始零点的窗口平均竖向位移，向下为正，不是绝对垂度。</small>
  </template>
 </article>
</section>
</template>
<style scoped>
.overview-trends,.overview-charts>div{min-width:0}
.overview-trends .actions select{width:auto;max-width:min(100%,320px)}
.overview-trends .bar h3{margin:0 0 6px;overflow-wrap:anywhere;font-size:16px}
.overview-charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px}
</style>
