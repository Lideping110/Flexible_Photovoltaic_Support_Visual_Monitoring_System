<script setup>
import { ref, computed, onMounted } from 'vue';
import {guardEdits} from './management.js';
const props = defineProps({api:Function, post:Function});
const form=ref(null), original=ref(''), revision=ref(0), pending=ref([]);
const busy=ref(false), error=ref(''), notice=ref(''), tab=ref(0);
const pole=computed(()=>tab.value===0);
const dirty=computed(()=>form.value && JSON.stringify(form.value)!==original.value);
const emptyToNull=v=>v===''?null:v;
const staticFields={design_temperature_c:'设计参考温度 (°C)',thermal_expansion_alpha:'热膨胀系数 (1/°C)',bare_horizontal_force_kN:'裸索水平预拉力 (kN)',bare_mass_kg_m:'裸索线密度 (kg/m)',added_mass_kg_m:'附加线密度 (kg/m)',E_MPa:'弹性模量 (MPa)',area_mm2:'截面积 (mm²)',deadband_mm:'静态更新死区 (mm)',gravity_m_s2:'重力加速度 (m/s²)'};
const poleFields={pole_length_m:'立柱长度 (m)',ground_z_m:'地面高程 (m)',endpoint_ratio:'端点采样比例',ransac_residual_px:'拟合残差 (px)',ransac_iterations:'拟合迭代次数',body_trim_ratio:'柱身裁切比例',quality_threshold:'质量下限',min_ray_plane_angle_deg:'最小射线角 (°)',max_centerline_residual_px:'最大中心线残差 (px)',max_endpoint_spread_px:'端点最大离散 (px)',bottom_jitter_tolerance_px:'底端抖动容差 (px)',max_length_error_ratio:'最大长度误差比'};
const fields=computed(()=>{
 const d=form.value;
 if(!d)return [];
 return pole.value?[
 ['采样与基准',d.pole,{sample_fps:'采样率 (fps)'}],['基准采集',d.pole.baseline,{frames:'三维基准帧数',relative_frames:'相对角基准帧数'}],
 ['倾角报警',d.pole.alarm,{left_right_deg:'左右倾角变化 (°)',front_back_deg:'前后倾角变化 (°)',total_deg:'总倾角变化 (°)'}],
 ['测量高级参数',d.pole.measurement,poleFields],['质量权重',d.pole.measurement.quality_weights,{inlier_ratio:'内点比例',centerline_residual:'中心线残差',top_stability:'顶端稳定性',bottom_stability:'底端稳定性',ray_ground_angle:'射线与地面夹角',length_constraint:'长度约束'}]
 ]:[['频谱窗口',d.marker.fft,{window_s:'窗口时长 (s)',min_span_s:'最短有效覆盖 (s)',min_samples:'最少样本',snr:'最低信噪比'}],
 ['支架报警 · 0 表示关闭',d.marker.alarm,{amplitude_mm:'振幅 (mm)',deflection_mm:'挠度 (mm)'}],
 ['工程模型筛选 · 独立于报警线',d.marker,{static_amp_limit_mm:'静稳振幅上限 (mm)'}],
 ['定位高级参数',d.marker.localization,{structure_sigma:'结构 σ',min_lambda_min:'纹理下限',subpixel_window:'亚像素窗口',win_ratio:'窗口比例',win_max:'窗口上限',min_spacing:'最小间隔',max_jump_px:'最大跳变 (px)'}]];
});
async function work(fn){if(busy.value)return;busy.value=true;error.value='';notice.value='';try{await fn()}catch(e){error.value=e.message}finally{busy.value=false}}

onMounted(()=>work(async()=>{
 const data=await props.api('/api/routes/list');
 form.value=data.parameters;
 if(!form.value) throw new Error('请重启看板服务以加载基础参数。');
 revision.value=data.revision; pending.value=data.pending; original.value=JSON.stringify(form.value);
}));
guardEdits(dirty,'基础参数还没有保存，确定离开？');
function save(){
 if(pending.value.length && !confirm('确认将此处的基础参数应用到全部数据源？各路立柱标定和已有运行记录会保留。')) return;
 work(async()=>{
  const result=await props.post('/api/routes/save-parameters',{revision:revision.value,parameters:form.value});
  revision.value=result.revision; original.value=JSON.stringify(form.value); pending.value=[];
  notice.value='已保存基础参数。新任务使用此设置，正在运行的任务不受影响。';
 });
}
</script>
<template>
<section class="panel management">
 <div class="bar"><h2>基础参数</h2><div class="actions">
  <button :disabled="busy||!dirty" @click="form=JSON.parse(original);notice=error=''">撤销修改</button>
  <button class="primary" :disabled="busy||!form||(!dirty&&!pending.length&&revision>0)" @click="save">保存基础参数</button>
 </div></div>
 <p class="muted">所有摄像头和视频文件共用一套参数，下次创建分析任务时生效。去畸变开关和标定参数请在 <RouterLink to="/data">数据管理</RouterLink> 中逐路设置。</p>
 <p v-if="pending.length" class="hint warn">以下数据源的旧参数与当前基础参数不同：{{pending.join('、')}}。请核对后保存，统一应用到全部数据源。</p>
 <p v-if="notice" class="success" role="status">{{notice}}</p><p v-if="error" class="error" role="alert">{{error}}</p>
 <fieldset v-if="form" :disabled="busy">
 <nav class="tabs"><button v-for="(label,i) in ['立柱分析','支架分析','工程与索力']" :key="label" :class="{chosen:i===tab}" @click="tab=i">{{label}}</button></nav>
 <template v-if="tab<2">
 <div class="grid">
  <label>检测置信度<input type="number" min="0.001" max="1" step="any" v-model.number="form[pole?'pole_confidence':'marker_confidence']"></label>
  <template v-if="pole">
   <label>测角模式<select v-model="form.pole.measurement.mode" @change="form.undistort=false"><option value="image_relative">图像相对角（image_relative）</option><option value="world_3d">三维反投影（world_3d）</option></select></label>
   <label class="tick"><input type="checkbox" v-model="form.pole.filter.enabled">启用倾角滤波（EMA）</label>
  </template>
  <label v-else class="tick"><input type="checkbox" v-model="form.marker.localization.ecc.enabled">启用 ECC</label>
 </div>
 <p v-if="pole&&form.pole.measurement.mode==='world_3d'" class="warn">三维反投影对所有立柱数据源生效。请逐路标定 K、dist、R、t，并核对立柱长度和地面高程。不重复整帧去畸变。</p>
 <template v-if="pole">
  <p class="hint muted">{{form.pole.filter.enabled?'对每根立柱的倾角变化量做指数移动平均后判定报警。系数越小越平稳，但响应越慢，短时超限可能被平滑。':'直接用每次有效测量的倾角变化量判定报警，不做时间平滑。'}}</p>
  <label v-if="form.pole.filter.enabled">滤波系数 α（大于 0，最大 1）<input type="number" step="any" max="1" v-model.number="form.pole.filter.alpha"></label>
 </template>
 <template v-for="[label,obj,keys] in fields" :key="label"><h3>{{label}}</h3>
 <p v-if="label==='倾角报警'" class="hint muted">三项独立判定，不是报警等级。左右、前后衡量各方向相对基准的变化，总倾角衡量偏离竖直的程度变化。变化量的绝对值达到阈值时报警一次，回落到阈值以下后才会再次触发。0 表示关闭该项。<template v-if="form.pole.measurement.mode==='image_relative'">图像相对角模式不测前后；同向倾斜时左右与总倾角变化可能同时超限。</template></p>
 <div class="grid"><label v-for="(title,k) in keys" :key="k">{{title}}<input type="number" step="any" v-model.number="obj[k]"></label></div></template>
 <template v-if="!pole"><h3>靶标标定</h3>
 <div class="grid"><label>外圈真实直径 (mm)<input type="number" v-model.number="form.marker.calibration.real_diameter_mm"></label><label>标定帧数上限<input type="number" v-model.number="form.marker.calibration.frames"></label><label>最少标定帧数<input type="number" v-model.number="form.marker.calibration.min_frames"></label></div>
 </template>
 </template>
 <template v-else>
 <div class="bar"><h3>跨与测点映射</h3><button @click="form.spans.push({id:'',low:'',high:'',L_m:null})">＋ 添加跨</button></div>
 <p class="hint muted">所有支架相机共用此映射。新建底库时，每路从画面左侧起依次编号 M1、M2…；请在初始画面核对低侧、高侧与跨长。单跨相机无需删除其他跨，两侧测点均未出现的跨会自动跳过。</p>
 <div class="span-row" v-for="(s,i) in form.spans" :key="i"><label>跨编号<input v-model.trim="s.id"></label><label>低侧<input v-model.trim="s.low"></label><label>高侧<input v-model.trim="s.high"></label><label>跨长 (m)<input type="number" step="any" v-model.number="s.L_m"></label><button @click="form.spans.splice(i,1)" :disabled="form.spans.length===1">移除</button></div>
 <h3>施工记录</h3><div class="grid"><label>施工温度 (°C)<input type="number" step="any" placeholder="待核实" v-model.number="form.construction_temperature_c" @change="form.construction_temperature_c=emptyToNull(form.construction_temperature_c)"></label><label class="wide">施工时间及依据<input v-model="form.construction_note" placeholder="例如张拉记录、测温位置"></label></div>
 <div class="grid"><label class="tick"><input type="checkbox" v-model="form.use_construction">采用施工温度作为模型参考</label><label class="tick"><input type="checkbox" v-model="form.force_enabled">启用索力模型估算</label></div>
 <p class="muted">生效参考温度：{{(form.use_construction?form.construction_temperature_c:form.static.design_temperature_c)??'待补'}} °C。初始零点与实时温度另存，示例设计值不代表实测。</p>
 <h3>索力估算模型</h3>
 <p class="hint muted">频率法按双索等效弦模型估算每跨合力；垂度法按下方静力模型逐索反算；伸长法按温度修正后的弧长变化逐帧估算平均轴向张力。三者分开显示，均非实测张力。</p>
 <div class="grid"><label>垂度法静力模型<select v-model="form.static.model"><option value="elastic_catenary">弹性悬链线（elastic_catenary）</option><option value="shallow_parabola">浅索抛物线（shallow_parabola）</option></select></label><label v-for="(label,k) in staticFields" :key="k">{{label}}<input type="number" step="any" v-model.number="form.static[k]"></label></div></template>

 </fieldset>
</section>
</template>
