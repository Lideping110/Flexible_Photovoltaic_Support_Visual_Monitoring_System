<script setup>
import {computed, ref} from 'vue';
import {isFile} from './management.js';
import LiveStream from './LiveStream.vue';
import AnalysisReplay from './AnalysisReplay.vue';
const props=defineProps({api:Function,source:{type:Object,required:true}});
const file=computed(()=>isFile(props.source.config));
const url=computed(()=>`/api/source-video/${encodeURIComponent(props.source.config.id)}/${props.source.version}`);
const failed=ref(false), attempt=ref(0);
function retry(){failed.value=false;attempt.value++}
</script>
<template>
 <section class="source-preview" aria-label="原始画面预览">
  <p class="muted">{{file?'视频文件':'摄像头'}} · {{source.config.name}} · 仅预览原始画面，不启动分析或生成告警。</p>
  <div class="screen" :key="attempt">
   <p v-if="failed" class="error" role="alert">无法读取画面，请检查摄像头连接和网关状态。 <button @click="retry">重试</button></p>
   <LiveStream v-else-if="source.gateway" :camera="source.gateway"/>
   <AnalysisReplay v-else-if="file" :key="url" :src="url" :source-base="url" :api="props.api"/>
   <img v-else :src="'/video/'+encodeURIComponent(source.config.id)" alt="原始画面" @error="failed=true">
  </div>
 </section>
</template>
<style scoped>
.source-preview{margin-bottom:18px}.screen{width:min(100%,840px);aspect-ratio:16/9;border-radius:8px;overflow:hidden;background:#080b0e;display:grid;place-items:center}.screen :deep(video),.screen img{display:block;width:100%;height:100%;min-height:0;object-fit:contain}.screen p{padding:12px}
</style>
