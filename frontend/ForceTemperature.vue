<script setup>
import { computed } from 'vue'
const input = defineModel('input', { required: true })
const props = defineProps({ applied: Number, live: Boolean, error: String })
const mode = computed(() => props.live ? 'live' : 'manual')
const emit = defineEmits(['apply'])
</script>
<template>
  <div class="analysis-head" style="flex-wrap:wrap;gap:8px">
    <label>计算模式 <select :value="mode">
      <option value="live" :disabled="!live">实时相机{{ !live ? '（请先切换至实时相机源）' : '' }}</option>
      <option value="manual" :disabled="live">手动温度模拟{{ live ? '（请先切换至本地视频源）' : '' }}</option>
    </select></label>
    <small class="muted">模式随当前相机源匹配；切换相机源后两处同步。</small>
  </div>
  <p v-if="live" class="muted">实时流 · 自动使用所选区县气温估算索温，天气不可用时采用设计温度。以表中各帧或窗口的计算温度为准。</p>
  <template v-else>
    <div class="analysis-head" style="flex-wrap:wrap;gap:8px">
      <form @submit.prevent="emit('apply')">
        <label>模拟温度 <input v-model.number="input" type="number" min="-90" max="100" step="0.1" required style="width:90px"> °C</label>
        <button type="submit" class="plain">应用</button> <small class="muted">已应用 {{ applied }} °C</small>
      </form>
      <small class="muted">力学模型与几何模型使用同一模拟温度</small>
    </div>
    <p class="warn">模拟温度不代表拍摄时气温，不用于告警。</p>
  </template>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
</template>
