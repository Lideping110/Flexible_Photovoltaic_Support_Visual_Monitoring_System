<script setup>
const mode = defineModel('mode', { required: true })
const input = defineModel('input', { required: true })
defineProps({ applied: Number, live: Boolean, error: String })
const emit = defineEmits(['apply', 'change'])
</script>
<template>
  <p v-if="live" class="muted">实时流 · 自动使用所选区县气温估算索温，天气不可用时采用设计温度。以表中各帧或窗口的计算温度为准。</p>
  <template v-else>
    <div class="analysis-head" style="flex-wrap:wrap;gap:8px">
      <label>回放温度模式 <select v-model="mode" @change="emit('change')">
        <option value="historical">历史记录（缺失用设计温度）</option>
        <option value="current_air">当前气温模拟</option>
        <option value="manual">手动温度模拟</option>
      </select></label>
      <form v-if="mode === 'manual'" @submit.prevent="emit('apply')">
        <label>模拟温度 <input v-model.number="input" type="number" min="-90" max="100" step="0.1" required style="width:90px"> °C</label>
        <button type="submit" class="plain">应用</button> <small class="muted">已应用 {{ applied }} °C</small>
      </form>
      <small class="muted">垂度法与伸长法同步</small>
    </div>
    <p v-if="mode !== 'historical'" class="warn">模拟温度不代表拍摄时气温，不用于告警。</p>
  </template>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
</template>
