<script setup>
import { computed } from 'vue'
const input = defineModel('input', { required: true })
const props = defineProps({ applied: Number, live: Boolean, error: String })
const mode = computed(() => props.live ? 'live' : 'manual')
const emit = defineEmits(['apply'])
</script>
<template>
  <form class="force-settings-inline" @submit.prevent="emit('apply')">
    <label>计算模式 <select :value="mode">
      <option value="live" :disabled="!live">实时相机</option>
      <option value="manual" :disabled="live">手动温度模拟</option>
    </select></label>
    <template v-if="!live">
      <label>模拟温度 <input v-model.number="input" type="number" min="-90" max="100" step="0.1" required style="width:90px"> °C</label>
      <button type="submit" class="plain">应用</button>
      <small class="muted">已应用 {{ applied }} °C</small>
    </template>
    <small v-else class="muted">自动获取区县气温</small>
  </form>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
</template>
