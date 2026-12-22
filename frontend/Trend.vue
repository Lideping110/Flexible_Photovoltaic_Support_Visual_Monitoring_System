<script setup>
import { ref, onMounted, onBeforeUnmount, watch } from 'vue';
import * as echarts from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, LegendComponent, TooltipComponent, DataZoomComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
echarts.use([LineChart, GridComponent, LegendComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);
const props = defineProps({ lines: Array, xUnit: String, yUnit: String, empty: String, duration: Number });
const el = ref();
let chart, resize;
function draw() {
  if (!chart) return;
  const history = props.duration != null;
  const previous = history ? chart.getOption() : null;
  const axis = { type: 'value', axisLabel: { color: '#9a9aa4' }, splitLine: { lineStyle: { color: '#282a31' } }, nameTextStyle: { color: '#a1a1aa' } };
  chart.setOption({ animation: false, color: ['#29b6f6','#5de8ca','#ffc466','#a592ff','#ff8293','#c4daf5'],
    grid: { left: 57, right: 34, bottom: history?86:57, top: 38 },
    tooltip: { trigger: 'axis', renderMode: 'richText' },
    legend: { selected:previous?.legend?.[0]?.selected, bottom: 4, type: 'scroll', textStyle: { color: '#b9bbc5' } },
    dataZoom: history ? [{type:'slider',bottom:37,height:18,filterMode:'none',start:previous?.dataZoom?.[0]?.start??0,end:previous?.dataZoom?.[0]?.end??100}] : [],
    xAxis: { ...axis, name: props.xUnit, scale: true, ...(history?{min:0,max:Math.max(1,props.duration)}:{}) }, yAxis: { ...axis, name: props.yUnit, scale: true },
    series: (props.lines ?? []).map(({ name, points }) => ({ name, type: 'line', showSymbol: history && points.length<80, symbolSize:5, connectNulls: false, data: points, lineStyle: { width: 1.6 } })),
  }, { notMerge: true });
}
onMounted(() => { chart = echarts.init(el.value, 'dark'); draw(); resize = new ResizeObserver(() => chart?.resize()); resize.observe(el.value); });
watch(() => [props.lines, props.xUnit, props.yUnit, props.duration], draw);
onBeforeUnmount(() => { resize?.disconnect(); chart?.dispose(); });
</script>
<template><div class="trend-wrap"><div ref="el" class="chart" :class="{ ghost: !lines?.some(l => l.points.some(p => p[1] != null)) }" role="img" :aria-label="`${xUnit} / ${yUnit} 趋势图`"></div><div v-if="!lines?.some(l => l.points.some(p => p[1] != null))" class="trend-empty">{{ empty || '暂无可绘制数据' }}</div></div></template>
