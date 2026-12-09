<script setup>
import { onMounted, onUnmounted, ref } from 'vue'
import * as echarts from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer])
const chartElement = ref(null)
const results = [
  { model: 'AuxDet Baseline', short: 'Baseline', ap50: 78.49, recall: 87.31, params: 45.28 },
  { model: 'AuxDet + RAH-MoE', short: 'RAH-MoE', ap50: 78.04, recall: 87.18, params: 45.39 },
  { model: 'AuxDet + Quality', short: 'Quality', ap50: 78.85, recall: 87.37, params: 45.30 },
  { model: 'AuxDet + RAH-MoE + Quality', short: 'RAH-MoE + Quality', ap50: 78.97, recall: 87.69, params: 45.40 },
]
let chart, observer
onMounted(() => {
  chart = echarts.init(chartElement.value)
  chart.setOption({
    tooltip: { trigger: 'axis', valueFormatter: (value) => `${Number(value).toFixed(2)}%` },
    grid: { left: 65, right: 30, top: 35, bottom: 50 },
    xAxis: { type: 'category', data: results.map((r) => r.short), axisLabel: { interval: 0 } },
    yAxis: { type: 'value', min: 77.5, max: 79.5, interval: 0.5, name: 'AP50 (%)' },
    series: [{ type: 'bar', data: results.map((r) => r.ap50), barMaxWidth: 64,
      itemStyle: { color: '#409EFF' }, label: { show: true, position: 'top', formatter: ({ value }) => `${value.toFixed(2)}%` } }],
  })
  observer = new ResizeObserver(() => chart?.resize())
  observer.observe(chartElement.value)
})
onUnmounted(() => { observer?.disconnect(); chart?.dispose() })
</script>

<template>
  <div class="page-heading"><h1>实验结果</h1><span>WideIRSTD-Full · 24 Epoch 正式实验汇总</span></div>
  <el-alert title="数据来源于本课题已完成的离线验证实验，非实时检测评价结果。"
            type="info" show-icon :closable="false" class="section-gap" />
  <el-card shadow="never" class="section-gap">
    <template #header>四模型实验结果</template>
    <el-table :data="results" border>
      <el-table-column prop="model" label="模型" min-width="270" />
      <el-table-column label="AP50 (%)" min-width="120"><template #default="{ row }">{{ row.ap50.toFixed(2) }}</template></el-table-column>
      <el-table-column label="Recall (%)" min-width="120"><template #default="{ row }">{{ row.recall.toFixed(2) }}</template></el-table-column>
      <el-table-column label="参数量 (M)" min-width="120"><template #default="{ row }">{{ row.params.toFixed(2) }}</template></el-table-column>
    </el-table>
  </el-card>
  <el-card shadow="never" class="section-gap">
    <template #header>AP50 对比</template>
    <div class="muted">纵轴范围：77.5%～79.5%；柱高从 77.5% 起算，用于观察细微差异。</div>
    <div ref="chartElement" class="experiment-chart" role="img" aria-label="四模型 AP50 柱状图，纵轴范围为 77.5 至 79.5 百分比，柱高从 77.5 百分比起算" />
  </el-card>
  <el-card shadow="never">
    <template #header>改进模块说明</template>
    <p><strong>P2 Bottleneck RAH-MoE：</strong>参考 PTBD-Net，将响应感知混合专家模块适配到 AuxFPN 的 P2 层。</p>
    <p><strong>Quality-Aware RoI Head：</strong>借鉴定位质量预测思想，在 NMS 前融合分类分数与预测质量分数。</p>
  </el-card>
</template>
