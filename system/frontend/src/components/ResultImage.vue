<script setup>
import { computed } from 'vue'
import { annotationLayout, BOX_COLOR, drawingStyle, mockBadge } from '../utils/detectionDrawing'
const props = defineProps({ imageUrl: { type: String, required: true }, result: { type: Object, required: true } })
const labels = computed(() => annotationLayout(props.result))
const badge = computed(() => mockBadge(props.result.image_width, props.result.image_height))
</script>

<template>
  <svg :viewBox="`0 0 ${result.image_width} ${result.image_height}`" preserveAspectRatio="xMidYMid meet"
       class="result-svg" role="img" :aria-label="result.mode === 'mock' ? '模拟检测结果图像' : '真实检测结果图像'">
    <image :href="imageUrl" :width="result.image_width" :height="result.image_height" />
    <g v-for="(label, index) in labels" :key="index">
      <rect :x="label.bbox[0]" :y="label.bbox[1]" :width="label.bbox[2] - label.bbox[0]"
            :height="label.bbox[3] - label.bbox[1]" fill="none" :stroke="BOX_COLOR"
            :stroke-width="drawingStyle(result.image_width, result.image_height).lineWidth" />
      <rect :x="label.x" :y="label.y" :width="label.width" :height="label.height" :fill="BOX_COLOR" />
      <text :x="label.textX" :y="label.textY" :font-size="label.fontSize" font-family="monospace"
            dominant-baseline="central" fill="white">{{ label.score }}</text>
    </g>
    <g v-if="result.mode === 'mock'">
      <rect :x="badge.x" :y="badge.y" :width="badge.width" :height="badge.height" fill="#303133" />
      <text :x="badge.fontSize * 0.2" :y="badge.y + badge.height / 2" :font-size="badge.fontSize"
            font-family="monospace" dominant-baseline="central" fill="white">MOCK</text>
    </g>
  </svg>
</template>
