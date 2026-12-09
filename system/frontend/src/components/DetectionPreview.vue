<script setup>
defineProps({
  imageUrl: { type: String, default: '' },
  result: { type: Object, default: null },
  loading: Boolean,
  error: { type: String, default: '' },
})
</script>

<template>
  <div class="preview-grid">
    <section class="preview-panel">
      <div class="panel-label">原始红外图像</div>
      <div class="image-stage">
        <img v-if="imageUrl" :src="imageUrl" alt="原始红外图像" />
        <el-empty v-else description="请先上传图像" :image-size="64" />
      </div>
    </section>
    <section class="preview-panel">
      <div class="panel-label">检测结果</div>
      <div class="image-stage" v-loading="loading" element-loading-text="后端检测中…">
        <svg v-if="result && imageUrl" :viewBox="`0 0 ${result.image_width} ${result.image_height}`"
             preserveAspectRatio="xMidYMid meet" class="result-svg" role="img" :aria-label="result.mode === 'mock' ? '模拟检测结果图像' : '真实检测结果图像'">
          <image :href="imageUrl" :width="result.image_width" :height="result.image_height" />
          <g v-for="(det, index) in result.detections" :key="index">
            <rect :x="det.bbox[0]" :y="det.bbox[1]" :width="det.bbox[2] - det.bbox[0]"
                  :height="det.bbox[3] - det.bbox[1]" fill="none" stroke="#f56c6c"
                  stroke-width="2" vector-effect="non-scaling-stroke" />
            <text :x="det.bbox[0]" :y="Math.max(14, det.bbox[1] - 6)" fill="#f56c6c"
                  :font-size="Math.max(12, result.image_width / 45)"
                  stroke="#fff" stroke-width="0.5" paint-order="stroke">
              {{ det.label }} {{ det.score.toFixed(2) }}
            </text>
          </g>
        </svg>
        <el-empty v-else :description="error ? '检测失败，请检查提示后重试' : imageUrl ? '等待开始检测' : '暂无检测结果'"
                  :image-size="64" />
      </div>
    </section>
  </div>
  <p v-if="result" class="mock-note" role="status">
    {{ result.mode === 'mock' ? '模拟检测结果，非真实模型推理' : '真实模型推理结果' }}<span v-if="result.target_count === 0">；未检测到目标</span>。
  </p>
</template>
