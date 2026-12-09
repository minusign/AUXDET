<script setup>
import { ref, watch } from 'vue'
import ResultImage from './ResultImage.vue'
const props = defineProps({
  imageUrl: { type: String, default: '' },
  result: { type: Object, default: null },
  loading: Boolean,
  error: { type: String, default: '' },
})
const preview = ref('')
watch(() => [props.imageUrl, props.result], () => { preview.value = '' })
</script>

<template>
  <div class="preview-grid">
    <section class="preview-panel">
      <div class="panel-label">原始红外图像<span v-if="imageUrl" class="muted"> · 点击查看大图</span></div>
      <div class="image-stage">
        <button v-if="imageUrl" type="button" class="image-preview-button" aria-label="查看原图大图" @click="preview = 'original'">
          <img :src="imageUrl" alt="原始红外图像" />
        </button>
        <el-empty v-else description="请先上传图像" :image-size="64" />
      </div>
    </section>
    <section class="preview-panel">
      <div class="panel-label">检测结果<span v-if="result" class="muted"> · 点击查看大图</span></div>
      <div class="image-stage" v-loading="loading" element-loading-text="后端检测中…">
        <button v-if="result && imageUrl" type="button" class="image-preview-button" aria-label="查看检测结果大图" @click="preview = 'result'">
          <ResultImage :image-url="imageUrl" :result="result" />
        </button>
        <el-empty v-else :description="error ? '检测失败，请检查提示后重试' : imageUrl ? '等待开始检测' : '暂无检测结果'" :image-size="64" />
      </div>
    </section>
  </div>
  <p v-if="result" class="mock-note" role="status">
    {{ result.mode === 'mock' ? '模拟检测结果，非真实模型推理' : '真实模型推理结果' }}<span v-if="result.target_count === 0">；未检测到目标</span>。
  </p>
  <el-dialog :model-value="Boolean(preview)" @update:model-value="(open) => { if (!open) preview = '' }"
             :title="preview === 'original' ? '原始图像大图' : '检测结果大图'" width="90%" top="5vh"
             class="image-dialog" destroy-on-close append-to-body>
    <div class="large-image-stage">
      <img v-if="preview === 'original' && imageUrl" :src="imageUrl" alt="原始红外图像大图" />
      <ResultImage v-else-if="preview === 'result' && result" :image-url="imageUrl" :result="result" />
    </div>
    <p v-if="preview === 'result' && result?.mode === 'mock'" class="mock-note">模拟检测结果，非真实模型推理。</p>
  </el-dialog>
</template>
