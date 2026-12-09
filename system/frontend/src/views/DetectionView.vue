<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { UploadFilled } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import DetectionPreview from '../components/DetectionPreview.vue'
import { backend, checkHealth, detectImage, errorMessage, getModels } from '../api'

const form = reactive({ model: 'improved', view: '', bandType: '' })
const options = ref([])
const file = ref(null)
const imageUrl = ref('')
const fileList = ref([])
const result = ref(null)
const error = ref('')
const loading = ref(false)
const modelError = ref('')
const canSubmit = computed(() => file.value && form.view && form.bandType &&
  options.value.some((m) => m.id === form.model) && !loading.value)
let active = true
watch(() => [form.model, form.view, form.bandType], () => { result.value = null; error.value = '' })

async function loadModels() {
  modelError.value = ''
  try {
    options.value = await getModels()
  } catch (e) {
    modelError.value = errorMessage(e)
    options.value = []
  }
}
onMounted(loadModels)

function clearImage() {
  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
  imageUrl.value = ''
  file.value = null
  fileList.value = []
  result.value = null
}

function chooseImage(upload) {
  clearImage()
  error.value = ''
  const raw = upload.raw
  if (!/\.(png|jpe?g)$/i.test(raw.name)) {
    error.value = '请选择 PNG、JPG 或 JPEG 图像。'
    return
  }
  if (raw.size > 20 * 1024 * 1024) {
    error.value = '图像文件不能超过 20 MB。'
    return
  }
  file.value = raw
  fileList.value = [upload]
  imageUrl.value = URL.createObjectURL(raw)
}

function reset() {
  if (loading.value) return
  clearImage()
  Object.assign(form, { model: 'improved', view: '', bandType: '' })
  error.value = ''
}

async function submit() {
  if (!canSubmit.value) return
  loading.value = true
  error.value = ''
  result.value = null
  try {
    const response = await detectImage({ image: file.value, ...form })
    if (!['mock', 'auxdet'].includes(response.mode) || !Array.isArray(response.detections)) {
      throw new Error('检测结果的运行模式或格式无效。')
    }
    if (active) {
      result.value = response
      ElMessage.success(response.mode === 'mock' ? '模拟检测完成' : '真实模型检测完成')
    }
  } catch (e) {
    if (active) error.value = e.message?.includes('格式无效') ? e.message : errorMessage(e)
  } finally {
    if (active) loading.value = false
    checkHealth()
  }
}
onBeforeUnmount(() => { active = false; clearImage() })
</script>

<template>
  <div class="page-heading"><h1>图像检测</h1><span>上传红外图像，选择观测平台与波段后开始检测</span></div>
  <el-alert v-if="backend.mode === 'mock'" title="开发模拟模式：当前未加载真实 AuxDet 模型，检测框仅用于验证前后端流程。"
            type="warning" show-icon :closable="false" class="section-gap" />
  <el-card shadow="never" class="section-gap">
    <template #header><span>检测参数</span></template>
    <el-form label-width="92px" :disabled="loading" @submit.prevent="submit">
      <el-form-item label="上传图像" required>
        <el-upload :auto-upload="false" accept=".png,.jpg,.jpeg" :show-file-list="true"
                   :file-list="fileList" :limit="1" :on-change="chooseImage" :on-remove="clearImage"
                   :on-exceed="() => ElMessage.info('请先移除当前图像或点击重置。')" :disabled="loading">
          <el-button :icon="UploadFilled" :disabled="loading">选择图像</el-button>
          <template #tip><div class="el-upload__tip">PNG / JPG / JPEG，最多 20 MB，单边最多 8192 像素、总像素最多 1600 万。</div></template>
        </el-upload>
      </el-form-item>
      <div class="form-grid">
        <el-form-item label="检测模型" required>
          <el-select :model-value="options.length ? form.model : ''" @update:model-value="form.model = $event"
                     placeholder="等待获取模型选项" aria-label="检测模型" :disabled="!options.length || loading">
            <el-option v-for="m in options" :key="m.id" :value="m.id" :label="m.name" />
          </el-select>
        </el-form-item>
        <el-form-item label="观测平台" required>
          <el-select v-model="form.view" placeholder="请选择平台" aria-label="观测平台">
            <el-option v-for="v in ['Air', 'Land', 'Space']" :key="v" :value="v" :label="v" />
          </el-select>
        </el-form-item>
        <el-form-item label="红外波段" required>
          <el-select v-model="form.bandType" placeholder="请选择波段" aria-label="红外波段">
            <el-option v-for="b in ['LWIR', 'NIR', 'SWIR']" :key="b" :value="b" :label="b" />
          </el-select>
        </el-form-item>
      </div>
      <el-form-item>
        <el-button type="primary" :loading="loading" :disabled="!canSubmit" @click="submit">开始检测</el-button>
        <el-button :disabled="loading" @click="reset">重置</el-button>
      </el-form-item>
    </el-form>
    <el-alert v-if="modelError" :title="modelError" type="error" :closable="false" show-icon>
      <el-button size="small" @click="loadModels">重新获取模型选项</el-button>
    </el-alert>
    <el-alert v-if="error" :title="error" type="error" :closable="false" show-icon role="alert" />
  </el-card>
  <el-card shadow="never" class="section-gap">
    <template #header>检测结果</template>
    <DetectionPreview :image-url="imageUrl" :result="result" :loading="loading" :error="error" />
  </el-card>
  <el-card shadow="never">
    <template #header>检测统计</template>
    <div class="stat-grid">
      <div><span>检测目标数量</span><strong>{{ result ? result.target_count : '—' }}</strong></div>
      <div><span>最高检测分数</span><strong>{{ result ? result.max_score === null ? '无' : result.max_score.toFixed(2) : '—' }}</strong></div>
      <div><span>原始图像尺寸</span><strong>{{ result ? `${result.image_width} × ${result.image_height}` : '—' }}</strong></div>
    </div>
    <div class="download-row"><el-button disabled>下载检测结果</el-button><span class="muted">暂未接入，将在后续阶段实现</span></div>
  </el-card>
</template>
