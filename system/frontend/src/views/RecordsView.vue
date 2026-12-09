<script setup>
import { onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import DetectionPreview from '../components/DetectionPreview.vue'
import { deleteRecord, errorMessage, getRecord, getRecordImage, getRecords, recordImageUrl } from '../api'
import { downloadBlob, loadDisplayImage, resultFilename, resultPng } from '../utils/detectionDrawing'

const keyword = ref(''), appliedKeyword = ref('')
const items = ref([]), total = ref(0), page = ref(1), pageSize = 10
const mode = ref(''), loading = ref(false), error = ref(''), deleting = ref('')
const detailOpen = ref(false), detail = ref(null), detailLoading = ref(false), detailError = ref('')
const imageUrl = ref(''), decodedImage = shallowRef(null), downloading = ref(false)
let active = true, listVersion = 0, detailVersion = 0, listController, detailController
const modelName = (id) => id === 'baseline' ? '原始 AuxDet' : '改进 AuxDet'
const timeText = (value) => new Date(value).toLocaleString('zh-CN', { hour12: false })

async function loadRecords() {
  const version = ++listVersion
  listController?.abort()
  listController = new AbortController()
  loading.value = true
  error.value = ''
  try {
    const data = await getRecords({ keyword: appliedKeyword.value, page: page.value, pageSize }, listController.signal)
    if (!active || version !== listVersion) return
    mode.value = data.mode
    total.value = data.total
    const lastPage = Math.max(1, Math.ceil(data.total / pageSize))
    if (page.value > lastPage) {
      page.value = lastPage
      await loadRecords()
      return
    }
    items.value = data.items
  } catch (e) {
    if (active && version === listVersion) { error.value = errorMessage(e); items.value = []; total.value = 0 }
  } finally {
    if (active && version === listVersion) loading.value = false
  }
}
function search() {
  appliedKeyword.value = keyword.value.trim()
  page.value = 1
  loadRecords()
}
function resetSearch() { keyword.value = ''; search() }
function changePage(value) { page.value = value; loadRecords() }

function closeDetail() {
  detailVersion += 1
  detailController?.abort()
  detailOpen.value = false
  detail.value = null
  decodedImage.value = null
  detailError.value = ''
  detailLoading.value = downloading.value = false
  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
  imageUrl.value = ''
}
async function openRecord(row) {
  closeDetail()
  detailOpen.value = true
  detailLoading.value = true
  const version = detailVersion
  detailController = new AbortController()
  try {
    const [data, blob] = await Promise.all([
      getRecord(row.record_id, detailController.signal), getRecordImage(row.record_id, detailController.signal),
    ])
    if (!active || version !== detailVersion) return
    imageUrl.value = URL.createObjectURL(blob)
    const image = await loadDisplayImage(imageUrl.value)
    if (!active || version !== detailVersion) return
    if (image.naturalWidth !== data.image_width || image.naturalHeight !== data.image_height) {
      throw new Error('历史图片尺寸与保存的检测结果不一致，已停止显示。')
    }
    decodedImage.value = image
    detail.value = data
  } catch (e) {
    if (active && version === detailVersion) {
      detailError.value = e.message?.includes('不一致') ? e.message : errorMessage(e)
      if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
      imageUrl.value = ''
    }
  } finally {
    if (active && version === detailVersion) detailLoading.value = false
  }
}
async function download() {
  if (!detail.value || !decodedImage.value || downloading.value) return
  downloading.value = true
  const version = detailVersion, record = detail.value
  try {
    const blob = await resultPng(decodedImage.value, record)
    if (active && version === detailVersion) downloadBlob(blob, resultFilename(record.original_filename, record))
  } catch (e) {
    if (active && version === detailVersion) ElMessage.error(`下载失败：${e.message}`)
  } finally {
    if (active && version === detailVersion) downloading.value = false
  }
}
async function removeRecord(row) {
  if (deleting.value) return
  deleting.value = row.record_id
  try {
    await ElMessageBox.confirm(`删除“${row.original_filename}”的这条检测记录及系统保存的图片？此操作无法撤销。`, '删除检测记录', {
      confirmButtonText: '删除', cancelButtonText: '取消', type: 'warning',
    })
    await deleteRecord(row.record_id)
    if (!active) return
    if (detail.value?.record_id === row.record_id) closeDetail()
    ElMessage.success('检测记录及图片已删除')
    await loadRecords()
  } catch (e) {
    if (active && e !== 'cancel' && e !== 'close') ElMessage.error(errorMessage(e))
  } finally {
    if (active) deleting.value = ''
  }
}
onMounted(loadRecords)
onBeforeUnmount(() => { active = false; listVersion += 1; listController?.abort(); closeDetail() })
</script>

<template>
  <div class="page-heading"><h1>检测记录</h1><span>查询与管理历史检测结果</span></div>
  <el-card shadow="never">
    <el-alert v-if="mode === 'mock'" title="模拟记录：当前列表仅展示 mock 模式保存的数据，与真实模型记录分开存储。"
              type="warning" :closable="false" show-icon class="section-gap" />
    <form class="query-row" @submit.prevent="search">
      <el-input v-model="keyword" placeholder="按文件名称查询" maxlength="255" clearable class="query-input" aria-label="文件名查询" />
      <el-button type="primary" :disabled="loading" @click="search">查询</el-button>
      <el-button :disabled="loading" @click="resetSearch">重置</el-button>
    </form>
    <el-alert v-if="error" :title="error" type="error" :closable="false" show-icon class="section-gap" />
    <el-table v-loading="loading" :data="items" row-key="record_id" border :empty-text="error ? '记录加载失败，请重试查询' : '暂无检测记录'">
      <el-table-column label="原图缩略图" width="96">
        <template #default="{ row }"><img :src="recordImageUrl(row.record_id)" :alt="row.original_filename" class="record-thumbnail" loading="lazy" /></template>
      </el-table-column>
      <el-table-column prop="original_filename" label="文件名称" min-width="125" show-overflow-tooltip />
      <el-table-column label="检测模型" min-width="135">
        <template #default="{ row }">{{ modelName(row.model) }} <el-tag v-if="row.mode === 'mock'" size="small" type="warning">模拟</el-tag></template>
      </el-table-column>
      <el-table-column prop="view" label="观测平台" width="86" />
      <el-table-column prop="band_type" label="红外波段" width="86" />
      <el-table-column prop="target_count" label="预测目标数量" width="110" />
      <el-table-column label="检测时间" min-width="165"><template #default="{ row }">{{ timeText(row.created_at) }}</template></el-table-column>
      <el-table-column label="操作" width="120">
        <template #default="{ row }">
          <el-button link type="primary" @click="openRecord(row)">查看</el-button>
          <el-button link type="danger" :disabled="Boolean(deleting)" @click="removeRecord(row)">删除</el-button>
        </template>
      </el-table-column>
    </el-table>
    <div class="pagination-row"><el-pagination layout="total, prev, pager, next" :total="total" :page-size="pageSize"
      :current-page="page" :disabled="loading" @current-change="changePage" /></div>
  </el-card>
  <el-dialog :model-value="detailOpen" @update:model-value="(open) => { if (!open) closeDetail() }" title="历史检测详情"
             width="92%" top="4vh" class="record-dialog" destroy-on-close append-to-body>
    <div v-loading="detailLoading" element-loading-text="加载历史记录…">
      <el-alert v-if="detailError" :title="detailError" type="error" :closable="false" show-icon />
      <template v-if="detail">
        <el-alert v-if="detail.mode === 'mock'" title="模拟检测记录，非真实模型推理" type="warning" :closable="false" class="section-gap" />
        <el-descriptions :column="2" border class="section-gap">
          <el-descriptions-item label="文件名称">{{ detail.original_filename }}</el-descriptions-item>
          <el-descriptions-item label="检测模型">{{ modelName(detail.model) }}</el-descriptions-item>
          <el-descriptions-item label="观测平台">{{ detail.view }}</el-descriptions-item>
          <el-descriptions-item label="红外波段">{{ detail.band_type }}</el-descriptions-item>
          <el-descriptions-item label="图像尺寸">{{ detail.image_width }} × {{ detail.image_height }}</el-descriptions-item>
          <el-descriptions-item label="预测目标数量">{{ detail.target_count }}</el-descriptions-item>
          <el-descriptions-item label="最高检测分数">{{ detail.max_score === null ? '无' : detail.max_score.toFixed(2) }}</el-descriptions-item>
          <el-descriptions-item label="检测时间">{{ timeText(detail.created_at) }}</el-descriptions-item>
        </el-descriptions>
        <DetectionPreview :image-url="imageUrl" :result="detail" />
      </template>
      <el-empty v-else-if="!detailError" description="正在加载历史记录" :image-size="64" />
    </div>
    <template #footer><el-button :disabled="!detail || !decodedImage || downloading" :loading="downloading" @click="download">下载历史检测结果</el-button><el-button @click="closeDetail">关闭</el-button></template>
  </el-dialog>
</template>
