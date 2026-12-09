import axios from 'axios'
import { reactive } from 'vue'

const http = axios.create({ baseURL: '/api', timeout: 30000 })

export const backend = reactive({ status: 'checking', mode: null, realInference: false })

export async function checkHealth() {
  try {
    const { data } = await http.get('/health', { timeout: 4000 })
    if (data.status !== 'ok' || typeof data.real_inference_available !== 'boolean') {
      throw new Error('后端健康检查响应无效')
    }
    backend.status = 'connected'
    backend.mode = data.mode
    backend.realInference = data.real_inference_available
  } catch {
    backend.status = 'disconnected'
    backend.mode = null
    backend.realInference = false
  }
}

export async function getModels() {
  return (await http.get('/models')).data
}

export async function detectImage({ image, model, view, bandType }) {
  const form = new FormData()
  form.append('image', image)
  form.append('model', model)
  form.append('view', view)
  form.append('band_type', bandType)
  // Browser sets the multipart boundary; do not set Content-Type manually.
  return (await http.post('/detect', form)).data
}

export function errorMessage(error) {
  if (!error.response) return '无法连接后端，请确认 FastAPI 已启动并检查网络连接。'
  if (error.response.status >= 500) return '后端服务不可用，请确认 FastAPI 已启动后重试。'
  const detail = error.response.data?.detail
  if (Array.isArray(detail)) return '检测参数不完整或不合法，请检查模型、观测平台和红外波段。'
  return typeof detail === 'string' ? detail : '检测请求失败，请稍后重试。'
}
