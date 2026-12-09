// Image-space drawing rules shared by SVG preview and PNG export.
export const BOX_COLOR = '#f56c6c'
const clamp = (n, low, high) => Math.min(Math.max(n, low), high)

export function annotationLayout(result) {
  const { image_width: width, image_height: height } = result
  const fontSize = Math.min(14, Math.max(10, Math.min(width, height) / 40), width / 5, height / 3)
  const padding = fontSize * 0.2
  const labelWidth = Math.min(width, fontSize * 3) // Four monospace characters, e.g. 0.93.
  const labelHeight = Math.min(height, fontSize + padding * 2)
  const gap = Math.min(2, height / 20)
  return result.detections.map((det) => {
    const [x1, y1, x2, y2] = det.bbox
    const above = y1 - gap - labelHeight
    const below = y2 + gap
    const y = clamp(above >= 0 ? above : below + labelHeight <= height ? below : y1, 0, height - labelHeight)
    const x = clamp(x1, 0, width - labelWidth)
    return {
      // Bbox geometry is copied verbatim, never expanded or clamped.
      bbox: [x1, y1, x2, y2], score: det.score.toFixed(2),
      x, y, width: labelWidth, height: labelHeight, fontSize,
      textX: x + padding, textY: y + labelHeight / 2,
      textWidth: labelWidth - padding * 2,
    }
  })
}

export function drawingStyle(width, height) {
  return { lineWidth: Math.min(2, Math.max(1, Math.min(width, height) / 256)) }
}

export function mockBadge(width, height) {
  const fontSize = Math.min(12, width / 4, height / 2)
  return { x: 0, y: height - fontSize * 1.5, width: fontSize * 4, height: fontSize * 1.5, fontSize }
}

export function resultFilename(filename, result) {
  const stem = filename.replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_') || 'image'
  return `${stem}_${result.model}${result.mode === 'mock' ? '_mock' : ''}_result.png`
}

export function loadDisplayImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error('图像无法解码，请重新选择有效的 PNG 或 JPEG 文件。'))
    // Modern browsers honor JPEG EXIF orientation for both <img> and drawImage.
    image.src = url
  })
}

export function drawDetectionResult(context, image, result) {
  const width = result.image_width, height = result.image_height
  if (image.naturalWidth !== width || image.naturalHeight !== height) {
    throw new Error('图像显示尺寸与检测响应不一致，请重新检测；未导出错位结果。')
  }
  context.drawImage(image, 0, 0, width, height)
  context.strokeStyle = BOX_COLOR
  context.lineWidth = drawingStyle(width, height).lineWidth
  context.textBaseline = 'middle'
  for (const label of annotationLayout(result)) {
    const [x1, y1, x2, y2] = label.bbox
    context.strokeRect(x1, y1, x2 - x1, y2 - y1)
    context.fillStyle = BOX_COLOR
    context.fillRect(label.x, label.y, label.width, label.height)
    context.font = `${label.fontSize}px monospace`
    context.fillStyle = '#ffffff'
    context.fillText(label.score, label.textX, label.textY, label.textWidth)
  }
  if (result.mode === 'mock') {
    const badge = mockBadge(width, height)
    context.fillStyle = '#303133'
    context.fillRect(badge.x, badge.y, badge.width, badge.height)
    context.font = `${badge.fontSize}px monospace`
    context.fillStyle = '#ffffff'
    context.fillText('MOCK', badge.fontSize * 0.2, badge.y + badge.height / 2, badge.width - badge.fontSize * 0.4)
  }
}

export async function resultPng(image, result) {
  const canvas = document.createElement('canvas')
  canvas.width = result.image_width
  canvas.height = result.image_height
  try {
    const context = canvas.getContext('2d')
    if (!context) throw new Error('浏览器无法创建绘图画布。')
    drawDetectionResult(context, image, result)
    return await new Promise((resolve, reject) => {
      canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('PNG 图片生成失败。')), 'image/png')
    })
  } finally {
    // Release the full-resolution drawing buffer after encoding.
    canvas.width = canvas.height = 0
  }
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  try {
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
  } finally {
    link.remove()
    // Let the browser start consuming the download before releasing its URL.
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}
