import test from 'node:test'
import assert from 'node:assert/strict'
import { annotationLayout, drawDetectionResult, resultFilename, resultPng } from '../src/utils/detectionDrawing.js'

const result = (width = 640, height = 400, mode = 'auxdet') => ({
  mode, model: 'improved', image_width: width, image_height: height,
  detections: [[0, 0, 4, 4], [width - 4, 0, width, 4], [0, height - 4, 4, height],
    [width - 4, height - 4, width, height], [100, 100, 106, 109]].map((bbox) => ({ bbox, score: 0.93456 })),
})

test('labels stay inside all four edges on square, rectangular and tiny images', () => {
  for (const [w, h] of [[640, 400], [256, 256], [8, 8], [32, 8192]]) {
    const r = result(w, h), saved = JSON.stringify(r)
    const labels = annotationLayout(r)
    for (let i = 0; i < labels.length; i++) {
      const label = labels[i]
      assert.ok(label.x >= 0 && label.y >= 0)
      assert.ok(label.x + label.width <= w + 1e-9 && label.y + label.height <= h + 1e-9)
      assert.equal(label.score, '0.93')
      assert.deepEqual(label.bbox, r.detections[i].bbox)
    }
    assert.equal(JSON.stringify(r), saved)
  }
})

test('labels prefer above, fall below the top edge, and shift left at the right edge', () => {
  const labels = annotationLayout(result())
  assert.ok(labels[0].y >= 4)
  assert.ok(labels[1].x < 636)
  assert.ok(labels[4].y + labels[4].height < 100)
})

function recorder() {
  const calls = []
  return { calls, drawImage: (...a) => calls.push(['image', ...a]), strokeRect: (...a) => calls.push(['box', ...a]),
    fillRect: (...a) => calls.push(['background', ...a]), fillText: (...a) => calls.push(['text', ...a]) }
}

test('export draws original-sized image and unchanged boxes, labels only scores', () => {
  const ctx = recorder(), r = result()
  drawDetectionResult(ctx, { naturalWidth: 640, naturalHeight: 400 }, r)
  assert.deepEqual(ctx.calls[0].slice(2), [0, 0, 640, 400])
  assert.deepEqual(ctx.calls.filter((c) => c[0] === 'box')[1].slice(1), [636, 0, 4, 4])
  assert.deepEqual(ctx.calls.filter((c) => c[0] === 'text').map((c) => c[1]), Array(5).fill('0.93'))
  assert.throws(() => drawDetectionResult(ctx, { naturalWidth: 400, naturalHeight: 640 }, r), /尺寸/)
})

test('mock export always has MOCK marking, including a legal empty result', () => {
  const ctx = recorder(), r = { ...result(8, 8, 'mock'), detections: [] }
  drawDetectionResult(ctx, { naturalWidth: 8, naturalHeight: 8 }, r)
  assert.equal(ctx.calls.filter((c) => c[0] === 'box').length, 0)
  assert.equal(ctx.calls.find((c) => c[0] === 'text')[1], 'MOCK')
  assert.equal(resultFilename('00100.jpeg', r), '00100_improved_mock_result.png')
  assert.equal(resultFilename('00100.png', result()), '00100_improved_result.png')
})

test('PNG encoding requests original dimensions and releases canvas, including failure', async () => {
  for (const succeeds of [true, false]) {
    const ctx = recorder()
    const canvas = { width: 0, height: 0, getContext: () => ctx, toBlob(callback, type) {
      assert.equal(type, 'image/png')
      assert.equal(this.width, 640)
      assert.equal(this.height, 400)
      callback(succeeds ? new Blob(['png'], { type }) : null)
    } }
    globalThis.document = { createElement: () => canvas }
    try {
      const promise = resultPng({ naturalWidth: 640, naturalHeight: 400 }, result())
      if (succeeds) assert.equal((await promise).type, 'image/png')
      else await assert.rejects(promise, /生成失败/)
      assert.equal(canvas.width, 0)
      assert.equal(canvas.height, 0)
    } finally { delete globalThis.document }
  }
})
