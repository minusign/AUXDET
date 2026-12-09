import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { parse } from '@vue/compiler-sfc'
import { computed, reactive, ref, shallowRef, watch } from 'vue'

// Run the component's actual setup logic with Vue reactivity and controlled IO.
// Rendering/dialog/download behavior is checked separately in the browser.
const source = parse(readFileSync(new URL('../src/views/DetectionView.vue', import.meta.url), 'utf8')).descriptor.scriptSetup.content
const setup = source.replace(/^import .*$/gm, '')
function deferred() {
  let resolve, reject
  const promise = new Promise((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
async function harness() {
  const pending = deferred(), revoked = [], calls = [], downloads = []
  let cleanup, serial = 0
  const dependencies = {
    computed, reactive, ref, shallowRef, watch,
    onMounted: () => {}, onBeforeUnmount: (fn) => { cleanup = fn },
    ElMessage: { success() {}, error() {} }, backend: {},
    URL: { createObjectURL: () => `blob:test-${++serial}`, revokeObjectURL: (url) => revoked.push(url) },
    loadDisplayImage: async () => ({ naturalWidth: 640, naturalHeight: 400 }),
    getModels: async () => [{ id: 'baseline' }, { id: 'improved' }],
    detectImage: (params, signal) => { calls.push({ params, signal }); return pending.promise },
    errorMessage: () => '无法连接后端', checkHealth() {},
    resultFilename: () => 'result.png', resultPng: async () => new Blob(),
    downloadBlob: (...args) => downloads.push(args),
  }
  const state = new Function(...Object.keys(dependencies), `${setup}\nreturn { form, result, error, file, imageUrl, loading, canSubmit, canDownload, chooseImage, loadModels, submit, reset, download }`)(...Object.values(dependencies))
  await state.loadModels()
  await state.chooseImage({ raw: { name: 'test.png', size: 10 } })
  state.form.view = 'Space'; state.form.bandType = 'NIR'
  return { ...state, pending, revoked, calls, downloads, cleanup: () => cleanup() }
}
const response = (detections = []) => ({ mode: 'auxdet', model: 'improved', view: 'Space', band_type: 'NIR',
  record_id: 'a'.repeat(32), image_width: 640, image_height: 400, detections,
  target_count: detections.length, max_score: null })

test('empty success remains downloadable; metadata changes invalidate predictions', async () => {
  const s = await harness()
  try {
    const request = s.submit()
    assert.equal(s.loading.value, true)
    await s.submit()
    assert.equal(s.calls.length, 1)
    s.pending.resolve(response()); await request
    assert.equal(s.result.value.target_count, 0)
    assert.equal(s.canDownload.value, true)
    await s.download(); assert.equal(s.downloads.length, 1)
    s.form.bandType = 'LWIR'
    assert.equal(s.result.value, null); assert.equal(s.canDownload.value, null)
  } finally { s.cleanup() }
})

test('reset aborts request and prevents a late response from restoring results', async () => {
  const s = await harness()
  try {
    const request = s.submit()
    s.reset()
    assert.equal(s.calls[0].signal.aborted, true)
    assert.deepEqual({ ...s.form }, { model: 'improved', view: '', bandType: '' })
    s.pending.resolve(response()); await request
    assert.equal(s.result.value, null); assert.equal(s.file.value, null)
    assert.equal(s.loading.value, false); assert.deepEqual(s.revoked, ['blob:test-1'])
  } finally { s.cleanup() }
})

test('a new upload invalidates old inference and unmount releases its URL', async () => {
  const s = await harness()
  const request = s.submit()
  await s.chooseImage({ raw: { name: 'replacement.png', size: 10 } })
  s.pending.resolve(response()); await request
  assert.equal(s.result.value, null); assert.equal(s.file.value.name, 'replacement.png')
  s.cleanup()
  assert.deepEqual(s.revoked, ['blob:test-1', 'blob:test-2'])
})

test('failed requests do not create mock results; invalid files clear the image', async () => {
  const s = await harness()
  try {
    const request = s.submit(); s.pending.reject(new Error('offline')); await request
    assert.equal(s.error.value, '无法连接后端'); assert.equal(s.result.value, null)
    await s.chooseImage({ raw: { name: 'bad.txt', size: 10 } })
    assert.match(s.error.value, /PNG/); assert.equal(s.file.value, null)
    assert.equal(Boolean(s.canSubmit.value), false)
  } finally { s.cleanup() }
})
