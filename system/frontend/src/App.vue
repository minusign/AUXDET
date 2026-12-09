<script setup>
import { onMounted, onUnmounted } from 'vue'
import SystemLayout from './layouts/SystemLayout.vue'
import { checkHealth } from './api'

let timer
onMounted(() => {
  checkHealth()
  timer = window.setInterval(checkHealth, 10000)
})
onUnmounted(() => window.clearInterval(timer))
</script>

<template>
  <SystemLayout><router-view /></SystemLayout>
</template>
