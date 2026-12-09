<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { Picture, Tickets, DataAnalysis } from '@element-plus/icons-vue'
import { backend } from '../api'

const route = useRoute()
const connection = computed(() => ({
  checking: '正在检查后端', connected: '后端已连接', disconnected: '后端未连接',
})[backend.status])
const mode = computed(() => backend.status === 'connected'
  ? backend.mode === 'mock' ? '开发模拟模式' : `运行模式：${backend.mode}`
  : '运行模式未确认')
</script>

<template>
  <el-container class="app-shell">
    <el-aside width="200px" class="sidebar">
      <div class="sidebar-brand">AuxDet 检测系统</div>
      <el-menu router :default-active="route.path" background-color="#304156"
               text-color="#d9e0e8" active-text-color="#409EFF">
        <el-menu-item index="/detect"><el-icon><Picture /></el-icon><span>图像检测</span></el-menu-item>
        <el-menu-item index="/records"><el-icon><Tickets /></el-icon><span>检测记录</span></el-menu-item>
        <el-menu-item index="/experiments"><el-icon><DataAnalysis /></el-icon><span>实验结果</span></el-menu-item>
      </el-menu>
      <div class="sidebar-note">本科毕业设计 · S01</div>
    </el-aside>
    <el-container class="workspace">
      <el-header height="60px" class="topbar">
        <span class="system-title">基于元数据融合的红外小目标检测系统</span>
        <div class="status-tags" aria-live="polite">
          <el-tag :type="backend.status === 'connected' ? 'success' : backend.status === 'checking' ? 'info' : 'danger'"
                  effect="plain">{{ connection }}</el-tag>
          <el-tag type="warning" effect="plain">{{ mode }}</el-tag>
        </div>
      </el-header>
      <el-main class="main-content"><slot /></el-main>
    </el-container>
  </el-container>
</template>
