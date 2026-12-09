<script setup>
import { ref } from 'vue'
const keyword = ref('')
</script>

<template>
  <div class="page-heading"><h1>检测记录</h1><span>查询与管理历史检测结果</span></div>
  <el-card shadow="never">
    <el-alert title="检测记录暂未接入数据库。本阶段上传的图像和检测结果不会持久化保存。"
              type="info" :closable="false" show-icon class="section-gap" />
    <div class="query-row">
      <el-input v-model="keyword" placeholder="按文件名称查询（暂未接入）" clearable class="query-input" aria-label="文件名查询" />
      <el-button type="primary" disabled>查询</el-button>
    </div>
    <el-table :data="[]" border empty-text="暂无检测记录">
      <el-table-column label="图像缩略图" width="110" />
      <el-table-column label="文件名称" min-width="140" />
      <el-table-column label="检测模型" min-width="120" />
      <el-table-column label="观测平台" width="100" />
      <el-table-column label="红外波段" width="100" />
      <el-table-column label="目标数量" width="100" />
      <el-table-column label="检测时间" min-width="150" />
      <el-table-column label="操作" width="130">
        <template #default><el-button link disabled>查看</el-button><el-button link disabled>删除</el-button></template>
      </el-table-column>
    </el-table>
    <div class="pagination-row"><el-pagination layout="total, prev, pager, next" :total="0" disabled /></div>
  </el-card>
</template>
