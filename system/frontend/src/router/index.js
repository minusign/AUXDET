import { createRouter, createWebHistory } from 'vue-router'
import DetectionView from '../views/DetectionView.vue'
import RecordsView from '../views/RecordsView.vue'
import ExperimentsView from '../views/ExperimentsView.vue'

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/detect' },
    { path: '/detect', component: DetectionView, meta: { title: '图像检测' } },
    { path: '/records', component: RecordsView, meta: { title: '检测记录' } },
    { path: '/experiments', component: ExperimentsView, meta: { title: '实验结果' } },
    { path: '/:pathMatch(.*)*', redirect: '/detect' },
  ],
})
