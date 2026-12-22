import { createApp } from 'vue';
import { createRouter, createWebHistory } from 'vue-router';
import App from './App.vue';
import './style.css';
import './management.css';

export const pages = [
  { path: '/overview', label: '总览', icon: 'overview' },
  { path: '/data', label: '数据管理', icon: 'data' },
  { path: '/analysis', label: '算法分析', icon: 'analysis' },
  { path: '/pole', label: '立柱分析', icon: 'pole' },
  { path: '/support', label: '支架分析', icon: 'support' },
  { path: '/settings', label: '参数设置', icon: 'settings' },
  { path: '/alarms', label: '告警中心', icon: 'alarms' },
];
const stub = { render: () => null };
const router = createRouter({ history: createWebHistory(), routes: [
  { path: '/', redirect: '/overview' }, { path: '/login', component: stub },
  ...pages.map(({ path, label }) => ({ path, component: stub, meta: { label } })),
  { path: '/records', redirect: '/alarms' }, { path: '/records.html', redirect: '/alarms' },
  { path: '/index.html', redirect: '/overview' }, { path: '/:rest(.*)*', redirect: '/overview' },
] });
router.beforeEach(async (to) => {
  if (to.path === '/login') return true;
  try {
    const response = await fetch('/api/auth/session', { cache: 'no-store' });
    if (response.ok) return true;
  } catch { /* redirect to login when the server is down */ }
  return { path: '/login', query: { next: to.fullPath } };
});
createApp(App, { pages }).use(router).mount('#app');
