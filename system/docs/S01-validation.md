# S01 实际验收记录

日期：2026-12-09。仓库基础 HEAD：`bfa4f68cf716af8973374a3c9d3b98f057801e58`。
原分支为 `feat/auxdet-new`，开始时工作区干净。按要求建立独立 `feat/auxdet-system` 分支；本次只新增 system 目录，未提交或推送。

## 实测环境与依赖

- Mac arm64；后端独立 `system/backend/.venv`，Python 3.9.6。
- Node.js 25.1.0，npm 11.6.2。
- FastAPI 0.115.12 / Uvicorn 0.34.3 / Pydantic 2.11.7 / Pillow 11.3.0。
- python-multipart 0.0.20 / python-dotenv 1.1.1 / httpx 0.28.1。
- Starlette 0.46.2，全部传递依赖见 `backend/requirements-dev.lock.txt`。
- Vue 3.5.25 / Vite 6.4.1 / @vitejs/plugin-vue 5.2.4。
- Element Plus 2.11.9 / Icons 2.3.2 / Vue Router 4.6.3 / Axios 1.13.2 / ECharts 6.0.0。
- npm 完整锁文件为 `frontend/package-lock.json`。

仅安装隔离系统依赖，没有安装、导入或升级原算法依赖。

## 已执行结果

| 检查 | 结果与证据 |
|---|---|
| 后端启动 | Uvicorn 成功监听 127.0.0.1:8000，应用启动完成 |
| 后端单元测试 | `python -m unittest discover -s tests -v`：9 项通过 |
| 健康检查 | HTTP 200；status=ok / mode=mock / real_inference_available=false |
| 模型选项 | HTTP 200；baseline / improved，两个 real_model_loaded 均为 false |
| Vite 代理真实上传 | 通过 127.0.0.1:5173/api/detect 上传 640×400 PNG，HTTP 200，中心框 [310,190,330,210]，1 个目标，max_score=0.8 |
| Vite 代理非法文件 | 伪装成 PNG 的文本返回 HTTP 400 及损坏图像提示 |
| 三页面切换 | 浏览器实际点击导航，检测 / 空记录 / 离线实验页正常显示 |
| 浏览器端到端 | 上传 PNG → 选择 Space/NIR → 点击开始检测 → 收到后端结果 → 显示原图和 1 个模拟框，数量/分数/宽高正确 |
| 比例与坐标 | 原图自然尺寸 640×400、object-fit=contain；结果 SVG viewBox=`0 0 640 400`，存在 1 个框 |
| 后端断开 | 实际停止 Uvicorn 后刷新页面，显示“后端未连接”“运行模式未确认”“后端服务不可用，请确认 FastAPI 已启动后重试。”；模型选项和提交禁用 |
| 浏览器脚本错误 | 正常三个页面测试期间，浏览器捕获的 error 日志为空 |
| 前端生产构建 | `npm run build` 成功，有单个 chunk 大于 500 kB 的提示；错误提示微调后再次构建成功 |
| 原算法文件 | `git diff HEAD -- . ':!system'` 无差异；无算法文件新增 |
| 忽略规则 | venv / node_modules / dist / env / 缓存 / 数据 / 权重 / 截图被忽略；依赖锁和 env 示例未被忽略 |

9 项后端测试分别覆盖：不导入算法库；EXIF 方向；健康检查/模型状态；JPEG及无目标；空/缺失/损坏/不支持文件；非法和缺失元数据；文件/尺寸上限；未实现 backend 明确启动失败；模拟框确定性/坐标/聚合字段。

测试采用内存生成或 `/private/tmp/auxdet-s01-smoke/` 下的合成图像，不使用论文数据或模型权重。灰底小亮块只是上传夹具，不能作为真实红外检测结果。

## 截图

本机截图位于 `system/docs/screenshots/`，已忽略，不随 Git 自动同步：

- `01-detection.jpg`：浏览器模拟检测成功。
- `02-records.jpg`：空记录页。
- `03-experiments.jpg`：离线表格与 0～100% 柱状图。
- `04-backend-disconnected.jpg`：停止后端后的真实错误状态。

## 未执行或未实现

- 没有在 Windows WSL / Python3.9 算法环境安装依赖或运行真实推理；Mac Python3.9 测试不替代 WSL 部署验证。
- 没有重新运行论文实验，没有验证真实模型精度、GPU、延迟或显存。
- 无目标已在 API 单元测试覆盖（8×8 返回空检测及 null 最高分）；浏览器无目标流程未完成独立复核。异常文件/参数由 API 测试覆盖，浏览器提交损坏文件尚未独立复核。
- 没有做高并发、生产安全/反向代理部署或所有浏览器兼容性测试；S01 仅本机开发联调。
- 数据库、结果下载和真实 AuxDetDetector 未实现，界面相应功能禁用。
- 调试服务在验收后停止；按 README 的两个终端命令重新启动。

本阶段结束于 S01，不进入后续模型接入阶段。
