# S03 图像检测核心功能验收

开发分支：`feat/auxdet-system`。开发前 HEAD：`287aa68b5d75033d8d1e93786ffe03cb2ea438df`，工作区干净。本阶段未提交、推送，也未进入 S04。验收日期：2026-12-09。

## 实现与边界

- 保留现有 Element Plus 三页面。检测页增加原图/结果大图弹窗、原尺寸 PNG 下载，未增加后台图片存储。
- `ResultImage.vue` 使用 SVG；`detectionDrawing.js` 为 SVG 和 Canvas 提供同一套图像坐标、线宽和标签布局。框直接使用当前响应的 bbox，标签仅显示 `score.toFixed(2)`；上方不足则放下方，标签矩形限制在图像范围内。未扩大 bbox、筛选检测结果或重新融合 Quality。
- Canvas 先绘制已解码的当前原图，再绘制原响应的框和分数；尺寸严格等于响应原图宽高。浏览器 naturalWidth/Height 与响应不一致时拒绝结果/导出，防止错位。导出不调用检测接口。
- 文件名为 `<原名>_<模型ID>_result.png`；模拟模式为 `<原名>_<模型ID>_mock_result.png`，图中始终绘制 `MOCK`，包括空结果。
- 空检测为成功结果：目标数 0、最高分“无”、提示“未检测到目标”，允许下载。未检测、失败或旧结果失效时禁用下载。
- 参数同步 watch、重新上传、重置和卸载均使旧请求失效。AbortController 取消前端等待，revision 校验阻止迟到响应恢复旧结果；不保证中止后端已经开始的 GPU 工作。重置仍可在等待期间使用，恢复 improved，平台/波段清空。
- 上传会真实解码检查，非法扩展名、超限或损坏文件有提示。重新上传、重置和离开检测页释放上传 Object URL；导出 URL 延迟释放，Canvas 编码结束后释放缓冲区。
- 后端、模型、预处理、元数据编码、score threshold、NMS、配置和权重均未修改。真实请求失败不会回退到 mock。

## Mac 自动检查

在已有环境中执行，没有安装依赖：

```bash
# 仓库根目录
(cd system/backend && .venv/bin/python -m unittest discover -s tests -v)
node --test system/frontend/tests/*.test.js
(cd system/frontend && npm run build)
git diff --check
```

- 原有后端 12 项 unittest：通过。含 API 校验、空结果、异常及真实适配器轻量替身；不等于 CUDA 验收。
- 前端 9 项 Node 内置测试：通过。5 项绘图/编码测试覆盖四边标签、非正方形及极小图、bbox 不变、空结果 MOCK、PNG 尺寸和编码失败；4 项实际组件 setup + Vue reactivity 测试覆盖重复提交、空成功、参数失效、迟到响应、重置、替换上传、卸载释放及网络失败不回退。
- 前端生产构建：通过；仍有现有大 chunk 提示（>500 kB），未新增依赖或拆包方案。
- `git diff --check` 通过；正式算法及后端文件无 diff。

## Mac 实际浏览器检查

复用本地 mock 后端 `127.0.0.1:8000` 及 Vite `127.0.0.1:5173`，通过浏览器真实上传、点击、下载，未加载算法权重：

| 场景 | 实际结果 |
|---|---|
| 三页面 | 图像检测、检测记录、实验结果均可切换；回到检测页为清空状态 |
| 非正方形 PNG | 640×400，Space/NIR，improved；mock 中心框 `[310,190,330,210]`，分数 0.80；红框、分数及 MOCK 可见 |
| 原图/结果大图 | 两种弹窗均打开并关闭；原宽高比保留，结果弹窗显示同一检测框和分数 |
| 实际下载 | 浏览器生成 PNG，用 Pillow 独立解码确认 640×400；检查红色标签、框边及 MOCK 背景像素；框边存在正常抗锯齿 |
| 无目标 | 8×8 mock fixture 返回空框；显示 0/无及无目标提示；下载 PNG 为 8×8，含 MOCK |
| 新上传/模型切换 | 新上传清空结果；从 improved 切 baseline 清空统计并禁用下载 |
| 重置 | 清空图像、结果、错误；恢复 improved，平台/波段需重新选择 |
| 损坏 PNG | 文本伪装的 `.png` 被浏览器解码拒绝，显示明确提示，不可提交 |
| EXIF JPEG | 编码尺寸 120×80、Orientation=6 的人工 fixture，浏览器及后端返回均为 80×120；导出也是 80×120，右上方向色块像素与 Pillow EXIF 归正结果一致 |
| 后端断开 | 独立临时 Vite 5174 代理到无服务端口；显示“后端未连接”及服务不可用，开始检测禁用；验收后关闭临时 Vite，没有停止用户原服务 |

这里只确认上述 mock 样本和当前浏览器行为。靠近四边的预测框通过合成布局单元测试检查；未在真实模型的边缘目标样本中逐一验收。正在推理时重置的竞态通过受控异步单元测试验证，未在 WSL GPU 中人为延迟请求重演。EXIF 只实际测试 Orientation=6，不能宣称所有方向、浏览器及格式都通过。

## 已生成的本地证据

以下均位于 `system/docs/screenshots/`，被现有 `.gitignore` 排除，不随 Git 同步；是人工 mock fixture，不是论文检测结果：

- `s03-detection-page.jpg`
- `s03-original-dialog.jpg`
- `s03-result-dialog.jpg`
- `s03-empty-result.jpg`
- `s03-backend-offline.jpg`
- `mock-upload_improved_mock_result.png`（实际浏览器下载的 640×400 PNG 副本）
- `empty-mock_improved_mock_result.png`（实际浏览器下载的 8×8 PNG 副本）
- `orientation-6_improved_mock_result.png`（实际浏览器下载的 80×120 PNG 副本）

## Windows WSL 后续验收

继续使用现有 `~/envs/auxdet`、RTX 4060 Laptop GPU，不新建环境、不重复备份、不安装依赖。同步本阶段前端及文档/测试文件，保留已有 `system/.env`。终端一：

```bash
cd /home/user/projects/AUXDET
source ~/activate_auxdet.sh
which python  # 确认已有 ~/envs/auxdet
export PYTHONPATH=/home/user/projects/AUXDET
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# 原 system/.env 保持 DETECTOR_BACKEND=auxdet、DEVICE=cuda:0 和原权重路径
cd system/backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file ../.env
```

终端二（已有前端依赖无需重装）：

```bash
cd /home/user/projects/AUXDET/system/frontend
node --test tests/*.test.js
npm run build
npm run dev
```

Windows 浏览器打开 `http://localhost:5173/detect`：

1. 先确认真实推理模式，再复用 `05695.png` Space/NIR，分别测试 baseline/improved。S02 该样本已通过适配器与验证 pipeline 对照，记录见 [S02-validation.md](S02-validation.md)。
2. 复核 `00100.png` Air/LWIR、improved 的真实结果大图、分数和下载；下载名称不应含 mock，图像不应含 MOCK。
3. 用图片查看器核对导出原像素尺寸、方向、框和分数；确认下载不触发新的 `/api/detect` 请求。记录实际 HTTP 输出，不补写未提供的结果。
4. 选择真实边缘框、非正方形及 EXIF 图片验证两种大图/导出；每张图使用可靠平台和波段。若没有合适真实样本，明确标为待验证，不更改阈值制造结果。
5. 复核切换三个参数、替换图片、重置及推理期间重置，不残留旧图框；重置后平台/波段空白。
6. 空输出可以下载；实际真实模型空输出样本尚未在本阶段提供，不能用 Mac 的 8×8 mock 代替真实推理验收。
7. 停止自己启动的后端后检查提示，重新启动可重试；损坏图片应直接报错，无真实→模拟回退。

S03 的 WSL 新增交互尚未实际执行。S02 指定样本真实结果已经验收，两者不能混为同一范围。没有新增持久化历史、数据库或其他 S04 功能。
