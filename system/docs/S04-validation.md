# S04 检测历史记录管理

分支：`feat/auxdet-system`。开发起始 HEAD：`9dd2d84f2e7c9fc3c7644858f9ae6e78bf509474`（S03 完成提交），起始工作区干净。验收时间：2026-12-09。S04 仅修改 `system/`；不涉及 S05。

## 存储设计

使用 Python 标准库 `sqlite3`，运行目录默认为 `system/runtime/`，相对路径始终相对代码中的 system 根目录解析，而非进程 cwd。`SYSTEM_RUNTIME_ROOT` 可覆盖根目录。每种运行模式独立保存：

```text
system/runtime/
├── mock/records.db       # 仅 mock 模式
│   └── images/<32位uuid>.png
└── auxdet/records.db     # 仅真实 AuxDet 模式
    └── images/<32位uuid>.png
```

`system/runtime/` 已加入 `.gitignore`。禁止将其设置为数据集或论文实验目录。

`records` 表：

| 列 | 类型/约束 | 说明 |
|---|---|---|
| `record_id` | TEXT PRIMARY KEY | 32 位服务端 UUID hex |
| `original_filename` | TEXT NOT NULL | 用户上传的原文件名，只用于显示和查询 |
| `image_name` | TEXT NOT NULL UNIQUE | 服务端生成的 `<record_id>.png` |
| `model` | TEXT NOT NULL | baseline / improved |
| `mode` | TEXT NOT NULL | mock / auxdet，并用于查询隔离 |
| `view` | TEXT NOT NULL | 原请求平台 |
| `band_type` | TEXT NOT NULL | 原请求波段 |
| `image_width`, `image_height` | INTEGER NOT NULL | EXIF 归正后原始像素尺寸 |
| `target_count` | INTEGER NOT NULL | 保存的预测框数量，包括 0 |
| `max_score` | REAL NULL | 空结果为 NULL |
| `detections_json` | TEXT NOT NULL | 原 bbox、score、label JSON |
| `created_at` | TEXT NOT NULL | UTC ISO 时间，微秒精度 |

图片保存为现有检测函数接收的同一份 EXIF 归正 RGB 像素的 PNG，不再次 Resize、预处理或推理。图片先写同目录临时文件，再改名，最后写数据库；数据库失败时清理该图片并返回 HTTP 500，前端不显示检测成功。完全断电或进程被强制终止可能留下图片/数据库之间的不一致孤儿，当前未实现启动清理程序。

## API

所有接口按当前 FastAPI 进程模式访问对应数据库。SQL 参数均绑定；分页限制 `page>=1`、`1<=page_size<=100`，前端默认 10。文件名搜索为不把 `%`、`_` 解释成通配符的子串匹配。图片路径只从数据库记录 ID 映射到受限 UUID 文件名，客户端不能传文件系统路径。

| 方法和路径 | 行为 |
|---|---|
| `POST /api/detect` | 原响应增加 `record_id`；检测成功（包括 0 个框）后保存一条记录和标准化原图；推理或存储失败不返回成功 |
| `GET /api/records?keyword=&page=1&page_size=10` | 按时间倒序返回当前 mode 的摘要页及 total |
| `GET /api/records/{record_id}` | 完整历史元数据、统计和原始检测框 |
| `GET /api/records/{record_id}/image` | 返回保存的 PNG 原图 |
| `DELETE /api/records/{record_id}` | 删除单条记录和对应图片；成功 204，不存在 404，非法 ID 422 |

## 页面行为

记录页从 FastAPI/SQLite 取数据，支持文件名查询、重置、10 条分页、缩略图、加载/错误/空状态。Mock 模式以提示和行标签标记。查看详情从详情 API 取预测，再从图片 API 取原图，复用 `DetectionPreview.vue`、`ResultImage.vue` 和 `detectionDrawing.js`；历史下载在浏览器使用存储时的 bbox/score 绘制原尺寸 PNG，不调用模型。删除先弹二次确认，成功后刷新当前页；若当前页已不存在则回到最后有效页。

## 自动测试

后端使用临时 SQLite 和图片目录，自动清理，不污染 `system/runtime/`；Mock 和 auxdet store 隔离测试不加载 torch。运行：

```bash
cd system/backend
.venv/bin/python -m unittest discover -s tests -v
cd ../frontend
node --test tests/*.test.js
npm run build
```

本机实际结果：20 项后端 unittest 全通过（原 12 项 + 8 项记录 API 测试），覆盖成功和空检测持久化、重开应用读取、失败不保存、存储错误清理图片、文件名筛选及分页、详情和像素图片、删除数据库行及文件、非法/不存在 ID、Mock/AuxDet 隔离。前端 9 项 Node 测试通过（S03 导出/状态测试），生产构建通过，保留既有大 chunk 提示。算法依赖检查仍通过；无新依赖。

## 实际浏览器与重启验收

以下使用本轮启动的临时 mock FastAPI/Vite 服务、临时运行根目录和测试图片；未操作此前运行的 S03 服务，不加载真实权重。

1. 已上传 240×160 临时 PNG 并执行 mock 检测，记录含 UUID；后端返回 HTTP 200。首次 HMR 仍显示 S03 成功 toast，但记录页已能读取保存记录；代码已更新为显示“历史记录已保存”，前端构建通过。
2. 已打开记录页，看到模拟标记、原图缩略图、文件名、模型、Space/NIR、1 个框和检测时间。填入 `s04` 后触发查询，记录保留。
3. 已打开详情核对全部元数据、240×160 尺寸和 0.80 最高分，历史 PNG 下载成功；Pillow 确认 `PNG 240×160`。详情截图及下载文件位于下方路径。
4. 已停止临时后端并以同一 `SYSTEM_RUNTIME_ROOT` 重启；浏览器刷新后记录仍在，原图缩略图及详情均返回 200 并可读取。
5. 已通过记录页删除二次确认删除唯一临时测试记录。界面刷新为空列表（0 条），显示“检测记录及图片已删除”；图片 API 返回 `{"detail":"检测记录不存在或已删除。"}`。SQLite 中该 UUID 行不存在，对应 UUID PNG 文件不存在。API 自动测试还覆盖 204、二次删除 404、数据库删除失败时还原图片。
6. 小尺寸空检测的 API 持久化在自动测试通过；浏览器端 8×8 历史查看/下载未执行。

重启验收时应再次使用同一个 `SYSTEM_RUNTIME_ROOT`。如果换了目录，会得到另一套新数据库，不能据此判断数据丢失。

实际截图及文件（位于被 Git 忽略的 `system/docs/screenshots/`）：`s04-record-list.jpg`、`s04-record-detail.jpg`、`s04-history-download.png`。浏览器使用的 `/private/tmp/auxdet-s04-runtime` 中，S04 创建的历史记录行及其 `mock/images/c479c3d89e04417d9c01646e6afbe045.png` 已按授权删除；临时 SQLite 文件和源测试输入 `s04-browser-test.png` 保留，未删除其他内容。临时 FastAPI/Vite 进程已停止。

### 临时记录删除授权复核（2026-12-09）

按用户授权，仅复核 `/private/tmp/auxdet-s04-runtime` 下本轮 S04 的临时数据：以只读方式查询 `mock/records.db`，`records` 表为空；检查 `mock/images/`，目录中没有对应记录图片。SQLite 文件、`s04-browser-test.png` 测试输入及运行目录均保留。结合上面的浏览器删除确认、删除后列表 0 条及图片 API 返回记录不存在，单条记录和对应图片删除验收通过。没有触碰该临时目录以外的文件或任何正式系统运行数据。

## WSL 验收

同步 S04 代码，在 WSL 继续使用现有 `~/envs/auxdet`、已有算法依赖和 RTX 4060 Laptop GPU，不新建环境、不备份、不安装或升级算法依赖。保留 `system/.env` 中真实配置和模型权重路径，终端一：

```bash
cd /home/user/projects/AUXDET
source ~/activate_auxdet.sh
which python  # 应位于已有 ~/envs/auxdet
export PYTHONPATH=/home/user/projects/AUXDET
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd system/backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file ../.env
```

终端二：

```bash
cd /home/user/projects/AUXDET/system/frontend
npm run dev
```

浏览器执行上传→真实检测→记录列表→查看→下载→停止并重启后端（使用原 `.env` 和相同运行目录）→刷新列表→删除。删除前确认当前 `DETECTOR_BACKEND=auxdet`，避免清理 mock/真实错误数据库。不要删除或覆盖既有论文实验结果。另用现有 mock 环境分别验收 mock 存储；WSL 测试结果由执行者补记，本 Mac 结果不替代 GPU/WSL 真实验收。
