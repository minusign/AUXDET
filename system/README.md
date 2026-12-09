# 基于元数据融合的红外小目标检测系统

本系统用于红外小目标图像检测，支持原始 AuxDet 与改进模型的真实推理、观测元数据输入、结果下载及 SQLite 历史记录管理。已有 WSL 指定样本推理对照的范围见 [S02-validation.md](docs/S02-validation.md)；Mac mock 结果不能替代真实模型验收。WSL 一键启动、真实模式历史持久化及脱网运行尚待目标环境完成最终验收，见 [S05-validation.md](docs/S05-validation.md)。

## 目录

```text
system/
├── backend/
│   ├── app/
│   │   ├── main.py                 # 应用创建、运行模式检查
│   │   ├── config.py               # 配置、上传限制及运行目录
│   │   ├── records.py              # sqlite3 持久化及图片文件
│   │   ├── schemas.py              # API 输入输出契约
│   │   ├── api/routes.py           # 系统 API
│   │   └── detectors/
│   │       ├── base.py             # 检测器接口
│   │       ├── mock_detector.py    # 确定性模拟结果
│   │       └── auxdet_detector.py  # 真实模型适配器
│   ├── tests/test_api.py
│   ├── tests/test_records.py
│   ├── requirements.txt            # 固定版本的运行依赖
│   ├── requirements-dev.txt        # 测试依赖
│   └── requirements-dev.lock.txt   # 本次实际安装的完整依赖快照
├── frontend/
│   ├── src/
│   │   ├── api/index.js            # 相对 /api 路径和统一错误处理
│   │   ├── components/DetectionPreview.vue # 普通预览及大图弹窗
│   │   ├── components/ResultImage.vue      # 共用 SVG 检测结果
│   │   ├── utils/detectionDrawing.js       # 标签布局及原尺寸 PNG 导出
│   │   ├── layouts/SystemLayout.vue
│   │   ├── router/index.js
│   │   ├── views/                 # 图像检测、检测记录、实验结果
│   │   ├── App.vue
│   │   ├── main.js
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── scripts/smoke_test_auxdet.py
├── scripts/start_wsl.sh            # WSL 真实模式本机启动及预检
├── scripts/start_mock.sh           # Mac mock 模式本机启动
├── docs/S01-validation.md         # S01 历史验收记录
├── docs/S02-validation.md         # 已执行 WSL 对照及验收边界
├── docs/S03-validation.md         # 下载、大图和状态管理验收
├── docs/S04-validation.md         # SQLite 历史记录管理验收
├── docs/S05-validation.md         # 最终部署及待 WSL 验收项目
├── docs/demo-guide.md             # 答辩演示步骤
├── .gitignore
└── .env.example
```

## 启动

已准备好系统依赖后，Mac mock 演示可直接运行：

```bash
bash system/scripts/start_mock.sh
```

Windows WSL2 真实模式使用已存在的 AuxDet 算法环境及模型文件：

```bash
cd /home/user/projects/AUXDET
bash system/scripts/start_wsl.sh
```

两个启动脚本只监听 `127.0.0.1`，均启动单 worker 后端和现有 Vue 前端，按 `Ctrl+C` 停止本脚本启动的服务。端口被占用时脚本提示并退出，不终止其他程序。WSL 脚本检查现有 `~/activate_auxdet.sh`、`~/envs/auxdet`、CUDA、四个模型文件和前端本地依赖；不安装依赖、不下载权重、不训练。真实推理失败时不会降级成 mock。真实模型按需在首次选中时加载。

浏览器打开 `http://127.0.0.1:5173`，API 文档为 `http://127.0.0.1:8000/docs`。详细演示步骤见 [答辩演示说明](docs/demo-guide.md)。WSL 部署验收状态见 [S05-validation.md](docs/S05-validation.md)；脚本须在目标 WSL 环境实际执行后才能完成部署验收。

## 手动启动与排错备用方式

以下 Mac 命令用于首次建立独立系统开发环境；WSL 不执行此安装步骤，也不安装/升级 AuxDet 算法依赖。

下面以仓库根目录为起点。系统环境与原算法环境分离，不修改根目录依赖。

首次安装后端：

```bash
cd system
cp .env.example .env
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

后端要求 Python 3.9 或以上，本次实际用 Python 3.9.6 验证。不要在原 AuxDet 虚拟环境中执行上述安装。若只修改示例文件而未复制为 `.env`，仍默认使用 mock 模式。

Mac 终端一，从仓库根目录启动后端：

```bash
cd system/backend
source .venv/bin/activate
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --env-file ../.env
```

Mac 终端二，从仓库根目录准备并启动前端：

```bash
cd system/frontend
npm ci
npm run dev
```

打开 http://127.0.0.1:5173 。FastAPI 文档为 http://127.0.0.1:8000/docs 。前端开发端口固定为 5173；已占用时明确失败，不自动换端口。

Node 要求 >=18，本次实际 Node 25.1.0 / npm 11.6.2。建议新环境使用仍受支持的 Node LTS。前端 `.env` 位于 `system/`，Vite 自动读取；后端通过 `--env-file` 读取。修改配置后重新启动服务。

```dotenv
DETECTOR_BACKEND=mock
VITE_API_PROXY_TARGET=http://127.0.0.1:8000
```

只将 `VITE_` 前缀变量用于可公开的前端配置。浏览器只请求同源相对 `/api`，由 Vite 转发到后端，不需要在组件中配置服务器路径或跨域。

生产构建：

```bash
cd system/frontend
npm run build
```

产物为 `dist/`。当前只验证开发代理；`npm run preview` 仅预览静态构建，未配置生产 API 反向代理，不作为完整部署方案。

## 接口契约

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/api/health` | 运行模式；真实模式下区分 GPU 可用性和已加载模型 |
| GET | `/api/models` | baseline / improved；真实模式报告文件存在与实际加载状态 |
| POST | `/api/detect` | multipart 文件上传、显式元数据校验及成功后保存历史记录，响应含 `record_id` |
| GET | `/api/records?keyword=&page=1&page_size=10` | 当前 mock/auxdet 模式的文件名查询和分页列表 |
| GET | `/api/records/{record_id}` | 完整历史检测结果与元数据 |
| GET | `/api/records/{record_id}/image` | 历史原图 PNG |
| DELETE | `/api/records/{record_id}` | 删除一条记录及系统保存的图片（204） |

`POST /api/detect` 字段：

| 字段 | 允许值 |
|---|---|
| image | 可解码的 PNG / JPEG 文件，最多 20 MiB |
| model | baseline / improved |
| view | Air / Land / Space，必须提供 |
| band_type | LWIR / NIR / SWIR，必须提供 |

单边不超过 8192 像素，总像素不超过 16,000,000。不仅检查扩展名，还用 Pillow 验证文件格式并完整解码。错误返回 FastAPI 标准 `{"detail": ...}`：空/损坏文件 400，文件超限 413，不支持格式 415，参数缺失/非法或尺寸超限 422。

```bash
curl http://127.0.0.1:8000/api/health
curl -X POST http://127.0.0.1:8000/api/detect \
  -F 'image=@/absolute/path/example.png' \
  -F 'model=improved' -F 'view=Space' -F 'band_type=NIR'
```

例如 640×400 图像的模拟响应：

```json
{
  "mode": "mock",
  "message": "模拟检测结果，非真实模型推理",
  "model": "improved",
  "view": "Space",
  "band_type": "NIR",
  "image_width": 640,
  "image_height": 400,
  "target_count": 1,
  "max_score": 0.8,
  "detections": [
    {"bbox": [310, 190, 330, 210], "score": 0.8, "label": "Target"}
  ]
}
```

所有 bbox 使用 `[x1,y1,x2,y2]` 图像像素坐标，不 Resize。JPEG 按 EXIF 方向归正，返回归正后宽高，与现代浏览器显示方向一致。前端原图使用 `object-fit: contain`，结果 SVG 使用原图宽高作为 viewBox，两侧区域等大，等比例完整显示。

MockDetector 不分析像素、不使用随机数。最短边 >=16 时，按宽高确定性生成中心框和固定模拟分数 0.8；最短边 <16 返回空数组，供验证无目标状态。两种模型使用同一模拟规则，平台/波段仅校验并回传，不据此宣称性能。数量与最高分由实际 detections 计算，空结果最高分为 null。

上传图像会按运行模式持久化，检测结果与 SQLite 历史记录绑定；普通检测页仍在重新上传、离开或重置时释放浏览器 Object URL。历史数据默认存放在被 Git 忽略的 `system/runtime/`，不纳入版本控制，不使用 `data_root` 或论文实验目录。框架处理 multipart 时可能使用临时文件，该行为不等于业务数据存储。20 MiB 业务限制在读取上传文件时执行，并非生产入口的请求体限流。

## 测试

```bash
cd system/backend
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

如需复用本次完整依赖版本，可在独立新环境安装 `requirements-dev.lock.txt`；它是 Mac/Python3.9 实际快照，WSL 的 wheel 可用性仍需当地验证。前端使用 `npm ci` 复用 package-lock。S03/S04 前端测试不需要安装新依赖：

```bash
cd system/frontend
node --test tests/*.test.js
npm run build
```

实际执行记录及截图见 [S03-validation.md](docs/S03-validation.md) 和 [S04-validation.md](docs/S04-validation.md)，历史验收见 [S01-validation.md](docs/S01-validation.md)。

S01–S04 验收文档保留各阶段当时的功能状态和测试边界，其中“未实现”等描述不代表当前系统状态；当前部署总结及待验收项以 [S05-validation.md](docs/S05-validation.md) 为准。

## 历史记录持久化

每次检测成功（含零目标）时，把完整的原始 bbox/score/label、模型与运行模式、平台、波段、图像尺寸、目标数、最高分、原文件名和 UTC 时间写入 SQLite；图片保存为处理过 EXIF 方向的原图像素 PNG，不重新预处理或推理。图片先写临时文件再原子改名，数据库插入失败会尽力清理该文件；存储失败返回 HTTP 错误，不报告成功。

默认运行目录相对 `system/` 解析，可用 `SYSTEM_RUNTIME_ROOT` 覆盖；最终按模式进入 `mock/` 或 `auxdet/`。目录在 `system/.gitignore` 中排除，禁止指向数据集和论文实验目录。SQLite 查询采用参数绑定，搜索按原文件名子串字面匹配；分页每页 1–100，前端默认 10。删除只接受记录 ID，通过数据库映射访问 UUID 文件名，不能传客户端路径。

## 完成范围与限制

- 已完成三个页面、统一请求封装、真实健康检查、上传和元数据校验、后端模拟检测、等比例结果展示、离线实验表与图。
- 默认改进模型；平台和波段必须选择。加载期间禁止重复提交，切换参数清除旧结果。断开后端会显示连接失败，模型列表可手动重试。
- 图像检测支持原图及结果大图、PNG 下载。导出只含原尺寸图像、原检测框和两位小数分数；mock 文件名含 `_mock_`，图像含 `MOCK`。成功但无目标也可下载。
- 重新上传、切换模型/平台/波段使旧结果失效；重置中止前端等待并清空结果，恢复改进模型，平台/波段必须重选。取消请求不保证取消后端已开始的 GPU 计算，但迟到响应不会写回。
- 检测记录使用 Python 标准库 sqlite3 和服务端 UUID 文件名；`system/runtime/mock/` 与 `system/runtime/auxdet/` 分开保存数据库及方向归正 PNG。查询分页、详情、原图读取和单条删除已实现。Mock 记录显式标记。详情参见 [S04 验收记录](docs/S04-validation.md)。
- 实验结果页展示已有的 WideIRSTD-Full 四模型 24 Epoch 离线数据，不是单图实时评价；系统没有在此处重新计算 AP50 或 Recall，也不提供单图 AP/准确率。图表纵轴截断为 77.5%–79.5%，视觉上会放大柱高差异，讲解时应同时报告数值并避免据此夸大效果。
- SQLite 检测历史记录、查询、分页、详情、下载和单条删除均已实现。已有 WSL 指定样本推理对照见 S02；S03/S04 新增真实模式交互及持久化，以及 S05 启动脚本、脱网运行，仍待 WSL 最终验收。
- 本系统提供本机开发/演示服务，不提供公网生产部署、反向代理或安全加固；用户登录、批量和视频检测也未实现。
- 当前前端构建有 >500 kB chunk 提示，构建成功；此提示非阻断问题。

## 真实推理模式及 WSL 部署

`AuxDetDetector` 按配置按需加载单个 checkpoint，切换时释放旧模型；互斥锁覆盖加载、切换与推理。原配置验证 pipeline 的图像读取替换为内存 BGR 输入，去除 GT 加载，保留 Resize 和 PackDetInputs；data_preprocessor 只执行一次。推理输出不额外缩放、筛选或融合 Quality 分数。详见 [S02 验证和 WSL 操作](docs/S02-validation.md)。

真实模式要求 `DETECTOR_BACKEND=auxdet`、`AUXDET_ROOT` 和可用的 CUDA 算法环境；缺少配置、权重、依赖或显存时会明确报错，绝不自动返回模拟结果。两套模型文件路径可以通过 `.env.example` 中的变量覆盖。健康检查的 `real_inference_available` 表示 GPU 可用且模型已加载，不代表实际预测已经验证。

WSL 继续使用已有 `~/envs/auxdet` 和 RTX 4060 Laptop GPU，不新建算法环境、不重复备份、不重新安装依赖。按现有激活脚本设置 CUDA 库路径及 `PYTHONPATH`。

## Git 与运行文件

所有新增文件在 `system/`；算法源码、配置、权重与实验资料没有修改。运行数据库及图片被忽略，不纳入代码同步。开发分支 `feat/auxdet-system`，未自动提交或推送。

`.gitignore` 排除 node_modules、dist、.venv、.env、Python缓存、SQLite、uploads/results、权重、datasets、backups 和本地截图。保留 `.env.example`、依赖清单及锁文件。不要执行 `git add .` 批量暂存。
