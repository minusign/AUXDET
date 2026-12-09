# S05 最终部署与验收记录

## 阶段范围与环境

本阶段只做启动收尾、离线运行审查和验收文档；不增加页面/检测功能，不改算法、模型配置、权重或论文结果，不训练。开发分支为 `feat/auxdet-system`；开发环境是 Mac 本地系统 mock 环境。目标部署环境为 Windows WSL2 Ubuntu 24.04，项目 `/home/user/projects/AUXDET`，沿用 `/home/user/envs/auxdet`、`~/activate_auxdet.sh`、Python 3.9、PyTorch 2.0.1、Torchvision 0.15.2、MMCV 2.1.0、MMEngine 0.10.7、CUDA 11.7 和 RTX 4060 Laptop GPU（8 GB）。

本机没有执行 WSL、CUDA 或真实模型启动验收。S05 WSL 验收清单见文末；Mac mock 和已有单图记录不能替代该项验收。

## 启动方式与安全边界

- `scripts/start_wsl.sh`：定位仓库根目录，source 已有激活脚本；检查目标 Python 环境、Python/Node/npm、FastAPI/Pillow/算法包、CUDA、四个模型文件、本地 Vue/Vite 依赖和 8000/5173 端口；设置 `PYTHONPATH`、`CUBLAS_WORKSPACE_CONFIG`、`CUDA_VISIBLE_DEVICES`，以 `DETECTOR_BACKEND=auxdet` 单 worker 启动 API 与 Vite，并检查 API 模式、两个模型文件可用标记及前端响应。
- `scripts/start_mock.sh`：复用 `system/backend/.venv` 与已有 `node_modules`，明确设置 `DETECTOR_BACKEND=mock` 后启动本机 API 和 Vite。
- 两个脚本均监听 `127.0.0.1`，不自动安装/更新依赖、不下载权重、不运行训练、不回退运行模式；端口冲突时报错，不结束其他进程。`Ctrl+C` 清理脚本直接启动的 API 与 Vite 子进程。
- 算法模型在首次选择时按需加载；健康检查确认 API 正常，不等于模型已完成推理。
- 仍保留 README 中的两终端手动启动方式供排错。

## 离线依赖检查

应用源码中的浏览器 API 请求使用相对 `/api` 路径，Vite 代理目标默认为 `127.0.0.1:8000`。检查 `system/` 应用代码未发现 CDN、在线字体、外部推理服务或模型自动下载调用。真实适配器在构建模型前清除 Backbone `init_cfg`，模型配置与权重必须已位于本机 AuxDet 仓库。前端运行依赖在 `package-lock.json` 中锁定并由本地 `node_modules` 提供，Python 依赖由已准备好的 WSL 环境提供。脱网启动仍以目标 WSL 上依赖目录、前端包和权重均已就绪为前提；本机尚未进行断网实测。

## 历史验收汇总

以下均来自 S01–S04 文档中的既有记录，不表示本阶段重新执行：

| 范围 | 已记录结果 | 验收边界 |
|---|---|---|
| Mac mock 基础系统 | S01：9 项后端测试；三页面、上传模拟检测、代理、损坏图片和断开提示浏览器联调 | Mock 不能证明真实模型结果 |
| WSL 指定样本真实推理 | S02：`05695.png`、Space/NIR；两个模型的服务适配器与原验证 pipeline 对照均 `allclose=True`、最大绝对差 0.0；Baseline 8 框、Improved 3 框。另有 `00100.png` Air/LWIR improved 浏览器展示记录 | 只覆盖文档列出的指定样本与当时流程；框数减少不能解释为误检减少 |
| Mac mock 检测交互 | S03：12 项后端测试及 9 项 Node 测试通过，生产构建通过；浏览器覆盖下载像素尺寸、详情大图、空检测、EXIF Orientation=6、重置和后端断开等记录 | 不代表 WSL 真实推理交互全部通过；没有测试所有 EXIF 方向 |
| SQLite 历史管理 | S04：20 项后端 unittest、9 项 Node 测试及生产构建通过；浏览器 mock 检测、查询、详情、下载、后端重启持久化及用户授权的单条临时记录删除均有记录 | 真实 AuxDet 模式下的 WSL 持久化流程仍待目标机验收 |

这些是阶段文档中的已有结果；未在本阶段重跑的部分不标记为 S05 新通过项。

## S05 本机检查

S05 本机实际检查：20 项后端 unittest 全通过，9 项 Node 测试全通过，`npm run build` 成功（保留既有大 chunk 警告），两个 Bash 脚本的 `bash -n` 和 `git diff --check` 通过。源码静态扫描只发现本机回环地址的 API 代理/健康检查，没有 CDN、在线字体或模型下载调用。ShellCheck 未安装，未运行。尝试启动 mock 一键脚本时，预检发现 8000 或 5173 已被占用，脚本明确退出且没有终止任何进程，因此本次没有完成该脚本的服务联调。以下项目必须在目标 WSL 上完成后由操作者补记：真实脚本端到端启停、CUDA/真实模型加载、真实检测 UI 全流程、服务重启后的历史持久化以及脱网运行。

## Windows WSL 最终验收清单

1. 保留当前 `system/.env`，确认 `DETECTOR_BACKEND=auxdet`、`AUXDET_ROOT=/home/user/projects/AUXDET`、`DEVICE=cuda:0`；确认 Baseline 与 Improved 的配置/权重路径均指向本机文件。
2. 在 WSL 项目目录运行 `bash system/scripts/start_wsl.sh`。核实输出 Python 位于 `/home/user/envs/auxdet`、CUDA/GPU 可用、两个模型文件可用、真实模式健康检查成功，浏览器打开 `http://127.0.0.1:5173`。
3. 分别用 `05695.png`（Space/NIR）选择 baseline 和 improved，确认页面标记真实模式、可完成推理、可查看框/分数/原图和结果大图、PNG 下载不含 MOCK。记录结果，不把输出框数差解释为精度变化。
4. 用 `00100.png`（Air/LWIR）核对改进模型及元数据输入。用一张可靠标注的平台/波段样本检查输入与标注一致；不按图像外观猜元数据。
5. 完成记录列表、文件名查询/分页、详情原图和检测框、历史 PNG 下载、单条删除确认。停止并重启服务，使用同一个 `SYSTEM_RUNTIME_ROOT` 确认记录仍在。测试真实数据时不要切换到 mock 数据库或删除其他用户记录。
6. 浏览实验结果页，说明这是已有离线四模型数据；图表纵轴截断为 77.5%–79.5%（不从 0 起），会视觉放大柱高差异。演示时同时报告具体数值，不把柱高差解释为统计显著性、因果效果或重新评估结果。
7. 通过 `Ctrl+C` 退出脚本，确认仅本脚本的两个服务停止。端口占用测试时不结束未知程序。
8. 断开外网后在依赖、权重均已本机准备的状态下再次启动并打开页面，验证无运行时 CDN/在线字体/权重下载依赖。将断网结果另行记录。

## 已知限制

- 尚未在 WSL2 实际运行新增的一键脚本；模型路径、GPU 检查、服务信号处理及前端访问仍需目标环境验收。
- 尚未做脱网实测；系统本身使用开发服务器，不提供公网/生产反向代理、安全加固或多用户并发部署。
- 真实模型首次加载发生在首个对应模型推理请求，可能需要等待；健康状态中的 GPU 可用性不能证明模型已加载。
- 既有测试范围和数据边界分别见 [S01](S01-validation.md)、[S02](S02-validation.md)、[S03](S03-validation.md)、[S04](S04-validation.md)。
- 前端生产构建已有大 chunk 警告；非阻塞，本阶段不做拆包重构。
