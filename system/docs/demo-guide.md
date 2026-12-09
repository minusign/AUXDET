# AuxDet 系统答辩演示说明

## 启动与关闭

Windows WSL2 真实模式在项目目录执行：

```bash
cd /home/user/projects/AUXDET
bash system/scripts/start_wsl.sh
```

脚本使用 `~/activate_auxdet.sh` 激活既有 `~/envs/auxdet`，检查 Python/CUDA、两个模型配置与权重、前端依赖和本机端口，再启动单 worker FastAPI 与本机 Vite。浏览器访问 `http://127.0.0.1:5173`。按 `Ctrl+C` 只停止脚本启动的 Uvicorn 和 Vite 进程。端口已被占用时脚本报错退出，不会杀掉占用程序。

Mac 本地只用于 mock 演示：

```bash
cd /Users/aaash/Documents/2026夏/AUXDET/AUXDET
bash system/scripts/start_mock.sh
```

Mac 使用已存在的 `system/backend/.venv` 和 `system/frontend/node_modules`，不自动安装依赖。两个脚本都只监听 `127.0.0.1`，不对公网开放。API 文档为 `http://127.0.0.1:8000/docs`。真实模式错误不会降级为 mock；启动前应确认 `system/.env` 设置 `DETECTOR_BACKEND=auxdet`、本机模型文件路径可用。真实模型在首次选择对应模型时按需加载。

如需逐项排错，也可使用 [README 中的双终端命令](../README.md#手动启动与排错备用方式)。不要同时启动脚本和备用命令。演示结束按 `Ctrl+C`，确认服务已退出。

## 图像检测

打开“图像检测”，选择本机 PNG 或 JPEG 图片，选择模型、观测平台和波段，再点击开始检测。支持的模型为原始 AuxDet（Baseline）和改进 AuxDet（P2 RAH-MoE + Quality）；真实模式下切换模型会按需加载对应检查点。观测平台可选 Air、Land、Space，波段可选 LWIR、NIR、SWIR，应依据验证集标注或已知样本记录填写，不能凭图像外观推断。

演示候选图片是既有 WSL 单图验收使用的 `05695.png`（Space/NIR）和 `00100.png`（Air/LWIR）。请在目标 WSL 数据目录中确认文件存在，并按标注选择元数据。`05695.png` 既有验收中 Baseline 返回 8 个框、Improved 返回 3 个框；此数量差异未经 GT 逐框核查，不能解释成误检减少或性能提升。演示时应如实展示当前样本的预测框和分数。

检测完成后可查看原图或结果大图，下载原始像素尺寸的 PNG。Mock 模式会清楚标注模拟结果，不能当作模型推理结果。无目标是合法成功结果，目标数为 0、最高分显示“无”，结果图仍可下载。

## 检测记录

每次成功检测自动保存到当前运行模式对应的 SQLite 历史记录。进入“检测记录”可按文件名查询、分页、查看详情和下载保存的结果；删除单条记录前有确认提示。Mock 和 AuxDet 数据分开存储，Mock 行会显示模拟标记。系统数据默认在 `system/runtime/`，不要把该目录指向数据集或论文实验目录。

## 实验结果

“实验结果”页是已完成的 WideIRSTD-Full 四模型 24 Epoch 离线实验数据展示，不是当前上传图片的实时评价，也不会在打开页面时运行验证集。AP50、Recall 和参数量为已有实验汇总值。柱状图纵轴截断为 77.5%–79.5%，不从 0 起，视觉上会放大柱高差异；讲解时同时报告具体数值和坐标范围，不能据柱高声称统计显著提升或因果贡献。

## 常见启动问题

- 找不到 `~/activate_auxdet.sh` 或环境不匹配：在 WSL 检查现有算法环境及激活脚本路径；不要新建环境或升级依赖。
- CUDA 不可用：检查 WSL2 GPU 支持、NVIDIA 驱动可见性和激活脚本设置的 CUDA 库路径。真实启动失败不会回到 mock。
- 配置/权重不存在：检查 WSL 本地 `AUXDET_ROOT`、`system/.env` 中四条文件路径及迁移完整性；启动脚本不会下载权重。
- 端口 8000 或 5173 占用：脚本会提示并退出。检查占用者后由操作者决定处理，不要为启动系统直接终止未知进程。
- 页面打不开或后端状态异常：查看启动终端日志，确认两个进程均在运行；浏览器只访问本机 `127.0.0.1`。
- 真实检测失败或显存不足：记录选择的模型和完整错误提示，检查设备与模型文件；不改阈值、不换 mock 冒充真实结果。
- 没有历史记录：确认当前模式及 `SYSTEM_RUNTIME_ROOT`；Mock 与真实模式使用各自数据库，切换模式不会合并记录。
