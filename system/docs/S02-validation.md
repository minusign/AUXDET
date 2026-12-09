# S02 真实推理适配与验收

## 当前状态

代码已实现；Mac 已完成 mock 和轻量替身测试，**真实权重加载、CUDA、数据集单图对照及浏览器真实推理均未在 WSL 执行**。不得将替身测试视为真实模型验收。没有更改算法源码、训练配置、权重或数据。

## 已审计的源码路径

- `configs/auxdet/auxdet_r50_fpn_1x_voc.py` 继承 `configs/_base_/datasets/voc_aux.py` 及 `configs/_base_/models/faster-rcnn_r50_fpn.py`。当前验证 pipeline 是 `LoadImageFromFile → Resize(scale=(1024,1024), keep_ratio=True) → LoadAnnotations → PackDetInputs`。GT 在 Resize 后加载，供验证用；上传推理没有 GT，因此只移除 `LoadAnnotations`。如果实际保存配置 pipeline 不一致，适配器拒绝运行，等待重新审计。
- 读取图片默认 OpenCV BGR 三通道；灰度文件按彩色图读取为三通道。上传路径用 Pillow 解码为 RGB、按 EXIF 方向归正后转 BGR 数组，再送 `LoadImageFromNDArray`。`Resize` 只运行一次；`DetDataPreprocessor` 执行 BGR→RGB、mean `[123.675,116.28,103.53]`、std `[58.395,57.12,57.375]`、按 32 的倍数填充。原图、缩放后及填充尺寸可能不同。Pillow 和 OpenCV JPEG 解码或 EXIF 处理可能有细小差异，必须以单图对照实测；PNG 也需验证。
- `mmdet/datasets/voc_aux.py` 从 XML 获得原始 `width`、`height`、`view`、`band_type`，`PackDetInputs` 将它们和 `img_id`、`img_path`、`ori_shape`、`img_shape`、`scale_factor` 加入 `DetDataSample.metainfo`；`TwoStageDetector.extract_feat` 将 data_samples 传给 AuxFPN。上传使用实际解码宽高、用户选择的原始字符串，以及 `img_id='upload'`、`img_path=None`；后续其他字段由 pipeline 生成。
- `mmdet/models/necks/aux_fpn.py` 的 `MetaFeatureProcessorWithSem.forward` 以 `[Air, Space, Land]` 及 `[LWIR, NIR, SWIR]` 顺序 one-hot；尺寸使用 `[w/2048,h/2048,w/(h+1e-6)]` 后执行 sin/cos 编码。适配器不自定义编码，而是传入字符串和原图尺寸让原模块完成。
- 与 `tools/analysis_tools/analyze_auxdet_domains.py` 一样先 `register_all_modules`，`Config.fromfile`，通过 `MODELS.build` 建模，`load_checkpoint(...,strict=True)`，再调用 `model.data_preprocessor(...,training=False)` 和 `model(**processed,mode='predict')`。禁用 backbone 的 `init_cfg` 以避免预训练下载；自定义模块按配置的 `custom_imports` 注册。输入模型 FP32、eval、inference_mode、单图。
- `BaseDetector.forward` 不接受 `rescale`；`TwoStageDetector.predict` 默认为 `rescale=True`，最终 `pred_instances` 由 RoI head 还原到原图坐标。适配器不再次缩放、不筛选、不修改 NMS，不再次融合 Quality。原图显示和后端均以 EXIF 归正后尺寸为准。

## 模型、配置与权重

相对 `AUXDET_ROOT`：

| ID | 配置 | 权重 |
|---|---|---|
| baseline | `work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/auxdet_r50_fpn_1x_voc.py` | `work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/epoch_24.pth` |
| improved | `configs/auxdet/auxdet_r50_fpn_1x_voc_rahmoe_p2_quality.py` | `work_dirs/paper_experiments/01_main_runs/auxdet_rahmoe_p2_quality_seed42_24e_20261206_101619/best_pascal_voc_mAP_epoch_17.pth` |

路径可通过 `.env.example` 中的四个变量覆盖；这些路径未在 Mac 实际验证。改进模型加载前检查 P2 bottleneck、未旁路、视觉动态路由、Quality 和融合开启，严格加载权重失败即报错。两个模型互斥且至多一个常驻 GPU；切换先释放后加载。健康检查中 GPU 可用并不意味着模型已加载。

## Mac 本地结果

`system/backend/.venv/bin/python` 为 Python 3.9.6；`python -m unittest discover -s tests -v` 通过 12 项（S01 的 9 项 + 3 项适配器替身测试）。后者覆盖权重缺失、路径、元数据、严格 forward 形参、模型切换、空结果和 API 错误；不能证明真实框或 CUDA 正确。`npm run build` 通过，有既存大包体积提示。没有导入真实 torch/mmcv/mmdet，未访问 WSL。Mac mock 启动见 README。

## WSL 独立环境准备（以下均为待用户执行，不自动安装）

优先从未经重定位的 conda-pack 原始归档恢复。先检查文件和确认新目录不存在或为空；不要覆盖已有环境：

```bash
ls -lh ~/auxdet_migration/auxdet_env.tar.gz
ls -ld ~/envs/auxdet ~/envs/auxdet-system 2>/dev/null
mkdir -p ~/envs/auxdet-system
# 仅在确认 auxdet-system 为空且归档确实是原始 conda-pack 时执行：
tar -xzf ~/auxdet_migration/auxdet_env.tar.gz -C ~/envs/auxdet-system
source ~/envs/auxdet-system/bin/activate
conda-unpack
python -V
python -m pip show torch torchvision mmcv mmengine fastapi pydantic Pillow uvicorn python-multipart
python -m pip check
```

**不要复制已经重定位过的 Conda 目录**。如果没有原始备份或新环境不能恢复，暂停并先确定兼容依赖方案，不修改原 `~/envs/auxdet`。备份还原后须设置原 `~/activate_auxdet.sh` 中必要的 CUDA 动态库路径和 `PYTHONPATH`，但该脚本可能激活原环境：先查看它的内容，确保最终 `which python` 指向 `~/envs/auxdet-system/bin/python`，且 CUDA 环境变量仍存在，不能盲目 source 后假设环境正确。

先审查依赖解析计划；不要 `pip install -U` 算法环境。下面只进行预览，pip 必须支持 `--dry-run`：

```bash
cd /home/user/projects/AUXDET
which python
python -m pip --version
python -m pip install --dry-run -r system/backend/requirements.txt
python -m pip check
```

检查计划中不得替换或升级 torch、torchvision、mmcv、mmengine、CUDA 相关包，也需审查已有依赖（包括可能的 pydantic 约束）。若有冲突或 dry-run 不可用，先另行评估，不要强行安装。**只有人工确认无冲突**后，才在克隆环境执行 `python -m pip install -r system/backend/requirements.txt`，随后 `python -m pip check` 并重新核对上述核心包版本。FastAPI 0.115.12 / Pydantic 2.11.7 / Pillow 11.3.0 的 Mac 测试不能证明 WSL 算法环境兼容。

## WSL 配置和启动

```bash
cd /home/user/projects/AUXDET
cp -n system/.env.example system/.env
# 手动编辑 system/.env，确保：
# DETECTOR_BACKEND=auxdet
# DEVICE=cuda:0
# AUXDET_ROOT=/home/user/projects/AUXDET
# 四个路径默认相对 AUXDET_ROOT；检查两个配置和两个权重确实存在。
export PYTHONPATH=/home/user/projects/AUXDET
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd system/backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file ../.env
```

使用独立环境 Python；不要直接暴露到公网。首次检测请求可能因模型加载比 mock 慢。切换模型会释放前一个；显存不足返回明确错误。前端开发启动方式见 README，前端与后端需要位于能访问该代理地址的环境。

## 单图真实验证及同图对照

先按真实验证集 XML 输出一个可用示例及其真实元数据，不按外观猜测。若 XML 缺少字段或图像尺寸与标注不一致，选择其他样本并查明原因：

```bash
cd /home/user/projects/AUXDET
python - <<'PY'
from pathlib import Path
import xml.etree.ElementTree as ET
root = Path('data_root/VOC2007')
for image_id in (root / 'ImageSets/Main/val.txt').read_text().split():
    xml = root / 'Annotations' / (image_id + '.xml')
    image = root / 'PNGImages' / (image_id + '.png')
    if not xml.is_file() or not image.is_file():
        continue
    ann = ET.parse(xml).getroot()
    view, band = ann.findtext('view'), ann.findtext('band_type')
    if view in ('Air', 'Land', 'Space') and band in ('LWIR', 'NIR', 'SWIR'):
        print('image:', image.resolve(), 'view:', view, 'band_type:', band, 'xml:', xml.resolve())
        break
else:
    raise SystemExit('No matching validation sample; check data_root and file names.')
PY
```

使用上一步**实际输出**替换下方占位符；每个输出必须为新文件，脚本会检查 XML 元数据及实际验证集归属，并对同配置、同权重的原始验证 pipeline 和服务适配器分别执行单图推理，比较框、分数、数量、尺寸与元数据：

```bash
cd /home/user/projects/AUXDET
export DETECTOR_BACKEND=auxdet DEVICE=cuda:0 AUXDET_ROOT=/home/user/projects/AUXDET
export PYTHONPATH=/home/user/projects/AUXDET
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python system/scripts/smoke_test_auxdet.py --model baseline \
  --image '<上一步的真实图片路径>' --data-root /home/user/projects/AUXDET/data_root/ \
  --view '<真实 view>' --band-type '<真实 band_type>' --output /tmp/auxdet-baseline-s02.json
python system/scripts/smoke_test_auxdet.py --model improved \
  --image '<同一张真实图片路径>' --data-root /home/user/projects/AUXDET/data_root/ \
  --view '<同一真实 view>' --band-type '<同一真实 band_type>' --output /tmp/auxdet-improved-s02.json
```

脚本按排序逐项比较，容差 `rtol=1e-4, atol=1e-3`；顺序、数量或浮点差异超限时保留 JSON 并失败，需人工调查，不能据此宣称对照通过。脚本最多对每个模型运行两次单图预测，不跑完整验证集。记录配置/权重路径、真实模型输出、原验证流程输出及差异，不直接使用历史 AP 代替实测。

后端已启动后，用同一实际图片和 XML 元数据验证 HTTP：

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/models
curl -X POST http://127.0.0.1:8000/api/detect \
  -F 'image=@<真实图片路径>' -F 'model=improved' \
  -F 'view=<真实 view>' -F 'band_type=<真实 band_type>'
```

再实际测试连续请求复用、两模型切换、空输出、GPU 不可用/权重缺失及浏览器框方向，核查 Quality 分数与原始验证结果。无任何一项 WSL 操作已由本次 Mac 开发执行。
