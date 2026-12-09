# S02 真实推理适配与验收

## 当前状态

S01/S02 核心验收已完成。以下 WSL 结果由用户实际执行并提供，区别于 Mac mock/轻量替身测试；本轮 Mac 未执行真实 CUDA 推理。没有更改算法源码、训练配置、权重或数据。

## 用户已执行的 WSL 验收

验证目录：`work_dirs/deployment_smoke/s02_VJURSovc`。图像 `05695.png`，平台 `Space`，波段 `NIR`。

| 模型 | 预测框数 | same_count | max_abs_difference | allclose | valid_coordinates |
|---|---:|---|---:|---|---|
| baseline | 8 | True | 0.0 | True | True |
| improved | 3 | True | 0.0 | True | True |

两个模型的系统适配器与原验证 pipeline 在该样本上输出完全一致。Windows 浏览器已展示 improved 对 `00100.png` 的真实结果：原图 256×256，Air/LWIR，两个框，显示分数约 0.92、0.93。

验收范围仅限以上样本及已执行流程，不能推广到所有图像/格式；预测框数量减少不能直接解释为误检减少。HTTP 结果文件已生成，但完整内容尚未提供，本记录不填写其具体状态码、框数或耗时。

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

## WSL 已有环境

继续使用已有 `~/envs/auxdet` 及 RTX 4060 Laptop GPU。S02 已完成环境准备，本阶段不新建环境、不重复备份、不安装依赖。若已有 `~/activate_auxdet.sh`，沿用它设置 CUDA 库路径；确认最终 Python 来自原环境：

```bash
source ~/activate_auxdet.sh
which python
python -V
# 预期 Python 位于 ~/envs/auxdet；不要切换到新建环境。
```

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

使用已有 `~/envs/auxdet` 的 Python；不要直接暴露到公网。首次检测请求可能因模型加载比 mock 慢。切换模型会释放前一个；显存不足返回明确错误。前端开发启动方式见 README，前端与后端需要位于能访问该代理地址的环境。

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

以上命令保留为复核流程，不代表所有异常及格式均已验收。后续补测连续请求复用、两模型切换、空输出、GPU 不可用/权重缺失及不同 EXIF 方向；HTTP 完整结果待提供。S03 新增交互的 WSL 验收见 [S03-validation.md](S03-validation.md)。
