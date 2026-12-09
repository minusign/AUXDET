#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SYSTEM_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PROJECT_ROOT="$(cd -- "${SYSTEM_DIR}/.." && pwd -P)"
ENV_FILE="${SYSTEM_DIR}/.env"
ACTIVATE_SCRIPT="${AUXDET_ACTIVATE_SCRIPT:-${HOME}/activate_auxdet.sh}"

die() { printf '启动失败：%s\n' "$*" >&2; exit 1; }
for tool in bash curl node npm; do command -v "$tool" >/dev/null 2>&1 || die "缺少命令 ${tool}；脚本不会安装依赖。"; done
node -e 'const v=process.versions.node.split(".").map(Number); if (v[0] < 18) process.exit(1)' || die "Node.js 版本需 >=18。"
(cd "${SYSTEM_DIR}/frontend" && node -e 'for (const name of ["vite", "vue", "element-plus", "axios", "echarts", "vue-router", "@vitejs/plugin-vue"]) require.resolve(name)') || die "前端本地依赖不完整；脚本不会安装依赖。"
npm --version >/dev/null
[[ -f "$ACTIVATE_SCRIPT" ]] || die "找不到现有算法环境启动脚本：${ACTIVATE_SCRIPT}"
[[ -f "$ENV_FILE" ]] || die "找不到 ${ENV_FILE}。请按 system/.env.example 手动创建并配置真实模型路径；脚本不会覆盖配置。"
[[ -x "${SYSTEM_DIR}/frontend/node_modules/.bin/vite" ]] || die "找不到已有前端依赖；脚本不会安装依赖。"
# shellcheck disable=SC1090
source "$ACTIVATE_SCRIPT"
command -v python >/dev/null 2>&1 || die "激活脚本后找不到 python。"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EXPECTED_ENV="${AUXDET_ENV_PREFIX:-${HOME}/envs/auxdet}"
python - "$PROJECT_ROOT" "$ENV_FILE" "$EXPECTED_ENV" <<'PY' || exit 1
import os
import sys
from pathlib import Path
from dotenv import dotenv_values

project = Path(sys.argv[1]).resolve()
env_file = Path(sys.argv[2])
expected_env = Path(sys.argv[3]).resolve()
actual_env = Path(sys.prefix).resolve()
if actual_env != expected_env:
    raise SystemExit("激活的 Python 环境不符：期望 {}，当前 {}。请检查 ~/activate_auxdet.sh。".format(expected_env, actual_env))
if sys.version_info[:2] != (3, 9):
    raise SystemExit("期望 Python 3.9，当前为 {}.{}.".format(*sys.version_info[:2]))
for module in ("fastapi", "uvicorn", "PIL", "numpy", "torch", "torchvision", "mmcv", "mmengine", "mmdet"):
    try:
        __import__(module)
    except Exception as exc:
        raise SystemExit("现有算法环境缺少或无法导入依赖 {}：{}。未安装依赖。".format(module, exc))
import torch
import torchvision
import mmcv
import mmengine
import mmdet
if torch.__version__.split("+")[0] != "2.0.1" or torchvision.__version__.split("+")[0] != "0.15.2":
    raise SystemExit("算法版本不符合既有部署环境：期望 PyTorch 2.0.1 / Torchvision 0.15.2，当前 {} / {}。".format(torch.__version__, torchvision.__version__))
if mmcv.__version__ != "2.1.0" or mmengine.__version__ != "0.10.7":
    raise SystemExit("期望 MMCV 2.1.0 / MMEngine 0.10.7，当前 {} / {}。".format(mmcv.__version__, mmengine.__version__))
if not str(torch.version.cuda).startswith("11.7"):
    raise SystemExit("期望 CUDA 11.7 PyTorch 构建，当前 {}。".format(torch.version.cuda))
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("CUDA GPU 不可用；请检查 WSL GPU 支持。不会切换到 mock。")
values = dotenv_values(str(env_file))
if values.get("DETECTOR_BACKEND") != "auxdet":
    raise SystemExit("system/.env 必须明确设置 DETECTOR_BACKEND=auxdet；不会回退到 mock。")
root = Path(values.get("AUXDET_ROOT") or str(project)).expanduser()
if not root.is_absolute():
    root = project / root
root = root.resolve()
if root != project:
    raise SystemExit("AUXDET_ROOT 应指向当前项目目录：{}，配置值为 {}。".format(project, root))
if Path(mmdet.__file__).resolve().parent != (root / "mmdet").resolve():
    raise SystemExit("导入的 mmdet 不属于当前项目：{}。".format(mmdet.__file__))
if not (root / "mmdet").is_dir():
    raise SystemExit("AUXDET_ROOT 不是 AuxDet 项目目录：{}".format(root))
defaults = {
    "BASELINE_CONFIG": "work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/auxdet_r50_fpn_1x_voc.py",
    "BASELINE_CHECKPOINT": "work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/epoch_24.pth",
    "IMPROVED_CONFIG": "configs/auxdet/auxdet_r50_fpn_1x_voc_rahmoe_p2_quality.py",
    "IMPROVED_CHECKPOINT": "work_dirs/paper_experiments/01_main_runs/auxdet_rahmoe_p2_quality_seed42_24e_20261206_101619/best_pascal_voc_mAP_epoch_17.pth",
}
for key, default in defaults.items():
    path = Path(os.environ.get(key) or values.get(key) or default).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise SystemExit("模型文件不存在（{}）：{}".format(key, path.resolve()))
print("Python {} · PyTorch {} · CUDA {} · GPU {}".format(
    sys.version.split()[0], torch.__version__, torch.version.cuda,
    torch.cuda.get_device_name(0)))
print("AuxDet 根目录：{}".format(root))
print("两个模型的配置及权重文件均存在。")
PY

python - <<'PY' || die "8000 或 5173 端口已占用；检查占用进程后自行处理，脚本不会终止其他程序。"
import socket
for port in (8000, 5173):
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        raise SystemExit(1)
    finally:
        sock.close()
PY

backend_pid=""
frontend_pid=""
cleanup() {
    status=$?
    trap - EXIT INT TERM
    for pid in "$frontend_pid" "$backend_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then kill "$pid" 2>/dev/null || true; fi
    done
    for pid in "$frontend_pid" "$backend_pid"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
    done
    printf '\n已停止本脚本启动的服务。\n'
    exit "$status"
}
trap cleanup EXIT INT TERM

(cd "$SYSTEM_DIR/backend" && DETECTOR_BACKEND=auxdet AUXDET_ROOT="$PROJECT_ROOT" DEVICE=cuda:0 \
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file ../.env) &
backend_pid=$!
(cd "${SYSTEM_DIR}/frontend" && VITE_API_PROXY_TARGET=http://127.0.0.1:8000 \
    ./node_modules/.bin/vite --host 127.0.0.1 --port 5173 --strictPort) &
frontend_pid=$!

ready=0
for _ in $(seq 1 45); do
    if ! kill -0 "$backend_pid" 2>/dev/null || ! kill -0 "$frontend_pid" 2>/dev/null; then
        die "后端或前端提前退出；检查上方日志。"
    fi
    health="$(curl -fsS --max-time 2 http://127.0.0.1:8000/api/health 2>/dev/null || true)"
    models="$(curl -fsS --max-time 2 http://127.0.0.1:8000/api/models 2>/dev/null || true)"
    page="$(curl -fsS --max-time 2 http://127.0.0.1:5173/ 2>/dev/null || true)"
    if printf '%s' "$health" | python -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("mode") == "auxdet" else 1)' \
        && printf '%s' "$models" | python -c 'import json,sys; rows=json.load(sys.stdin); sys.exit(0 if len(rows) == 2 and {r.get("id") for r in rows} == {"baseline", "improved"} and all(r.get("files_available") is True for r in rows) else 1)' \
        && [[ "$page" == *'<!doctype html>'* ]]; then ready=1; break; fi
    sleep 1
done
[[ "$ready" == 1 ]] || die "服务健康检查超时或模式/模型文件检查未通过；未回退到 mock。"
printf '\nAuxDet 真实模式已启动。首次选择模型时会按需加载。\n浏览器：http://127.0.0.1:5173\nAPI 健康检查：http://127.0.0.1:8000/api/health\n按 Ctrl+C 停止本脚本启动的前后端。\n'
while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do sleep 2; done
die "服务进程意外退出。"
