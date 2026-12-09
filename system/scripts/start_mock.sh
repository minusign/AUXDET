#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SYSTEM_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
BACKEND_DIR="${SYSTEM_DIR}/backend"
FRONTEND_DIR="${SYSTEM_DIR}/frontend"
PYTHON="${BACKEND_DIR}/.venv/bin/python"
VITE="${FRONTEND_DIR}/node_modules/.bin/vite"

die() { printf '启动失败：%s\n' "$*" >&2; exit 1; }
[[ -x "$PYTHON" ]] || die "找不到已有系统开发 Python：${PYTHON}。脚本不会安装依赖。"
[[ -x "$VITE" ]] || die "找不到已有前端依赖：${VITE}。脚本不会安装依赖。"
for tool in node npm curl; do command -v "$tool" >/dev/null 2>&1 || die "缺少命令 ${tool}。"; done
node -e 'const v=process.versions.node.split(".").map(Number); if (v[0] < 18) process.exit(1)' || die "Node.js 版本需 >=18。"
(cd "$FRONTEND_DIR" && node -e 'for (const name of ["vite", "vue", "element-plus", "axios", "echarts", "vue-router", "@vitejs/plugin-vue"]) require.resolve(name)') || die "前端本地依赖不完整；脚本不会安装依赖。"
npm --version >/dev/null
"$PYTHON" -c 'import fastapi, uvicorn, dotenv, PIL' || die "系统开发环境依赖不可导入；脚本不会安装依赖。"

"$PYTHON" - <<'PY' || die "8000 或 5173 端口已占用；检查占用进程后自行处理，脚本不会终止其他程序。"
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

(cd "$BACKEND_DIR" && DETECTOR_BACKEND=mock PYTHONPATH="${SYSTEM_DIR}/.." \
    "$PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1) &
backend_pid=$!
(cd "$FRONTEND_DIR" && VITE_API_PROXY_TARGET=http://127.0.0.1:8000 \
    "$VITE" --host 127.0.0.1 --port 5173 --strictPort) &
frontend_pid=$!

ready=0
for _ in $(seq 1 30); do
    if ! kill -0 "$backend_pid" 2>/dev/null || ! kill -0 "$frontend_pid" 2>/dev/null; then
        die "后端或前端提前退出；检查上方日志。"
    fi
    health="$(curl -fsS --max-time 2 http://127.0.0.1:8000/api/health 2>/dev/null || true)"
    page="$(curl -fsS --max-time 2 http://127.0.0.1:5173/ 2>/dev/null || true)"
    if [[ "$health" == *'"mode":"mock"'* && "$page" == *'<!doctype html>'* ]]; then ready=1; break; fi
    sleep 1
done
[[ "$ready" == 1 ]] || die "服务健康检查超时。"
printf '\nAuxDet mock 开发模式已启动。\n浏览器：http://127.0.0.1:5173\n按 Ctrl+C 停止本脚本启动的前后端。\n'
while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do sleep 2; done
die "服务进程意外退出。"
