#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 启动 tts-ws/1.0 推理节点（仓库根 ws_node.py，反向拨号到公网网关）
# 协议文档: TTS_WebSocket协议.md（仓库根）
#
# 用法（在仓库根目录下）:
#   ./scripts/start_ws_node.sh                # 交互式前台运行（Ctrl+C 下线）
#   NODE_ID=kanade-tts-02 ./scripts/start_ws_node.sh
#
# 网关地址 / token 不写在本脚本里（本文件会入库）。取值优先级：
#   环境变量 GATEWAY / TOKEN  >  本地私密文件 local/ws_node.env（local/ 已被 .gitignore 忽略；别放 TEMP/，webui.py 启动时会清空那个目录）
# env 文件格式:
#   GATEWAY="wss://host:port/tts-ws/v1"
#   TOKEN="<Bearer token>"
#
# 本地联调（不接公网网关）:
#   .venv/bin/python ws_gateway_mock.py --port 8765 --token test-token-1
#   GATEWAY=ws://127.0.0.1:8765/tts-ws/v1 TOKEN=test-token-1 ./scripts/start_ws_node.sh
#
# 注意：tts_infer.yaml custom 段记录的是 WebUI 最后选中的权重；本脚本显式传
# --gpt/--sovits 固定档位，不随 WebUI 的选择变化。
# ---------------------------------------------------------------------------
set -euo pipefail

# ── 路径定位（scripts/ → 仓库根，不依赖启动 cwd）────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GS_DIR="$(dirname "$SCRIPT_DIR")"  # GPT-SoVITS 仓库根
PY="$GS_DIR/.venv/bin/python"
LOCAL_DIR="$GS_DIR/local"

# 本地私密配置（可选）：local/ws_node.env 提供默认值，外部已设置的环境变量优先。
# 必须位于下方占位符默认值之前，否则占位符会被当成"外部已设置"而盖掉文件里的值
ENV_FILE="$LOCAL_DIR/ws_node.env"
if [[ -f "$ENV_FILE" ]]; then
    _GATEWAY="${GATEWAY-}"
    _TOKEN="${TOKEN-}"
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    if [[ -n "$_GATEWAY" ]]; then GATEWAY="$_GATEWAY"; fi
    if [[ -n "$_TOKEN" ]]; then TOKEN="$_TOKEN"; fi
    echo "==> 配置   已加载 $ENV_FILE"
fi

# ── 网关地址 / token：占位符必须覆盖──────────────────────────
# 取值优先级：环境变量 > local/ws_node.env（见文件头说明）
GATEWAY="${GATEWAY:-wss://REPLACE_ME.example.com:443/tts-ws/v1}"  # 网关地址
TOKEN="${TOKEN:-REPLACE_ME}"  # Bearer token（ws_node 亦读 TTS_WS_TOKEN）

# ── 模型权重（试听 local/eval_out/ 后按需换档；e2/e4/e6/e8/e10 全可用）─────────
# 组合目录名对照: gpte{N} → kanade_v2-e{N}.ckpt；sovitse{M} → kanade_v2_e{M}_s{step}.pth
GPT_CKPT="${GPT_CKPT:-GPT_weights_v2/kanade_v2-e4.ckpt}"
SOVITS_CKPT="${SOVITS_CKPT:-SoVITS_weights_v2/kanade_v2_e4_s648.pth}"

# ── 其他可选 ──────────────────────────────────────────────────────────────
NODE_ID="${NODE_ID:-kanade-tts-01}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-1000}"

# ── 前置检查 ──────────────────────────────────────────────────────────────
[[ -x "$PY" ]] || { echo "错误: 找不到 venv Python: $PY" >&2; exit 1; }
[[ "$GATEWAY" == *REPLACE_ME* ]] && { echo "错误: GATEWAY 还是占位符：export GATEWAY=ws(s)://… 或写入 $ENV_FILE" >&2; exit 1; }
[[ "$TOKEN" == *REPLACE_ME* ]] && { echo "错误: TOKEN 还是占位符：export TOKEN=… 或写入 $ENV_FILE" >&2; exit 1; }
for f in "$GS_DIR/$GPT_CKPT" "$GS_DIR/$SOVITS_CKPT"; do
    [[ -f "$f" ]] || { echo "错误: 权重不存在: $f" >&2; exit 1; }
done

EXTRA=()
[[ "${VERBOSE:-0}" == 1 ]] && EXTRA+=(-v)

echo "==> 网关   $GATEWAY"
echo "==> 权重   $GPT_CKPT + $SOVITS_CKPT"
echo "==> 节点   $NODE_ID（CPU 加载模型约 20–40s）"

exec "$PY" "$GS_DIR/ws_node.py" \
    --gateway "$GATEWAY" \
    --token "$TOKEN" \
    --node-id "$NODE_ID" \
    --gpt "$GPT_CKPT" \
    --sovits "$SOVITS_CKPT" \
    --allow-path "$LOCAL_DIR/dataset/kanade/audio" \
    --allow-path "$LOCAL_DIR/dataset/kanade_val/audio" \
    --max-text-chars "$MAX_TEXT_CHARS" \
    "${EXTRA[@]+"${EXTRA[@]}"}"
