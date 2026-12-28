#!/usr/bin/env bash
# Turns this computer into an analysis worker of a running site:
#   curl -fsSL .../scripts/join.sh | bash -s -- --server https://site --token TOKEN --models-from user@host:/dir
# The perception models are private. They are copied over SSH from a computer that has them and are
# never downloaded from a public place. Running the command again updates the worker.
set -euo pipefail

SERVER="" TOKEN="${VOLLYAI_TOKEN:-}" MODELS_FROM="" NAME="$(hostname -s)" GPU=0 BRANCH=main
DIR="${VOLLYAI_ENGINE_DIR:-$HOME/volleyball-worker}"
die() { printf '錯誤：%s\n' "$*" >&2; exit 1; }
say() { printf '\n== %s\n' "$*"; }
while (($#)); do
  [[ $# -ge 2 ]] || die "$1 少了內容"
  case "$1" in
    --server) SERVER="${2%/}" ;;
    --token) TOKEN="$2" ;;
    --models-from) MODELS_FROM="$2" ;;
    --name) NAME="$2" ;;
    --gpu) GPU="$2" ;;
    --dir) DIR="$2" ;;
    --branch) BRANCH="$2" ;;
    *) die "不認得 $1" ;;
  esac
  shift 2
done
[[ "$SERVER" =~ ^https?://[^/]+$ ]] || die '--server 要像 https://網站'
[[ ${#TOKEN} -ge 16 ]] || die '缺少 --token'
for tool in docker curl tar; do command -v "$tool" >/dev/null || die "請先安裝 $tool"; done
docker info >/dev/null 2>&1 || die '目前的帳號不能使用 Docker'
docker info 2>/dev/null | grep -qi 'nvidia' || die '請先安裝 NVIDIA Container Toolkit'

say '下載程式'
mkdir -p "$DIR/engine" "$DIR/models"
curl -fsSL "https://github.com/henry753951/volleyball-analysis-engine/archive/refs/heads/$BRANCH.tar.gz" |
  tar -xz --strip-components=1 -C "$DIR/engine"

MODELS=(perframe mono selective-mask-propagation)
if [[ -n "$MODELS_FROM" ]]; then
  say '複製模型'
  skip=(--exclude=perframe/validation --exclude=perframe/zip)
  if [[ "$MODELS_FROM" == *:* ]]; then
    ssh "${MODELS_FROM%%:*}" "tar -C '${MODELS_FROM#*:}' ${skip[*]} -cf - ${MODELS[*]}" </dev/null |
      tar -x -C "$DIR/models"
  else
    tar -C "$MODELS_FROM" "${skip[@]}" -cf - "${MODELS[@]}" | tar -x -C "$DIR/models"
  fi
fi
for model in "${MODELS[@]}"; do
  [[ -d "$DIR/models/$model" ]] || die "缺少模型 $model，請加上 --models-from 帳號@主機:/模型資料夾"
done

say '設定'
public="$(printf '%s' "$SERVER" | sed 's/:/%3A/g; s,/,%2F,g')"
umask 077
cat >"$DIR/engine/.env" <<ENV
VOLLYAI_SERVER_WS_URL=${SERVER/#http/ws}/api/v2/ai/providers/ws?public_base=$public
VOLLYAI_TOKEN=$TOKEN
VOLLYAI_INSTANCE_ID=$NAME-gpu$GPU
VOLLYAI_GPU_ID=$GPU
VOLLYAI_MODELS_HOST_ROOT=$DIR/models
VOLLYAI_PROVIDER_BUILD_ID=volleyball-analysis-engine/$(sed -n 's/^version = "\(.*\)"/\1/p' "$DIR/engine/pyproject.toml" | head -1)+perframe-mono-dev
VOLLYAI_ANALYSIS_MODEL=perframe
VOLLYAI_PERFRAME_ROOT=/models/perframe
VOLLYAI_LOCAL_TRACKER=model
VOLLYAI_RALLY_SCAN_ENABLED=true
VOLLYAI_MONO_ENABLED=true
VOLLYAI_MONO_ROOT=/models/mono
VOLLYAI_REID_FEATURE_ENABLED=false
VOLLYAI_REID_ASSOCIATION_ENABLED=false
VOLLYAI_DETECTOR_THRESHOLD=0.4
OMP_NUM_THREADS=1
ENV

say '建立並啟動（第一次約需十幾分鐘）'
cd "$DIR/engine"
compose=(docker compose --project-name "volleyball-worker-gpu$GPU" -f compose.yaml -f compose.gpu.yaml)
"${compose[@]}" build analysis-worker
"${compose[@]}" up -d
printf '\n完成。這台電腦會以「%s」出現在網站的 AI Workers。\n停止：cd %s && %s down\n' \
  "$NAME-gpu$GPU" "$DIR/engine" "${compose[*]}"
