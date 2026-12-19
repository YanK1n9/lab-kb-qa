#!/usr/bin/env bash
# bge-m3 嵌入服务启停（privacypro）。只在跑实验时开，跑完就停。
#   bash emb_server.sh start | stop | status
# 显存：--gpu-memory-utilization 0.05 ≈ 4.8G，启动即占用，stop 后释放。
set -euo pipefail
E=/path/to/projects/miniconda3/envs/vllm/bin
MODEL=$HOME/checkpoints/bge-m3
DIR=$HOME/projects/kb-qa
KEYFILE=$DIR/.emb_api_key
SESSION=kbqa-emb
PORT=8001

case "${1:-status}" in
  start)
    if tmux has-session -t $SESSION 2>/dev/null; then echo "已在运行"; exit 0; fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    echo "启动前显存已用 ${used} MiB"
    [ -f "$KEYFILE" ] || { umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > "$KEYFILE"; }
    tmux new-session -d -s $SESSION \
      "$E/vllm serve $MODEL --served-model-name bge-m3 --runner pooling --convert embed \
        --host 0.0.0.0 --port $PORT --api-key \$(cat $KEYFILE) \
        --gpu-memory-utilization 0.05 --max-model-len 8192 \
        2>&1 | tee $DIR/logs/emb_server.log"
    echo "已在 tmux 会话 $SESSION 中启动，端口 $PORT；日志 $DIR/logs/emb_server.log"
    ;;
  stop)
    tmux kill-session -t $SESSION 2>/dev/null && echo "已停止" || echo "未在运行"
    ;;
  status)
    tmux has-session -t $SESSION 2>/dev/null && echo "运行中" || echo "未运行"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    ;;
esac
