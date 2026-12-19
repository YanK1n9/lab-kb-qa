#!/usr/bin/env bash
# 通用 vLLM 启停（privacypro），只在跑实验时开，跑完就停。
#   bash serve.sh start <名字> <模型目录> <端口> <显存比例> [其他 vllm 参数...]
#   bash serve.sh stop <名字>
#   bash serve.sh status
# 例：bash serve.sh start gen ~/checkpoints/hf/Qwen3-8B 8002 0.40 --max-model-len 32768
set -euo pipefail
E=/path/to/projects/miniconda3/envs/vllm/bin
DIR=$HOME/projects/kb-qa
KEYFILE=$DIR/.emb_api_key   # 与嵌入服务共用一个 key
mkdir -p $DIR/logs

case "${1:-status}" in
  start)
    name=$2; model=$3; port=$4; mem=$5; shift 5
    s=kbqa-${name//./_}
    if tmux has-session -t $s 2>/dev/null; then echo "$s 已在运行"; exit 0; fi
    echo "启动前显存：$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
    [ -f "$KEYFILE" ] || { umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > "$KEYFILE"; }
    printf -v extra '%q ' "$@"
    tmux new-session -d -s $s \
      "$E/vllm serve $model --served-model-name $name --host 0.0.0.0 --port $port \
        --api-key \$(cat $KEYFILE) --gpu-memory-utilization $mem $extra \
        2>&1 | tee $DIR/logs/$name.log"
    echo "已在 tmux 会话 $s 启动，端口 $port"
    ;;
  stop)
    n=${2//./_}; tmux kill-session -t kbqa-$n 2>/dev/null && echo "kbqa-$n 已停止" || echo "kbqa-$n 未在运行"
    ;;
  status)
    tmux ls 2>/dev/null | grep '^kbqa-' || echo "没有 kbqa 服务在运行"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    ;;
esac
