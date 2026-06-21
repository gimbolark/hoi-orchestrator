#!/bin/bash

DOTENV="$(dirname "$0")/../.env"
if [ -f "$DOTENV" ]; then
    echo "Loading environment from $DOTENV"
    set -a; source "$DOTENV"; set +a
fi

PORT=${LABEL_STUDIO_PORT:-8888}
HOI_PORT=${HOI_BACKEND_PORT:-9091}
DINO_PORT=${DINO_BACKEND_PORT:-9090}
LOCAL_ROOT=${LOCAL_FILES_ROOT:-"/home/gimbo/code/repos/hand-object-final"}
MODE=${NETWORK_MODE:-local}

BIND_IP="0.0.0.0"

if [ "$MODE" = "local" ]; then
    export LABEL_STUDIO_URL="http://localhost:${PORT}"
    echo "ML Backends: Target Label Studio is LOCAL (localhost)"
else
    if [ -n "$PUBLIC_IP" ]; then
        export LABEL_STUDIO_URL="http://${PUBLIC_IP}:${PORT}"
        echo "ML Backends: Target Label Studio is PUBLIC ($PUBLIC_IP)"
    else
        LOCAL_IP=$(hostname -I | awk '{print $1}')
        export LABEL_STUDIO_URL="http://${LOCAL_IP}:${PORT}"
        echo "ML Backends: Target Label Studio is PUBLIC (detected $LOCAL_IP)"
    fi
fi

if [ -z "$LABEL_STUDIO_API_KEY" ]; then echo "Error: API KEY not set"; exit 1; fi

export LOCAL_FILES_ROOT="$LOCAL_ROOT"
export YOLO_MODEL_PATH="${LOCAL_ROOT}/dataset_v2/t1_yolo_models/yolo26n.pt"
export HOI_BACKEND_HOST="$BIND_IP"

echo "----------------------------------------------------"
echo "Starting Unified ML Backends"
echo "Label Studio URL: $LABEL_STUDIO_URL"
echo "HOI Orchestrator Port: $HOI_PORT (Host: $BIND_IP)"
echo "Grounding DINO ML Backend: Served at http://localhost:$HOI_PORT/dino"
echo "----------------------------------------------------"

trap "kill 0" SIGINT SIGTERM EXIT

HOI_SCRIPT="${LOCAL_ROOT}/src_ls/hoi-orchestrator/wsgi.py"
echo "[INFO] Starting Unified Backends on $BIND_IP:$HOI_PORT..."
python3 "$HOI_SCRIPT" --host $BIND_IP --port $HOI_PORT &

wait
