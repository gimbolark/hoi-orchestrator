#!/bin/bash

DOTENV="$(dirname "$0")/../.env"
if [ -f "$DOTENV" ]; then
    echo "Loading environment from $DOTENV"
    set -a
    source "$DOTENV"
    set +a
fi

PORT=${LABEL_STUDIO_PORT:-8888}
MODE=${NETWORK_MODE:-local}

BIND_IP="0.0.0.0"

if [ "$MODE" = "local" ]; then
    export LABEL_STUDIO_URL="http://localhost:${PORT}"
    echo "Running in LOCAL mode (Access via http://localhost:${PORT})"
else
    if [ -n "$PUBLIC_IP" ]; then
        export LABEL_STUDIO_URL="http://${PUBLIC_IP}:${PORT}"
        echo "Running in PUBLIC mode using PUBLIC_IP: $PUBLIC_IP"
    else
        LOCAL_IP=$(hostname -I | awk '{print $1}')
        export LABEL_STUDIO_URL="http://${LOCAL_IP}:${PORT}"
        echo "Running in PUBLIC mode using detected IP: $LOCAL_IP"
    fi
fi

LOCAL_IPS=$(hostname -I)
TRUSTED_LIST="http://localhost:${PORT},http://127.0.0.1:${PORT}"
for ip in $LOCAL_IPS; do
    clean_ip=$(echo $ip | xargs)
    if [ -n "$clean_ip" ]; then
        TRUSTED_LIST="${TRUSTED_LIST},http://${clean_ip}:${PORT}"
    fi
done
if [ -n "$PUBLIC_IP" ]; then
    TRUSTED_LIST="${TRUSTED_LIST},http://${PUBLIC_IP}:${PORT}"
fi

export CSRF_TRUSTED_ORIGINS="$TRUSTED_LIST"
export LABEL_STUDIO_ALLOW_ALL_ORIGINS=true
export SESSION_COOKIE_SAMESITE="Lax"
export CSRF_COOKIE_SAMESITE="Lax"

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="${LOCAL_FILES_ROOT:-/home/gimbo/code/repos/hand-object-final}"
export LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=true

echo "----------------------------------------------------"
echo "Starting Label Studio"
echo "Public URL: $LABEL_STUDIO_URL"
echo "Internal Port: $PORT"
echo "Document Root: $LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"
echo "Local Files Serving: $LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED"
echo "----------------------------------------------------"

DB_PATH="${HOME}/.local/share/label-studio/label_studio.sqlite3"
if [ -f "$DB_PATH" ]; then
    echo "Applying Database Auto-Fix for relative URLs..."
    
    sqlite3 "$DB_PATH" "UPDATE io_storages_localfilesmixin SET use_blob_urls = 0;"
    
    sqlite3 "$DB_PATH" "UPDATE task SET data = REPLACE(data, 'http://localhost:${PORT}', '') WHERE data LIKE '%http://localhost:${PORT}%';"
    sqlite3 "$DB_PATH" "UPDATE task SET data = REPLACE(data, 'http://127.0.0.1:${PORT}', '') WHERE data LIKE '%http://127.0.0.1:${PORT}%';"
    if [ -n "$PUBLIC_IP" ]; then
        sqlite3 "$DB_PATH" "UPDATE task SET data = REPLACE(data, 'http://${PUBLIC_IP}:${PORT}', '') WHERE data LIKE '%http://${PUBLIC_IP}:${PORT}%';"
    fi
    echo "Database auto-fix complete."
fi

if ! command -v label-studio &> /dev/null; then
    echo "Error: label-studio command not found."
    echo "Ensure you have activated your conda environment (hoi-3.12)."
    exit 1
fi

label-studio start --debug --internal-host 0.0.0.0 --host "" --port "$PORT"
