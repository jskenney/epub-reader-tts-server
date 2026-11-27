#!/bin/sh
# Runs the voice server on an Apple Silicon Mac, with the same ports and API as docker-compose.yml:
#
#   7860  Breeze TTS 2 (Gust, on the GPU through MLX)          proxy /tts/ here
#   7861  the voice studio, and the voices folder at /voices/  proxy /tts-studio/ and /tts-voices/ here
#   7862  speech-to-text for the studio (127.0.0.1 only)
#
# Run mac/setup.sh first. Logs go to mac/logs/. Ctrl-C or mac/stop.sh stops all three; if one of them
# stops, the others are stopped too (so a launchd agent, mac/install-service.sh, restarts them together).
#
# Settings, from the environment or from mac/settings.env (lines such as TTS_BIND=127.0.0.1):
#   TTS_BIND          the address Breeze and the studio listen on (default 0.0.0.0, every interface, as
#                     with Docker; 127.0.0.1 when the web server runs on this Mac)
#   TTS_PRECISION     realtime (default): Gust's real-time checkpoint, the depth decoder in 8-bit. bf16: the
#                     full-precision weights, slower and more memory (Gust measured 15 GB against 9); run
#                     mac/setup.sh again after changing it, to download them
#   TTS_CORS          browser origins Breeze accepts requests from (default *, any; or a comma-separated
#                     list such as https://books.example.com, your reader's site)
#   TTS_VOICES_DIR, TTS_SOURCES_DIR, ASR_MODELS_DIR, STUDIO_ROOT_PATH, ASR_MODEL, ASR_IDLE_UNLOAD,
#   ASR_BATCH         as in docker-compose.yml (README, "Settings")
set -eu

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
if [ -f settings.env ]; then
    set -a
    . ./settings.env
    set +a
fi
if [ ! -x gust/.venv/bin/python ] || [ ! -x .venv/bin/python ] || [ ! -x .venv-asr/bin/python ]; then
    echo "Run mac/setup.sh first." >&2
    exit 1
fi

BIND=${TTS_BIND:-0.0.0.0}
VOICES=${TTS_VOICES_DIR:-$ROOT/tts-voices}
SOURCES=${TTS_SOURCES_DIR:-$ROOT/tts-sources}
ASR_MODELS=${ASR_MODELS_DIR:-$ROOT/asr-models}
mkdir -p "$VOICES" "$SOURCES" "$ASR_MODELS" logs

# One at a time: the ports are fixed. The pid file is how mac/stop.sh finds this process.
if [ -f logs/start.pid ]; then
    old=$(cat logs/start.pid)
    case "$old" in ''|*[!0-9]*) old="" ;; esac
    if [ -n "$old" ] && ps -o command= -p "$old" 2>/dev/null | grep -q 'start\.sh'; then
        echo "The voice server is already running (process $old). Stop it with mac/stop.sh." >&2
        exit 1
    fi
fi
echo $$ >logs/start.pid

case "${TTS_PRECISION:-realtime}" in
    realtime) PRECISION="" ;;
    bf16) PRECISION="--precision bf16" ;;
    *) echo "TTS_PRECISION must be realtime or bf16 (got $TTS_PRECISION)." >&2; exit 1 ;;
esac

pids=""
stop() {
    trap - INT TERM EXIT
    for pid in $pids; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    rm -f logs/start.pid
}
trap 'stop; exit 0' INT TERM
trap stop EXIT

# Breeze: Gust's own launcher (its real-time checkpoint and speed settings), on port 7860, without its
# WebSocket API (the reader doesn't use it).
# shellcheck disable=SC2086  # PRECISION is two words, or empty
(cd gust && exec scripts/start_breeze_mac.sh $PRECISION --host "$BIND" --port 7860 --ws-port disabled \
    --cors="${TTS_CORS:-*}") >>logs/breeze.log 2>&1 &
pids="$pids $!"

env ASR_HOST=127.0.0.1 ASR_PORT=7862 HF_HOME="$ASR_MODELS" \
    ASR_MODEL="${ASR_MODEL:-openai/whisper-large-v3-turbo}" ASR_IDLE_UNLOAD="${ASR_IDLE_UNLOAD:-600}" \
    ASR_BATCH="${ASR_BATCH:-8}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
    .venv-asr/bin/python "$ROOT/asr/server.py" >>logs/asr.log 2>&1 &
pids="$pids $!"

env BREEZE_URL=http://127.0.0.1:7860 ASR_URL=http://127.0.0.1:7862 VOICES_DIR="$VOICES" SOURCES_DIR="$SOURCES" \
    STUDIO_ROOT_PATH="${STUDIO_ROOT_PATH-/tts-studio}" STUDIO_HOST="$BIND" STUDIO_PORT=7861 \
    PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False \
    .venv/bin/python "$ROOT/studio/app.py" >>logs/studio.log 2>&1 &
pids="$pids $!"

echo "Started: Breeze on $BIND:7860 (ready when http://127.0.0.1:7860/health says \"ok\", about a minute),"
echo "the studio on $BIND:7861, speech-to-text on 127.0.0.1:7862. Logs: mac/logs/. Ctrl-C or mac/stop.sh stops them."
while :; do
    for pid in $pids; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "A service stopped (see mac/logs/); stopping the others." >&2
            exit 1
        fi
    done
    sleep 5
done
